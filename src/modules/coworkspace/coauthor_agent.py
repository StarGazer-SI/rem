from collections.abc import AsyncIterator, Callable
from datetime import datetime, timezone
import json
import time
from typing import Any, TypedDict
from uuid import UUID, uuid4

from fastmcp import Client
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from loguru import logger
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from clients.openai_client import get_llm_client
from clients.web_search_client import is_web_search_available
from core.settings import settings
from modules.coworkspace.assets import COWORK_ASSET_SCHEME, render_chart_png
from modules.coworkspace.schema import CoAuthorMode
from modules.mcp_server.context import tool_request_scope
from modules.mcp_server.schema import ToolRequestScope
from modules.mcp_server.tool_retrieval.retriever import (
    AdaptiveToolRetriever,
    build_authorized_catalog,
)
from modules.rag.corrective_retrieval import CorrectiveRetriever, SourceManifest
from modules.rag.retriever.asset_hydrator import AssetHydrator
from modules.rag.retriever.document_reranker import DocumentReranker
from modules.rag.retriever.document_retriever import DocumentRetriever
from modules.rag.retriever.schema import RetrievedChunk
from modules.router.guardrails import (
    COMPLETION_FIRST_STOPPING_RULE,
    SOURCE_PRIORITY_RULE,
    StagnationTracker,
    evaluate_tool_loop_guard,
    filter_active_openai_tools,
)

_COAUTHOR_ACTOR_ID = "cowork_coauthor"
_MAX_TOOL_RESULT_CHARS = 12_000

_COAUTHOR_SYSTEM_PROMPT = (
    "You are an expert collaborative office CoAuthor working side-by-side with the user on a "
    "living office document (rendered visually like Word/Google Docs; exported to .docx and .pdf).\n"
    f"{SOURCE_PRIORITY_RULE}\n"
    "Rules:\n"
    "- Ground factual claims, numbers, and tables in the conversation's uploaded sources (use "
    "read-only research, outline, section-reading, SQL, and vision tools as needed).\n"
    "- For spreadsheets and charts, ALWAYS use actual resolved values and labels—NEVER output "
    "raw Excel cell ranges or formulas like `$B$1:$BC` or `=SUM(...)`.\n"
    f"- {COMPLETION_FIRST_STOPPING_RULE}\n"
    "- When the user asks to write, draft, rewrite, expand, correct, reformat, or add content/tables/charts/"
    "images to the document, call `apply_document_edit` (prefer `find_text` + `replace_with` for targeted "
    "or highlighted-selection edits, or `updated_markdown` for structural/full rewrites) and keep your "
    "chat reply concise summarizing what you updated.\n"
    "- When embedding an existing image/figure from Available Embeddable Images, use `embed_existing_image` "
    "with its exact `asset_id` (creates durable `![caption](cowork-asset://<id>)`).\n"
    "- When the user asks for a visual chart/graph from data (or when drafting quantitative reports), "
    "compute the real numbers first (e.g., via SQL or retrieved chunks) and call `generate_chart_image`.\n"
    "- When the user is only asking a question, requesting feedback, or mode is 'chat', reply clearly "
    "WITHOUT editing the document.\n"
    "- Never expose raw internal tool names, storage keys, or pipeline jargon in your user-facing reply."
)

_COWORK_TOOL_LABELS: dict[str, tuple[str, str]] = {
    "apply_document_edit": ("Updating document...", "Updated document"),
    "embed_existing_image": ("Embedding image...", "Embedded image"),
    "generate_chart_image": ("Generating chart...", "Generated chart"),
    "run_duckdb_sql": ("Reading table...", "Finished reading table"),
    "search_document_chunks": ("Searching documents...", "Searched documents"),
    "expand_chunk_context": ("Reading surrounding context...", "Read surrounding context"),
    "browse_document_outline": ("Reviewing document outline...", "Reviewed document outline"),
    "read_document_section": ("Reading document section...", "Read document section"),
    "inspect_image": ("Inspecting image...", "Inspected image"),
    "web_search": ("Searching the web...", "Searched the web"),
    "scrape_webpage": ("Reading webpage...", "Read webpage"),
}

_LOCAL_COWORK_OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "apply_document_edit",
            "description": (
                "Update the active CoWorkspace document. For targeted or highlighted-text edits, "
                "supply `find_text` and `replace_with`. For full-document creation or structural "
                "rewrites, supply `updated_markdown`. Always include a concise `change_summary`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "change_summary": {
                        "type": "string",
                        "description": "Short human-readable summary of what changed.",
                    },
                    "find_text": {
                        "type": "string",
                        "description": "Exact existing passage in the document to replace (preferred for surgical edits).",
                    },
                    "replace_with": {
                        "type": "string",
                        "description": "Replacement Markdown text for `find_text`.",
                    },
                    "updated_markdown": {
                        "type": "string",
                        "description": "Complete updated Markdown document content (use when rewriting whole doc or when doc is empty).",
                    },
                },
                "required": ["change_summary"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "embed_existing_image",
            "description": (
                "Embed an existing user-uploaded image or extracted PDF/Excel figure (from Available "
                "Embeddable Images) into the document using a durable cowork-asset URI."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "asset_id": {
                        "type": "string",
                        "description": "UUID of the image/figure from Available Embeddable Images.",
                    },
                    "caption": {
                        "type": "string",
                        "description": "Clear human-readable figure caption.",
                    },
                    "insert_after_text": {
                        "type": "string",
                        "description": "Optional heading or paragraph snippet in the document after which to place the image (appends to end if omitted).",
                    },
                },
                "required": ["asset_id", "caption"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_chart_image",
            "description": (
                "Generate a crisp bar, line, or pie chart PNG from verified numbers and embed it "
                "directly into the CoWorkspace document."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "chart_type": {
                        "type": "string",
                        "enum": ["bar", "line", "pie"],
                        "description": "Chart type to render.",
                    },
                    "title": {
                        "type": "string",
                        "description": "Chart title displayed at the top of the graphic.",
                    },
                    "labels": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Category labels along X-axis or pie slices.",
                    },
                    "series": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "values": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                },
                            },
                            "required": ["name", "values"],
                        },
                        "description": "One or more named numeric series matching `labels`.",
                    },
                    "caption": {
                        "type": "string",
                        "description": "Optional caption shown below the chart in the document.",
                    },
                    "insert_after_text": {
                        "type": "string",
                        "description": "Optional heading or snippet after which to insert the chart (appends to end if omitted).",
                    },
                },
                "required": ["chart_type", "title", "labels", "series"],
            },
        },
    },
]

_READ_ONLY_RESEARCH_TOOLS: frozenset[str] = frozenset(
    {
        "search_document_chunks",
        "expand_chunk_context",
        "browse_document_outline",
        "read_document_section",
        "run_duckdb_sql",
        "inspect_image",
        "web_search",
        "scrape_webpage",
    }
)


class CoAuthorRunInput(BaseModel):
    """Input state passed into `CoAuthorAgent.stream()`."""

    user_id: UUID
    conversation_id: UUID
    document_id: UUID
    document_title: str
    current_version: int
    current_content: str
    instruction: str
    selected_text: str | None = None
    mode: CoAuthorMode = "auto"
    pinned_document_ids: list[UUID] = Field(default_factory=list)
    embeddable_images: list[dict[str, Any]] = Field(default_factory=list)
    prior_messages: list[dict[str, Any]] = Field(default_factory=list)


class CoAuthorEvent(BaseModel):
    """Typed SSE event emitted by `CoAuthorAgent`."""

    event: str
    data: dict[str, Any] = Field(default_factory=dict)


class _CoAuthorState(TypedDict, total=False):
    request: CoAuthorRunInput
    working_content: str
    document_edited: bool
    change_summary: str | None
    chunks: list[RetrievedChunk]
    manifest: SourceManifest
    messages: list[dict[str, Any]]
    openai_tools: list[dict[str, Any]]
    pending_tool_calls: list[dict[str, Any]]
    stagnation: StagnationTracker
    force_final_synthesis: bool
    answer_parts: list[str]


def _friendly_label(tool_name: str, *, completed: bool = False) -> str:
    idx = 1 if completed else 0
    pair = _COWORK_TOOL_LABELS.get((tool_name or "").lower())
    if pair is not None:
        return pair[idx]
    return "Finished step" if completed else "Working..."


def _insert_markdown_snippet(
    content: str,
    snippet: str,
    insert_after_text: str | None = None,
) -> str:
    base = content or ""
    if insert_after_text and insert_after_text.strip():
        needle = insert_after_text.strip()
        pos = base.find(needle)
        if pos != -1:
            line_end = base.find("\n", pos + len(needle))
            if line_end == -1:
                return f"{base.rstrip()}\n\n{snippet}\n"
            return f"{base[:line_end]}\n\n{snippet}\n{base[line_end:]}"
    if not base.strip():
        return f"{snippet}\n"
    return f"{base.rstrip()}\n\n{snippet}\n"


def _serialize_mcp_result(result: Any) -> str:
    structured = getattr(result, "structured_content", None)
    if structured is not None:
        raw = json.dumps(structured, ensure_ascii=False, default=str)
    else:
        content = getattr(result, "content", None)
        if isinstance(content, list):
            raw = "\n".join(getattr(b, "text", None) or str(b) for b in content)
        else:
            raw = str(result)
    if len(raw) > _MAX_TOOL_RESULT_CHARS:
        return f"{raw[:_MAX_TOOL_RESULT_CHARS]}... [truncated]"
    return raw


class CoAuthorAgent:
    """RAG-powered completion-first LangGraph CoAuthor agent reusable for Phase 1 & Phase 2 Workspace."""

    def __init__(
        self,
        *,
        client: AsyncOpenAI | None = None,
        model_name: str | None = None,
        retriever: DocumentRetriever | None = None,
        reranker: DocumentReranker | None = None,
        hydrator: AssetHydrator | None = None,
        corrective_retriever: CorrectiveRetriever | None = None,
        mcp_server: Any | None = None,
        tool_retriever: AdaptiveToolRetriever | None = None,
        temperature: float = 0.25,
        max_tokens: int = 3500,
        timeout: float = 60.0,
    ) -> None:
        self._client = client
        self.model_name = model_name or settings.MAIN_LLM_MODEL_NAME
        self._retriever = retriever
        self._reranker = reranker
        self._hydrator = hydrator
        self._corrective_retriever = corrective_retriever
        self._mcp_server = mcp_server
        self._tool_retriever = tool_retriever
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.graph = self._build_graph()

    def _get_client(self) -> AsyncOpenAI:
        if self._client is None:
            self._client = get_llm_client()
        return self._client

    def _get_retriever(self) -> DocumentRetriever:
        if self._retriever is None:
            self._retriever = DocumentRetriever()
        return self._retriever

    def _get_reranker(self) -> DocumentReranker:
        if self._reranker is None:
            self._reranker = DocumentReranker()
        return self._reranker

    def _get_hydrator(self) -> AssetHydrator:
        if self._hydrator is None:
            self._hydrator = AssetHydrator()
        return self._hydrator

    def _get_corrective_retriever(self) -> CorrectiveRetriever:
        if self._corrective_retriever is None:
            self._corrective_retriever = CorrectiveRetriever(client=self._get_client())
        return self._corrective_retriever

    def _get_mcp_server(self) -> Any:
        if self._mcp_server is None:
            from modules.mcp_server.server import mcp

            self._mcp_server = mcp
        return self._mcp_server

    def _build_system_prompt(
        self,
        req: CoAuthorRunInput,
        manifest: SourceManifest,
        chunks: list[RetrievedChunk],
    ) -> str:
        sections: list[str] = [_COAUTHOR_SYSTEM_PROMPT]

        if req.mode == "chat":
            sections.append(
                "### Active Mode: READ-ONLY CHAT\n"
                "Answer questions or review the document without modifying it."
            )
        elif req.mode == "edit":
            sections.append(
                "### Active Mode: EDIT\n"
                "Apply the user's requested changes directly using `apply_document_edit`."
            )

        manifest_block = manifest.to_prompt_block()
        if manifest_block:
            sections.append(manifest_block)

        if req.embeddable_images:
            img_lines = ["### Available Embeddable Images (use `embed_existing_image` with `asset_id`)"]
            for img in req.embeddable_images[:12]:
                img_lines.append(
                    f"- asset_id={img['asset_id']} ({img.get('source_kind', 'image')}): "
                    f"{img.get('description', 'image')}"
                )
            sections.append("\n".join(img_lines))

        if chunks:
            chunk_lines = ["### Retrieved Source Context"]
            for idx, ch in enumerate(chunks, start=1):
                meta_bits = [f"chunk_id={ch.chunk_id}", f"type={ch.chunk_type}"]
                if ch.page is not None:
                    meta_bits.append(f"page={ch.page}")
                if ch.path:
                    meta_bits.append(f"path={ch.path}")
                if ch.tabular_schema is not None:
                    cols = ", ".join(ch.tabular_schema.columns[:15])
                    meta_bits.append(f"duckdb_table={ch.tabular_schema.table_name}({cols})")
                body = (ch.content or ch.embed_text or "").strip()
                chunk_lines.append(f"[{idx}] ({', '.join(meta_bits)})\n{body}")
            sections.append("\n\n".join(chunk_lines))

        doc_body = req.current_content.strip() or "(empty document)"
        sections.append(
            f"### Active CoWorkspace Document\n"
            f"Title: {req.document_title}\n"
            f"Version: v{req.current_version}\n"
            f"```markdown\n{doc_body[:24_000]}\n```"
        )
        if req.selected_text and req.selected_text.strip():
            sections.append(
                "### User Highlighted Selection (focus edit/answer here)\n"
                f"```markdown\n{req.selected_text.strip()[:4000]}\n```"
            )
        return "\n\n".join(sections)

    def _build_graph(self) -> Any:
        agent = self

        async def prepare_context(
            state: _CoAuthorState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            configurable = (config or {}).get("configurable") or {}
            scope: ToolRequestScope | None = configurable.get("scope")

            manifest = SourceManifest()
            chunks: list[RetrievedChunk] = []

            if req.pinned_document_ids:
                writer(
                    CoAuthorEvent(
                        event="step_started",
                        data={"status": "running", "label": "Searching documents..."},
                    )
                )
                try:
                    corrector = agent._get_corrective_retriever()
                    manifest = await corrector.manifest_builder.build(
                        user_id=req.user_id,
                        document_ids=req.pinned_document_ids,
                    )
                    coll = settings.user_collection_name(req.user_id)
                    raw_cands = await agent._get_retriever().retrieve(
                        query=req.instruction,
                        top_k=10,
                        document_ids=req.pinned_document_ids,
                        collection_name=coll,
                    )
                    if raw_cands:
                        reranked = await agent._get_reranker().rerank(
                            query=req.instruction,
                            documents=raw_cands,
                            max_k=6,
                            token_budget=2500,
                        )
                        chunks = await agent._get_hydrator().hydrate(reranked) if reranked else []

                    if settings.CRAG_ENABLED and corrector.needs_correction(chunks):
                        crag_res = await corrector.evaluate_and_correct(
                            query=req.instruction,
                            initial_chunks=chunks,
                            user_id=req.user_id,
                            document_ids=req.pinned_document_ids,
                            retriever=agent._get_retriever(),
                            reranker=agent._get_reranker(),
                            hydrator=agent._get_hydrator(),
                            manifest=manifest,
                            retrieve_top_k=10,
                            rerank_max_k=6,
                            rerank_token_budget=2500,
                        )
                        chunks = crag_res.chunks
                        manifest = crag_res.manifest
                except Exception as exc:
                    logger.warning(
                        "CoAuthor RAG pre-retrieval skipped (%s: %s).",
                        type(exc).__name__,
                        exc,
                    )
                writer(
                    CoAuthorEvent(
                        event="step_completed",
                        data={"status": "completed", "label": "Searched documents"},
                    )
                )

            if scope is not None and chunks:
                scope.register_chunks(chunks)

            research_tools: list[dict[str, Any]] = list(
                configurable.get("research_openai_tools") or []
            )
            cowork_tools = [] if req.mode == "chat" else list(_LOCAL_COWORK_OPENAI_TOOLS)
            openai_tools = [*cowork_tools, *research_tools]

            system_prompt = agent._build_system_prompt(req, manifest, chunks)
            messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
            for prev in (req.prior_messages or [])[-8:]:
                role = prev.get("role")
                content = str(prev.get("content") or "").strip()
                if role in ("user", "assistant") and content:
                    messages.append({"role": role, "content": content[:2000]})
            messages.append({"role": "user", "content": req.instruction})

            return {
                "working_content": req.current_content,
                "document_edited": False,
                "change_summary": None,
                "chunks": chunks,
                "manifest": manifest,
                "messages": messages,
                "openai_tools": openai_tools,
                "pending_tool_calls": [],
                "stagnation": StagnationTracker(),
                "force_final_synthesis": False,
                "answer_parts": [],
            }

        async def generate(
            state: _CoAuthorState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            configurable = (config or {}).get("configurable") or {}
            scope: ToolRequestScope | None = configurable.get("scope")
            messages = list(state.get("messages") or [])
            answer_parts = list(state.get("answer_parts") or [])
            openai_tools = filter_active_openai_tools(
                list(state.get("openai_tools") or []),
                scope,
            )
            force_final = bool(state.get("force_final_synthesis", False))
            active_tools = openai_tools if (openai_tools and not force_final) else None

            round_text: list[str] = []
            accumulated_calls: dict[int, dict[str, str]] = {}

            kwargs: dict[str, Any] = {
                "model": agent.model_name,
                "temperature": agent.temperature,
                "max_tokens": agent.max_tokens,
                "timeout": agent.timeout,
                "stream": True,
                "messages": messages,
            }
            if active_tools:
                kwargs["tools"] = active_tools
                kwargs["tool_choice"] = "auto"

            stream = await agent._get_client().chat.completions.create(**kwargs)
            async for chunk in stream:
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                if delta is None:
                    continue
                content_delta = getattr(delta, "content", None)
                if content_delta:
                    round_text.append(content_delta)
                    answer_parts.append(content_delta)
                    writer(CoAuthorEvent(event="token", data={"delta": content_delta}))

                for tc_delta in getattr(delta, "tool_calls", None) or []:
                    idx = getattr(tc_delta, "index", 0) or 0
                    entry = accumulated_calls.setdefault(
                        idx, {"id": "", "name": "", "arguments": ""}
                    )
                    if getattr(tc_delta, "id", None):
                        entry["id"] = tc_delta.id
                    fn = getattr(tc_delta, "function", None)
                    if fn is not None:
                        if getattr(fn, "name", None):
                            entry["name"] += fn.name
                        if getattr(fn, "arguments", None):
                            entry["arguments"] += fn.arguments

            if not accumulated_calls or force_final:
                return {
                    "messages": messages,
                    "answer_parts": answer_parts,
                    "pending_tool_calls": [],
                }

            ordered_calls = [
                accumulated_calls[i] for i in sorted(accumulated_calls.keys())
            ]
            tc_payload = [
                {
                    "id": tc["id"] or f"coauthor_call_{uuid4().hex[:8]}",
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": tc["arguments"] or "{}",
                    },
                }
                for tc in ordered_calls
            ]
            messages.append(
                {
                    "role": "assistant",
                    "content": "".join(round_text) or None,
                    "tool_calls": tc_payload,
                }
            )
            return {
                "messages": messages,
                "answer_parts": answer_parts,
                "pending_tool_calls": tc_payload,
            }

        def route_after_generate(state: _CoAuthorState) -> str:
            return "execute_tools" if state.get("pending_tool_calls") else END

        async def execute_tools(
            state: _CoAuthorState,
            config: RunnableConfig | None = None,
        ) -> dict[str, Any]:
            writer = get_stream_writer()
            req = state["request"]
            configurable = (config or {}).get("configurable") or {}
            mcp_client = configurable.get("mcp_client")
            chart_saver: Callable | None = configurable.get("chart_saver")
            valid_asset_ids = {
                str(img.get("asset_id")) for img in req.embeddable_images if img.get("asset_id")
            }

            working_content = state.get("working_content", req.current_content)
            document_edited = bool(state.get("document_edited", False))
            change_summary = state.get("change_summary")
            messages = list(state.get("messages") or [])
            stagnation = (
                state["stagnation"].model_copy(deep=True)
                if state.get("stagnation") is not None
                else StagnationTracker()
            )
            force_final = bool(state.get("force_final_synthesis", False))

            for tc in list(state.get("pending_tool_calls") or []):
                tool_name = tc["function"]["name"]
                raw_args = tc["function"]["arguments"]
                try:
                    args = json.loads(raw_args) if raw_args.strip() else {}
                    if not isinstance(args, dict):
                        args = {}
                except json.JSONDecodeError:
                    args = {}

                writer(
                    CoAuthorEvent(
                        event="step_started",
                        data={"status": "running", "label": _friendly_label(tool_name)},
                    )
                )

                success = True
                err_msg: str | None = None
                try:
                    if tool_name == "apply_document_edit":
                        summary = str(args.get("change_summary") or "Revised by CoAuthor").strip()[:500]
                        find_text = args.get("find_text")
                        replace_with = args.get("replace_with")
                        updated_md = args.get("updated_markdown")

                        if isinstance(find_text, str) and find_text and isinstance(replace_with, str):
                            if find_text in working_content:
                                working_content = working_content.replace(find_text, replace_with, 1)
                                document_edited = True
                                change_summary = summary
                                output_str = json.dumps(
                                    {"applied": True, "mode": "surgical_replace", "change_summary": summary}
                                )
                            else:
                                success = False
                                err_msg = "find_text was not found verbatim in the active document; use updated_markdown or copy exact text."
                                output_str = json.dumps({"applied": False, "error": err_msg})
                        elif isinstance(updated_md, str) and updated_md.strip():
                            working_content = updated_md
                            document_edited = True
                            change_summary = summary
                            output_str = json.dumps(
                                {"applied": True, "mode": "full_update", "change_summary": summary}
                            )
                        else:
                            success = False
                            err_msg = "Provide either (find_text + replace_with) or updated_markdown."
                            output_str = json.dumps({"applied": False, "error": err_msg})

                    elif tool_name == "embed_existing_image":
                        asset_id = str(args.get("asset_id") or "").strip()
                        caption = str(args.get("caption") or "Figure").strip()[:160]
                        if not asset_id or (valid_asset_ids and asset_id not in valid_asset_ids):
                            success = False
                            err_msg = "asset_id is not in Available Embeddable Images for this conversation."
                            output_str = json.dumps({"embedded": False, "error": err_msg})
                        else:
                            uri = f"{COWORK_ASSET_SCHEME}{asset_id}"
                            md_img = f"![{caption}]({uri})"
                            working_content = _insert_markdown_snippet(
                                working_content,
                                md_img,
                                args.get("insert_after_text"),
                            )
                            document_edited = True
                            change_summary = change_summary or f"Embedded figure: {caption}"
                            output_str = json.dumps(
                                {"embedded": True, "asset_uri": uri, "markdown": md_img}
                            )

                    elif tool_name == "generate_chart_image":
                        chart_type = str(args.get("chart_type") or "bar").lower()
                        if chart_type not in ("bar", "line", "pie"):
                            chart_type = "bar"
                        title = str(args.get("title") or "Chart").strip()[:120]
                        labels = list(args.get("labels") or [])
                        series = list(args.get("series") or [])
                        caption = str(args.get("caption") or title).strip()[:160]

                        png_bytes = await render_chart_png(
                            chart_type=chart_type,  # type: ignore[arg-type]
                            title=title,
                            labels=labels,
                            series=series,
                        )
                        if chart_saver is None:
                            raise RuntimeError("Chart storage saver not configured.")
                        asset_id, asset_uri = await chart_saver(
                            png_bytes=png_bytes,
                            title=title,
                        )
                        md_img = f"![{caption}]({asset_uri})"
                        working_content = _insert_markdown_snippet(
                            working_content,
                            md_img,
                            args.get("insert_after_text"),
                        )
                        document_edited = True
                        change_summary = change_summary or f"Added chart: {title}"
                        output_str = json.dumps(
                            {
                                "generated": True,
                                "asset_id": str(asset_id),
                                "asset_uri": asset_uri,
                                "markdown": md_img,
                            }
                        )

                    elif mcp_client is not None:
                        res = await mcp_client.call_tool(tool_name, args)
                        output_str = _serialize_mcp_result(res)
                        scope_ref: ToolRequestScope | None = configurable.get("scope")
                        if scope_ref is not None and "web_disabled" in output_str:
                            try:
                                parsed_out = json.loads(output_str)
                                if isinstance(parsed_out, dict) and parsed_out.get("web_disabled") is True:
                                    scope_ref.web_tools_disabled = True
                            except json.JSONDecodeError:
                                pass
                    else:
                        success = False
                        err_msg = f"Tool '{tool_name}' is unavailable."
                        output_str = json.dumps({"error": err_msg})

                except Exception as exc:
                    success = False
                    err_msg = str(exc) or type(exc).__name__
                    output_str = json.dumps({"error": err_msg})

                writer(
                    CoAuthorEvent(
                        event="step_completed",
                        data={
                            "status": "completed" if success else "failed",
                            "label": _friendly_label(tool_name, completed=True),
                        },
                    )
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": output_str,
                    }
                )
                directive = evaluate_tool_loop_guard(
                    tracker=stagnation,
                    actor_id=_COAUTHOR_ACTOR_ID,
                    tool_name=tool_name,
                    arguments=args,
                    success=success,
                    output=output_str,
                    error=err_msg,
                )
                if directive.observer_message:
                    messages.append({"role": "system", "content": directive.observer_message})
                if directive.should_force_final_synthesis:
                    force_final = True

            scope: ToolRequestScope | None = configurable.get("scope")
            return {
                "working_content": working_content,
                "document_edited": document_edited,
                "change_summary": change_summary,
                "messages": messages,
                "openai_tools": filter_active_openai_tools(
                    list(state.get("openai_tools") or []),
                    scope,
                ),
                "stagnation": stagnation,
                "force_final_synthesis": force_final,
                "pending_tool_calls": [],
            }

        graph = StateGraph(_CoAuthorState)
        graph.add_node("prepare_context", prepare_context)
        graph.add_node("generate", generate)
        graph.add_node("execute_tools", execute_tools)
        graph.add_edge(START, "prepare_context")
        graph.add_edge("prepare_context", "generate")
        graph.add_conditional_edges(
            "generate",
            route_after_generate,
            {"execute_tools": "execute_tools", END: END},
        )
        graph.add_edge("execute_tools", "generate")
        return graph.compile()

    async def stream(
        self,
        request: CoAuthorRunInput,
        *,
        chart_saver: Callable | None = None,
    ) -> AsyncIterator[CoAuthorEvent]:
        """Run the RAG-powered completion-first CoAuthor graph and yield typed CoAuthorEvents."""
        scope = ToolRequestScope(
            user_id=request.user_id,
            thread_id=str(request.conversation_id),
            document_ids=list(request.pinned_document_ids) or None,
        )
        initial_state: _CoAuthorState = {"request": request}
        final_state: dict[str, Any] = {}

        async with tool_request_scope(scope):
            if request.pinned_document_ids or is_web_search_available():
                from modules.mcp_server.dispatcher import MultiServerMCPClient

                async with MultiServerMCPClient(
                    internal_server=self._get_mcp_server(),
                    resolved_tools=None,
                    server_credentials={},
                    client_factory=Client,
                ) as mcp_client:
                    raw_tools = await mcp_client.list_tools()
                    catalog = build_authorized_catalog(
                        resolved_tools=None,
                        raw_mcp_tools=raw_tools,
                        route_tag="single_step",
                        allowed_tool_names=set(_READ_ONLY_RESEARCH_TOOLS),
                    )
                    research_openai_tools = [t.to_openai_tool_schema() for t in catalog]
                    async for mode, payload in self.graph.astream(
                        initial_state,
                        config={
                            "recursion_limit": settings.AGENT_GRAPH_RECURSION_LIMIT,
                            "configurable": {
                                "scope": scope,
                                "mcp_client": mcp_client,
                                "research_openai_tools": research_openai_tools,
                                "chart_saver": chart_saver,
                            },
                        },
                        stream_mode=["custom", "values"],
                    ):
                        if mode == "custom" and isinstance(payload, CoAuthorEvent):
                            yield payload
                        elif mode == "values" and isinstance(payload, dict):
                            final_state = payload
            else:
                async for mode, payload in self.graph.astream(
                    initial_state,
                    config={
                        "recursion_limit": settings.AGENT_GRAPH_RECURSION_LIMIT,
                        "configurable": {
                            "scope": scope,
                            "mcp_client": None,
                            "research_openai_tools": [],
                            "chart_saver": chart_saver,
                        },
                    },
                    stream_mode=["custom", "values"],
                ):
                    if mode == "custom" and isinstance(payload, CoAuthorEvent):
                        yield payload
                    elif mode == "values" and isinstance(payload, dict):
                        final_state = payload

        reply = "".join(final_state.get("answer_parts") or []).strip()
        edited = bool(final_state.get("document_edited", False))
        if not reply:
            reply = (
                f"Updated the document: {final_state.get('change_summary') or 'Applied your requested changes.'}"
                if edited
                else "I reviewed your document—let me know what changes you'd like me to make."
            )
            yield CoAuthorEvent(event="token", data={"delta": reply})

        yield CoAuthorEvent(
            event="agent_finished",
            data={
                "reply": reply,
                "document_edited": edited,
                "working_content": final_state.get("working_content", request.current_content),
                "change_summary": final_state.get("change_summary"),
            },
        )
