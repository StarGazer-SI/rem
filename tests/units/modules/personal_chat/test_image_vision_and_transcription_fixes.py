from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

from PIL import Image
import pymupdf
import pytest

from core.runtime_config import get_runtime_config
from modules.mcp_server.model import MCPApprovalMode, MCPToolRisk
from modules.mcp_server.tool_retrieval.retriever import (
    AdaptiveToolRetriever,
    select_route_tools,
)
from modules.mcp_server.tool_retrieval.schema import ToolCatalogItem
from modules.personal_chat.agent.attachment_loader import _extract_pdf_sync
from modules.personal_chat.agent.orchestrator import ChatOrchestratorService
from modules.personal_chat.agent.run_manager import AgentRunManager
from modules.rag.chunkings.base import BaseChunker, ImageTask
from modules.rag.chunkings.pdf_chunker import PDFChunker
from modules.rag.chunkings.schema import (
    AssetMetadata,
    DocumentChunk,
    DocumentMetadata,
)
from modules.rag.retriever.schema import RetrievedChunk
from modules.router.personal_chat.child_labourer import ChildLabourer
from modules.router.personal_chat.query_router import QueryRouter
from modules.router.personal_chat.schema import (
    ChildLabourerInput,
    InlineDocumentAttachment,
    InlineImageAttachment,
    RouterDispatchRequest,
    SingleStepRequest,
)
from modules.router.personal_chat.single_step import (
    SingleStepRouter,
    _chunks_to_citations,
)
from shares.route_enums import PipelineRoute


def _make_png_bytes(width: int = 160, height: int = 160) -> bytes:
    img = Image.new("RGB", (width, height), color=(30, 140, 210))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_pdf_with_text_and_image() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=500, height=600)
    page.insert_textbox(
        pymupdf.Rect(20, 20, 480, 180),
        "Quarterly architecture overview describing system throughput, latency SLOs, "
        "and regional failover topology across production clusters.",
    )
    page.insert_image(pymupdf.Rect(40, 200, 240, 400), stream=_make_png_bytes())
    raw = doc.tobytes()
    doc.close()
    return raw


# =====================================================================
# 1. QueryRouter separates classifier model from multimodal execution model
# =====================================================================


@pytest.mark.asyncio
async def test_query_router_uses_main_multimodal_model_for_execution_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = get_runtime_config()
    fake_models = SimpleNamespace(
        resolved_router_model="fast-text-only-classifier",
        main_llm_model="gemini-2.5-pro-multimodal",
    )
    fake_cfg = SimpleNamespace(
        models_active=fake_models,
        router_execution=cfg.router_execution,
    )
    monkeypatch.setattr(
        "modules.router.personal_chat.query_router.get_runtime_config",
        lambda: fake_cfg,
    )

    fake_client = MagicMock()
    qr = QueryRouter(client=fake_client)

    assert qr.model_name == "fast-text-only-classifier"
    assert qr.execution_model_name == "gemini-2.5-pro-multimodal"
    assert qr._get_snapshot_router().model_name == "gemini-2.5-pro-multimodal"
    assert qr._get_single_step_router().model_name == "gemini-2.5-pro-multimodal"
    assert qr._get_multi_step_router().model_name == "gemini-2.5-pro-multimodal"
    assert qr._get_agentic_router().model_name == "gemini-2.5-pro-multimodal"


@pytest.mark.asyncio
async def test_query_router_forwards_per_request_model_override_to_snapshot() -> None:
    captured_models: list[str] = []

    async def _fake_stream(**kwargs):
        captured_models.append(kwargs["model"])

        async def _gen():
            yield SimpleNamespace(
                choices=[SimpleNamespace(delta=SimpleNamespace(content="Blue chart detected."))]
            )

        return _gen()

    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=_fake_stream)
    qr = QueryRouter(client=client)

    req = RouterDispatchRequest(
        query="",
        model_name="custom-vision-override",
        inline_images=[
            InlineImageAttachment(
                filename="chart.png",
                mime_type="image/png",
                image_url="data:image/png;base64,AAAA",
            )
        ],
    )
    events = [ev async for ev in qr.stream_route(req)]
    assert any(ev.event == "done" and ev.data["model_name"] == "custom-vision-override" for ev in events)
    assert captured_models == ["custom-vision-override"]


# =====================================================================
# 2. SingleStepRouter: image transcripts, visual image delivery & image_asset citations
# =====================================================================


@pytest.mark.asyncio
async def test_single_step_reads_retrieved_image_visually_and_emits_image_asset_citation() -> None:
    doc_id = uuid4()
    chunk_id = uuid4()
    img_chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        chunk_type="image",
        content="Title: Q4 Revenue Growth. APAC: $42M, EMEA: $31M, Americas: $58M.",
        source="q4_deck.pdf",
        page=3,
        path="Financials > Figure 1",
        score=0.92,
        image_url="https://cdn.example.com/q4-fig1.png",
        asset_metadata=AssetMetadata(
            asset_id="a1",
            asset_key="s3://bucket/docs/q4-fig1.png",
            bbox=[10, 20, 300, 400],
        ),
    )

    # 1. Verify _format_chunks_section labels image transcript clearly both with & without internal IDs
    with_ids = SingleStepRouter._format_chunks_section([img_chunk], include_internal_ids=True)
    without_ids = SingleStepRouter._format_chunks_section([img_chunk], include_internal_ids=False)
    assert "[Transcribed text & visual description of figure]" in with_ids
    assert "[Transcribed text & visual description of figure]" in without_ids
    assert "Figure/Image transcript" in without_ids
    assert str(chunk_id) not in without_ids
    assert "s3://bucket" not in without_ids

    # 2. Verify _chunks_to_citations sets citation_type="image_asset" and carries image_url
    cits = _chunks_to_citations([img_chunk])
    assert len(cits) == 1
    assert cits[0].citation_type == "image_asset"
    assert cits[0].image_url == "https://cdn.example.com/q4-fig1.png"

    # 3. Verify SingleStepRouter attaches retrieved document image visually to multimodal LLM input
    captured_kwargs: list[dict] = []

    async def _fake_stream(**kwargs):
        captured_kwargs.append(kwargs)

        async def _gen():
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(
                            content="According to the figure [1], Americas reached $58M.",
                            tool_calls=None,
                        )
                    )
                ]
            )

        return _gen()

    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=_fake_stream)
    ss = SingleStepRouter(client=client, model_name="main-vision-model")

    with patch(
        "modules.router.personal_chat.multimodal.should_inline_image",
        return_value=False,
    ):
        events = [
            ev
            async for ev in ss.stream(
                SingleStepRequest(
                    query="What was Americas revenue in the Q4 figure?",
                    chunks=[img_chunk],
                )
            )
        ]

    assert len(captured_kwargs) == 1
    user_content = captured_kwargs[0]["messages"][1]["content"]
    assert isinstance(user_content, list)
    assert any(
        b.get("type") == "image_url"
        and b["image_url"]["url"] == "https://cdn.example.com/q4-fig1.png"
        for b in user_content
    )
    cit_events = [ev for ev in events if ev.event == "citations"]
    assert len(cit_events) == 1
    assert cit_events[0].data["citations"][0]["citation_type"] == "image_asset"
    assert cit_events[0].data["citations"][0]["image_url"] == "https://cdn.example.com/q4-fig1.png"


# =====================================================================
# 3. ChildLabourer receives inline_images and inline_documents
# =====================================================================


@pytest.mark.asyncio
async def test_child_labourer_forwards_inline_images_and_docs_in_propose_action() -> None:
    captured_act_messages: list[dict] = []

    async def _fake_parse(**kwargs):
        msgs = kwargs["messages"]
        wire_cls = kwargs["response_format"]
        if wire_cls.__name__ == "_VerifyWorkWire":
            raw = '{"passed": true, "feedback": "Verified.", "adjustment_instruction": null}'
        elif '"cycle": 1' in msgs[1]["content"]:
            raw = (
                '{"decision": "act", "reasoning": "Inspect the attached diagram", '
                '"tool_thoughts": [], "draft_answer": null, "blocker_reason": null, '
                '"end_goal_criteria": ["Explain diagram"], '
                '"satisfied_criteria_ids": [], "blocked_criteria_ids": []}'
            )
        else:
            raw = (
                '{"decision": "verify", "reasoning": "Done", '
                '"tool_thoughts": [], "draft_answer": "Diagram shows 3 nodes.", '
                '"blocker_reason": null, "end_goal_criteria": [], '
                '"satisfied_criteria_ids": ["c1"], "blocked_criteria_ids": []}'
            )
        parsed = wire_cls.model_validate_json(raw)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=raw, parsed=parsed))]
        )

    async def _fake_create(**kwargs):
        captured_act_messages.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="The attached screenshot shows 3 microservices.",
                        tool_calls=[],
                    )
                )
            ]
        )

    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=_fake_create)
    client.chat.completions.parse = AsyncMock(side_effect=_fake_parse)

    worker = ChildLabourer(client=client, model_name="worker-vision-model", retry_policy=None)
    task = ChildLabourerInput(
        task_id="t1",
        title="Read diagram",
        goal="Explain attached diagram",
        instruction="Describe what the diagram shows.",
        inline_images=[
            InlineImageAttachment(
                filename="arch.png",
                mime_type="image/png",
                image_url="data:image/png;base64,BBBB",
            )
        ],
        inline_documents=[
            InlineDocumentAttachment(
                document_id=uuid4(),
                filename="notes.txt",
                file_type="txt",
                status="pending",
                content_text="Cluster uses active-active replication.",
            )
        ],
        model_name="override-worker-vision",
        route=PipelineRoute.MULTI_STEP,
    )

    out_state = await worker.graph.ainvoke({"task": task})
    assert out_state["result"].status == "succeeded"
    assert len(captured_act_messages) == 1
    assert captured_act_messages[0]["model"] == "override-worker-vision"
    sys_msg = captured_act_messages[0]["messages"][0]["content"]
    user_msg = captured_act_messages[0]["messages"][1]["content"]
    assert "Cluster uses active-active replication." in sys_msg
    assert isinstance(user_msg, list)
    assert any(
        b.get("type") == "image_url" and b["image_url"]["url"] == "data:image/png;base64,BBBB"
        for b in user_msg
    )


# =====================================================================
# 4. Tool retrieval retains `inspect_image` when S3 image chunks are present
# =====================================================================


@pytest.mark.asyncio
async def test_select_route_tools_retains_inspect_image_when_image_chunks_exist() -> None:
    def _tool(name: str, desc: str) -> ToolCatalogItem:
        return ToolCatalogItem(
            tool_id=str(uuid4()),
            server_slug="builtin-mcp",
            server_name="Built-in",
            tool_name=name,
            description=desc,
            input_schema={"type": "object", "properties": {}},
            risk_level=MCPToolRisk.READ_ONLY,
            effective_approval_mode=MCPApprovalMode.AUTO_APPROVE,
        )

    authorized = [
        _tool("run_duckdb_sql", "Run SQL queries on DuckDB tables for spreadsheet numbers."),
        _tool("search_document_chunks", "Search document chunks using hybrid search."),
        _tool("read_document_section", "Read document sections and pages sequentially."),
        _tool("browse_document_outline", "Browse headings and page outline of a document."),
        _tool("inspect_image", "Visually inspect an S3 image or chart with a vision model."),
    ]
    img_chunk = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        chunk_type="image",
        content="Revenue bar chart",
        score=0.9,
        asset_metadata=AssetMetadata(asset_id="a1", asset_key="s3://bucket/fig.png"),
    )

    retriever = AdaptiveToolRetriever(vector_store=None, reranker=None, max_k=3, bypass_threshold=3)
    res = await select_route_tools(
        retriever=retriever,
        authorized_tools=authorized,
        thoughts=["search spreadsheet revenue numbers and read document sections"],
        chunks=[img_chunk],
        max_total=3,
    )
    selected_names = [t.tool_name for t in res.tools]
    assert "inspect_image" in selected_names
    assert len(selected_names) <= 3


# =====================================================================
# 5. PDFChunker image deduplication, path enrichment & verbatim transcription prompt
# =====================================================================


def test_pdf_chunker_merges_placeholder_image_chunks_and_links_neighbors() -> None:
    doc_id = uuid4()
    text_chunk = DocumentChunk(
        document_id=doc_id,
        id=uuid4(),
        type="text",
        content="Section 2 discusses system architecture.",
        embed_text="Architecture\nSection 2 discusses system architecture.",
        metadata=DocumentMetadata(source="paper.pdf", page=2, path="2. Architecture"),
    )
    placeholder_img = DocumentChunk(
        document_id=doc_id,
        id=uuid4(),
        type="image",
        content="Figure 1",
        embed_text="2. Architecture\nFigure 1",
        metadata=DocumentMetadata(
            source="paper.pdf",
            page=2,
            path="2. Architecture",
            prev_id=text_chunk.id,
        ),
        asset_metadata=AssetMetadata(asset_id="placeholder", bbox=[10, 20, 200, 300]),
    )
    described_img = DocumentChunk(
        document_id=doc_id,
        id=placeholder_img.id,
        type="image",
        content="Gateway -> Auth Service -> PostgreSQL (99.95% SLA).",
        embed_text="2. Architecture\nFigure 1\nGateway -> Auth Service -> PostgreSQL (99.95% SLA).",
        metadata=DocumentMetadata(
            source="paper.pdf",
            page=2,
            path="2. Architecture",
            prev_id=text_chunk.id,
        ),
        asset_metadata=AssetMetadata(asset_id="real_fig_1", bbox=[10, 20, 200, 300]),
    )
    extra_described_img = DocumentChunk(
        document_id=doc_id,
        id=uuid4(),
        type="image",
        content="Latency chart: p50=12ms, p99=48ms.",
        embed_text="2. Architecture > Figure 2\nLatency chart: p50=12ms, p99=48ms.",
        metadata=DocumentMetadata(
            source="paper.pdf",
            page=2,
            path="2. Architecture > Figure 2",
        ),
        asset_metadata=AssetMetadata(asset_id="real_fig_2", bbox=[10, 320, 200, 500]),
    )

    merged = PDFChunker._merge_described_image_chunks(
        base_chunks=[text_chunk, placeholder_img],
        described_image_chunks=[described_img, extra_described_img],
    )

    img_chunks = [c for c in merged if c.type == "image"]
    assert len(img_chunks) == 2
    assert all("Gateway" in (c.content or "") or "Latency" in (c.content or "") for c in img_chunks)
    assert extra_described_img.metadata.prev_id == text_chunk.id


@pytest.mark.asyncio
async def test_base_chunker_describe_image_chunks_uses_verbatim_ocr_prompt() -> None:
    class _DummyChunker(BaseChunker):
        def chunk(self, *args, **kwargs):
            return []

    captured_prompts: list[str] = []

    async def _fake_create(**kwargs):
        captured_prompts.append(kwargs["messages"][0]["content"][0]["text"])
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="Invoice #INV-2026-09 | Total Due: $14,250.00 | Net 30"
                    )
                )
            ]
        )

    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=_fake_create)

    chunk = DocumentChunk(
        document_id=uuid4(),
        id=uuid4(),
        type="image",
        metadata=DocumentMetadata(source="doc.pdf", page=1, path="Billing > Figure 1"),
        asset_metadata=AssetMetadata(asset_id="fig1", bbox=[0, 0, 200, 200]),
    )
    img = Image.new("RGB", (220, 220), color=(255, 255, 255))
    pairs = await _DummyChunker().describe_image_chunks(
        [ImageTask(chunk=chunk, image=img, caption="Invoice scan")],
        vlm_client=client,
        vlm_name="vision-model",
        image_from_pdf=True,
    )

    assert len(pairs) == 1
    assert "INV-2026-09" in (pairs[0][0].content or "")
    assert "3-5 sentences" not in captured_prompts[0]
    assert "Transcribe ALL legible text" in captured_prompts[0]


# =====================================================================
# 6. Digital PDFs with embedded images also render image-bearing pages in-flight
# =====================================================================


def test_attachment_loader_extracts_embedded_image_pages_from_digital_pdf() -> None:
    pdf_bytes = _make_pdf_with_text_and_image()
    extracted = _extract_pdf_sync(pdf_bytes, "arch.pdf", max_tokens=2000)

    assert "Quarterly architecture overview" in extracted["content_text"]
    assert len(extracted["page_images"]) == 1
    assert extracted["page_images"][0]["image_url"].startswith("data:image/")
    assert "Page 1 of 1" in extracted["page_images"][0]["filename"]


# =====================================================================
# 7. Orchestrator enriches image citations with chunk_asset_id and presigned imageUrl
# =====================================================================


@pytest.mark.asyncio
async def test_orchestrator_enriches_image_citations_with_chunk_asset_id_and_image_url() -> None:
    user_id = uuid4()
    doc_id = uuid4()
    chunk_id = uuid4()
    asset_id = uuid4()

    class _FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            return False

    class _FakeChatRepo:
        def __init__(self, db):
            self.db = db

        async def get_owned_documents_by_ids(self, *, owner_user_id, document_ids):
            return [
                SimpleNamespace(
                    id=doc_id,
                    filename="architecture.pdf",
                    file_type="pdf",
                    mime_type="application/pdf",
                )
            ]

        async def get_owned_chunk_assets_by_chunk_ids(self, *, owner_user_id, chunk_ids):
            return [
                SimpleNamespace(
                    id=asset_id,
                    chunk_id=chunk_id,
                    storage_key="assets/doc/fig1.png",
                    bbox=[5, 10, 200, 300],
                )
            ]

    fake_s3 = MagicMock()
    fake_s3.generate_download_url = AsyncMock(
        return_value="https://s3.example.com/signed-fig1.png"
    )
    fake_loader = SimpleNamespace(s3=fake_s3)

    orch = ChatOrchestratorService(
        query_router=MagicMock(),
        memory_service=MagicMock(),
        run_manager=AgentRunManager(),
        session_factory_provider=lambda: lambda: _FakeSession(),
        attachment_loader=fake_loader,  # type: ignore[arg-type]
    )

    with patch("modules.personal_chat.agent.orchestrator.ChatRepository", _FakeChatRepo):
        enriched_internal, client_sse = await orch._enrich_citations_isolated(
            owner_user_id=user_id,
            raw_citations=[
                {
                    "citation_index": 1,
                    "citation_type": "image_asset",
                    "chunk_type": "image",
                    "chunk_id": str(chunk_id),
                    "document_id": str(doc_id),
                    "page": 2,
                    "excerpt": "System diagram showing API gateway.",
                }
            ],
            answer_text="As shown in the diagram [1], traffic flows through the API gateway.",
        )

    assert len(enriched_internal) == 1
    assert enriched_internal[0]["chunk_asset_id"] == asset_id
    assert enriched_internal[0]["citation_type"] == "image_asset"
    assert enriched_internal[0]["image_url"] == "https://s3.example.com/signed-fig1.png"

    assert len(client_sse) == 1
    assert client_sse[0]["citationType"] == "image_asset"
    assert client_sse[0]["chunkAssetId"] == str(asset_id)
    assert client_sse[0]["imageUrl"] == "https://s3.example.com/signed-fig1.png"
    assert client_sse[0]["documentFilename"] == "architecture.pdf"
