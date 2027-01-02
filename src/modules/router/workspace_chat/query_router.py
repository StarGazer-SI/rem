"""Workspace Chat QueryRouter extending shared ``QueryRouter`` with DeBERTa engagement gate."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from openai import AsyncOpenAI

from clients.web_search_client import is_web_search_available
from modules.model_memory.shared.schema import ConversationMemoryPort
from modules.router.guardrails import (
    AUTONOMOUS_TOPIC_CONTINUITY_RULE,
    INTERNAL_NON_DISCLOSURE_RULE,
)
from modules.router.shared.query_router import QueryRouter
from modules.router.shared.snapshot import SnapshotRouter
from modules.router.workspace_chat.engagement_gate import (
    EngagementDecision,
    EngagementRequest,
    WorkspaceEngagementClassifier,
)

WORKSPACE_ROUTER_SYSTEM_INSTRUCTION = (
    "Classify the engaged message from a multi-user Workspace team channel into the LIGHTEST capable route. "
    "Never over-complicate simple queries.\n"
    "Routes:\n"
    "- snapshot: greetings, pleasantries, thanks, small talk, simple everyday facts or timeless general knowledge "
    "(e.g., colors, capitals, basic science, common definitions/concepts, trivia), basic math, rephrasing, grammar, "
    "general writing/coding help needing no workspace files or tools, "
    "OR explaining/reading a directly attached image (`has_inline_images=true`) without cross-referencing documents.\n"
    "- single_step: direct question that specifically asks about workspace/channel uploaded documents, policies, runbooks, "
    "tables, figures, or earlier channel discussion details.\n"
    "- multi_step: ONLY when explicitly comparing/synthesizing MULTIPLE sources or revisions, or conducting iterative multi-tool investigation. "
    "NEVER choose multi_step for greetings, casual chat, or a single simple question.\n"
    "- agentic: ONLY for multi-deliverable team workflows, drafting/updating Canvas documents, or external side-effecting tool actions/HIL. "
    "NEVER choose agentic for greetings, casual chat, or simple Q&A.\n"
    "CRITICAL: Always choose `snapshot` with high confidence (>=0.9) for greetings, pleasantries, and generic/timeless general-knowledge questions "
    "(such as asking about colors, simple facts, definitions, or casual chat) — EVEN WHEN `has_pinned_documents=true` or recent turns discussed documents. "
    "Only use `single_step` when the query genuinely needs uploaded workspace files or earlier channel specifics."
)

WORKSPACE_ROUTER_SYSTEM_INSTRUCTION_WITH_WEB = (
    "Classify the engaged message from a multi-user Workspace team channel into the LIGHTEST capable route. "
    "Never over-complicate simple queries.\n"
    "Routes:\n"
    "- snapshot: greetings, pleasantries, thanks, small talk, simple everyday facts or timeless general knowledge "
    "(e.g., colors, capitals, basic science, common definitions/concepts, trivia), basic math, rephrasing, grammar, "
    "general writing/coding help needing no files/web/tools, "
    "OR explaining/reading a directly attached image (`has_inline_images=true`) without cross-referencing documents.\n"
    "- single_step: direct question that specifically asks about workspace/channel uploaded documents, policies, runbooks, "
    "tables, figures, earlier channel discussion details, a pasted URL, OR strictly time-sensitive/live web updates, recent news, or real-time prices/events.\n"
    "- multi_step: ONLY when explicitly comparing/synthesizing MULTIPLE documents or web sources, revisions, or conducting iterative multi-tool investigation. "
    "NEVER choose multi_step for greetings, casual chat, or a single simple question.\n"
    "- agentic: ONLY for multi-deliverable team workflows, drafting/updating Canvas documents, or external side-effecting tool actions/HIL. "
    "NEVER choose agentic for greetings, casual chat, or simple Q&A.\n"
    "CRITICAL: Always choose `snapshot` with high confidence (>=0.9) for greetings, pleasantries, and generic/timeless general-knowledge questions "
    "(such as asking about colors, simple facts, definitions, or casual chat) — EVEN WHEN `has_pinned_documents=true` or recent turns discussed documents. "
    "Only use `single_step` when the query genuinely needs uploaded workspace files, earlier channel specifics, or live web lookup."
)

WORKSPACE_SNAPSHOT_INSTRUCTION = (
    "You are Rem, a helpful AI teammate participating in a shared multi-user Workspace channel. "
    "Incoming teammate messages may include speaker names in brackets (e.g. [Alice]: ...) for context. "
    "NEVER prefix your own reply with [rem]:, [Rem]:, or any speaker bracket — reply directly with your answer. "
    "Respond concisely, clearly, and neutrally while respecting team context and shared Workspace rules.\n"
    f"{AUTONOMOUS_TOPIC_CONTINUITY_RULE}\n"
    f"{INTERNAL_NON_DISCLOSURE_RULE}"
)


def _get_workspace_router_system_instruction() -> str:
    return (
        WORKSPACE_ROUTER_SYSTEM_INSTRUCTION_WITH_WEB
        if is_web_search_available()
        else WORKSPACE_ROUTER_SYSTEM_INSTRUCTION
    )


class WorkspaceQueryRouter(QueryRouter):
    """Multi-user Workspace Chat router wrapping shared ``QueryRouter``.

    Differences from Personal Chat ``QueryRouter``:
    - Exposes Stage-0 ``WorkspaceEngagementClassifier`` (DeBERTa + deterministic overrides),
      which already suppresses unmentioned human-to-human greetings before routing.
    - Keeps the 0ms greeting/pleasantry fast-path enabled so direct greetings to Rem
      (e.g. ``@rem hi``) reply immediately via Snapshot without creating a plan.
    - Uses multi-speaker aware system instructions for classification & Snapshot replies.
    """

    def __init__(
        self,
        *,
        model_name: str | None = None,
        execution_model_name: str | None = None,
        client: AsyncOpenAI | None = None,
        memory_service: ConversationMemoryPort | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
        engagement_gate: WorkspaceEngagementClassifier | None = None,
        **kwargs: Any,
    ) -> None:
        self.engagement_gate = engagement_gate or WorkspaceEngagementClassifier()
        if kwargs.get("snapshot_router") is None:
            kwargs["snapshot_router"] = SnapshotRouter(
                model_name=execution_model_name or model_name,
                client=client,
                base_instruction=WORKSPACE_SNAPSHOT_INSTRUCTION,
            )
        super().__init__(
            model_name=model_name,
            execution_model_name=execution_model_name,
            client=client,
            memory_service=memory_service,
            checkpointer=checkpointer,
            enable_greeting_fast_path=True,
            router_system_instruction=_get_workspace_router_system_instruction(),
            **kwargs,
        )

    async def evaluate_engagement(
        self,
        request: EngagementRequest,
    ) -> EngagementDecision:
        """Run Stage-0 deterministic overrides + DeBERTa zero-shot NLI engagement gate."""
        return await self.engagement_gate.evaluate(request)


__all__ = [
    "WORKSPACE_ROUTER_SYSTEM_INSTRUCTION",
    "WORKSPACE_ROUTER_SYSTEM_INSTRUCTION_WITH_WEB",
    "WORKSPACE_SNAPSHOT_INSTRUCTION",
    "WorkspaceQueryRouter",
]
