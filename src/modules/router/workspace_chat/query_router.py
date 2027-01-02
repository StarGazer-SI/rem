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
    "Classify the engaged message from a multi-user Workspace team channel into the lightest capable route.\n"
    "Routes:\n"
    "- snapshot: direct concise answer, rephrasing, basic math, static general knowledge needing no files/tools, "
    "OR explaining/reading a directly attached image (`has_inline_images=true`) without cross-referencing documents.\n"
    "- single_step: direct question about workspace/channel docs (`has_pinned_documents=true` or `has_inline_documents=true`), "
    "policies, tables, images, or earlier channel discussion details.\n"
    "- multi_step: comparing/synthesizing multiple sources, revisions, or iterative multi-tool investigation.\n"
    "- agentic: multi-deliverable team workflows, drafting/updating documents, or external side-effecting actions/HIL.\n"
    "When `has_pinned_documents=true` or `has_inline_documents=true`, prefer single_step whenever the question could relate to uploaded files. "
    "When unsure between snapshot and single_step, choose single_step."
)

WORKSPACE_ROUTER_SYSTEM_INSTRUCTION_WITH_WEB = (
    "Classify the engaged message from a multi-user Workspace team channel into the lightest capable route.\n"
    "Routes:\n"
    "- snapshot: direct concise answer, rephrasing, basic math, timeless static general knowledge needing no files/web/tools, "
    "OR explaining/reading a directly attached image (`has_inline_images=true`) without cross-referencing documents.\n"
    "- single_step: direct question about workspace/channel docs (`has_pinned_documents=true` or `has_inline_documents=true`), "
    "policies, tables, images, earlier channel discussion details, OR factual explanations/definitions, live web updates, recent news, or a pasted URL where grounded web sources add value.\n"
    "- multi_step: comparing/synthesizing multiple documents or web sources, revisions, or iterative multi-tool investigation.\n"
    "- agentic: multi-deliverable team workflows, drafting/updating documents, or external side-effecting actions/HIL.\n"
    "When `has_pinned_documents=true` or `has_inline_documents=true`, prefer single_step whenever the question could relate to uploaded files. "
    "When unsure between snapshot and single_step, choose single_step."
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
    - Disables ``greetings.txt`` 0ms auto-snapshot fast-path (team greetings are for humans).
    - Uses multi-speaker aware system instructions for classification & Snapshot replies.
    - Exposes Stage-0 ``WorkspaceEngagementClassifier`` (DeBERTa + deterministic overrides).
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
            enable_greeting_fast_path=False,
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
