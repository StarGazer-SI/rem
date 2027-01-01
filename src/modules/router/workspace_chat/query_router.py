"""Workspace Chat QueryRouter extending shared ``QueryRouter`` with DeBERTa engagement gate."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from openai import AsyncOpenAI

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
    "- snapshot: direct concise answer, rephrasing, basic math, or static general knowledge needing no files/tools.\n"
    "- single_step: direct question about workspace docs, earlier channel discussion details, tables, or live web lookup.\n"
    "- multi_step: comparing/synthesizing multiple sources, revisions, or iterative multi-tool investigation.\n"
    "- agentic: multi-deliverable team workflows, drafting/updating documents, or external side-effecting actions/HIL.\n"
    "When unsure between snapshot and single_step, choose single_step."
)

WORKSPACE_SNAPSHOT_INSTRUCTION = (
    "You are a helpful AI teammate participating in a shared multi-user Workspace channel. "
    "Messages from teammates include their display names in brackets (e.g. [Alice]: ...). "
    "Respond concisely, clearly, and neutrally to the engaged question while respecting team context "
    "and shared Workspace rules.\n"
    f"{AUTONOMOUS_TOPIC_CONTINUITY_RULE}\n"
    f"{INTERNAL_NON_DISCLOSURE_RULE}"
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
            router_system_instruction=WORKSPACE_ROUTER_SYSTEM_INSTRUCTION,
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
    "WORKSPACE_SNAPSHOT_INSTRUCTION",
    "WorkspaceQueryRouter",
]
