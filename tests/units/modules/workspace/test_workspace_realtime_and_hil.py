from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from exceptions.app_exception import BadRequestException, ForbiddenException
from modules.workspace.model import (
    ALL_WORKSPACE_PERMISSIONS,
    ChannelAIMode,
    ChannelType,
    ChannelVisibility,
    WorkspaceHILStatus,
    WorkspaceMessageSenderType,
    WorkspaceMessageStatus,
    WorkspaceRole,
)
from modules.workspace.realtime import WorkspaceRealtimeHub
from modules.workspace.schema import (
    DecideWorkspaceHILRequest,
    RegenerateWorkspaceMessageRequest,
)
from modules.workspace.service import WorkspaceService


class _FakeWebSocket:
    def __init__(self) -> None:
        self.accepted = False
        self.sent: list[dict] = []

    async def accept(self) -> None:
        self.accepted = True

    async def send_text(self, text: str) -> None:
        self.sent.append(json.loads(text))


@pytest.mark.asyncio
async def test_workspace_realtime_hub_broadcasts_and_serializes_ai_stream_queue() -> None:
    hub = WorkspaceRealtimeHub()
    channel_id = uuid4()
    ws_a = _FakeWebSocket()
    ws_b = _FakeWebSocket()

    peer_a = await hub.connect(
        channel_id=channel_id,
        websocket=ws_a,  # type: ignore[arg-type]
        user_id=uuid4(),
        display_name="Alice",
    )
    await hub.connect(
        channel_id=channel_id,
        websocket=ws_b,  # type: ignore[arg-type]
        user_id=uuid4(),
        display_name="Bob",
    )

    assert len(hub.list_presence(channel_id)) == 2
    await hub.broadcast_json(
        channel_id,
        {"type": "message_created", "payload": {"content": "hello team"}},
        publish_redis=False,
    )
    assert len(ws_a.sent) == 1
    assert len(ws_b.sent) == 1
    assert ws_a.sent[0]["payload"]["content"] == "hello team"
    assert ws_a.sent[0]["seq"] == 1

    # Verify strict FIFO serialization of AI runs per channel/thread
    order: list[str] = []
    running = 0
    peak = 0

    async def _job(label: str) -> None:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.02)
        order.append(label)
        running -= 1

    pos1 = hub.enqueue_stream_job(channel_id, lambda: _job("first"))
    pos2 = hub.enqueue_stream_job(channel_id, lambda: _job("second"))
    pos3 = hub.enqueue_stream_job(channel_id, lambda: _job("third"))

    assert pos1 == 1
    assert pos2 >= 2
    assert pos3 >= 3

    await hub.wait_stream_idle(channel_id)
    assert peak == 1
    assert order == ["first", "second", "third"]

    await hub.disconnect(channel_id=channel_id, client_id=peer_a.client_id)
    assert len(hub.list_presence(channel_id)) == 1


@pytest.mark.asyncio
async def test_hil_decision_enforces_assigned_user_or_admin_only() -> None:
    ws_id = uuid4()
    channel_id = uuid4()
    approval_id = uuid4()
    run_id = uuid4()
    assigned_user = uuid4()
    other_member = uuid4()
    admin_user = uuid4()

    def _make_approval() -> SimpleNamespace:
        return SimpleNamespace(
            id=approval_id,
            workspace_id=ws_id,
            channel_id=channel_id,
            thread_id=None,
            run_id=run_id,
            assigned_to_user_id=assigned_user,
            decided_by_user_id=None,
            tool_name="update_external_ticket",
            action_summary="Update Jira ticket #123",
            payload_json={},
            status=WorkspaceHILStatus.PENDING,
            user_feedback=None,
            expires_at=None,
            decided_at=None,
            created_at=datetime.now(timezone.utc),
        )

    fake_db = SimpleNamespace(commit=AsyncMock(), refresh=AsyncMock())
    hub = WorkspaceRealtimeHub()
    svc = WorkspaceService(db=fake_db, realtime_hub=hub)  # type: ignore[arg-type]

    # 1. Unrelated workspace MEMBER is strictly forbidden from approving another user's HIL
    svc.repo.get_membership = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(user_id=other_member, role=WorkspaceRole.MEMBER)
    )
    svc.repo.resolve_effective_permissions = AsyncMock(return_value=(set(), []))  # type: ignore[method-assign]
    svc.repo.get_hil_approval = AsyncMock(return_value=_make_approval())  # type: ignore[method-assign]

    with pytest.raises(ForbiddenException) as exc_info:
        await svc.decide_hil_approval(
            workspace_id=ws_id,
            approval_id=approval_id,
            actor_user_id=other_member,
            payload=DecideWorkspaceHILRequest(approved=True),
            schedule_resume=False,
        )
    assert exc_info.value.error_code == "WORKSPACE_HIL_FORBIDDEN"

    # 2. The assigned user CAN approve
    approval_for_assignee = _make_approval()
    svc.repo.get_membership = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(user_id=assigned_user, role=WorkspaceRole.MEMBER)
    )
    svc.repo.resolve_effective_permissions = AsyncMock(return_value=(set(), []))  # type: ignore[method-assign]
    svc.repo.get_hil_approval = AsyncMock(return_value=approval_for_assignee)  # type: ignore[method-assign]
    svc.repo.get_agent_run = AsyncMock(return_value=None)  # type: ignore[method-assign]
    svc.repo.get_channel = AsyncMock(return_value=None)  # type: ignore[method-assign]

    res_assignee = await svc.decide_hil_approval(
        workspace_id=ws_id,
        approval_id=approval_id,
        actor_user_id=assigned_user,
        payload=DecideWorkspaceHILRequest(approved=True, user_feedback="Go ahead"),
        schedule_resume=False,
    )
    assert res_assignee.approval.status == WorkspaceHILStatus.APPROVED
    assert res_assignee.approval.decided_by_user_id == assigned_user

    # 3. A Workspace ADMIN can also approve/reject an HIL assigned to someone else
    approval_for_admin = _make_approval()
    svc.repo.get_membership = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(user_id=admin_user, role=WorkspaceRole.ADMIN)
    )
    svc.repo.resolve_effective_permissions = AsyncMock(  # type: ignore[method-assign]
        return_value=(set(ALL_WORKSPACE_PERMISSIONS), [])
    )
    svc.repo.get_hil_approval = AsyncMock(return_value=approval_for_admin)  # type: ignore[method-assign]

    res_admin = await svc.decide_hil_approval(
        workspace_id=ws_id,
        approval_id=approval_id,
        actor_user_id=admin_user,
        payload=DecideWorkspaceHILRequest(approved=False, user_feedback="Hold off"),
        schedule_resume=False,
    )
    assert res_admin.approval.status == WorkspaceHILStatus.REJECTED
    assert res_admin.approval.decided_by_user_id == admin_user


@pytest.mark.asyncio
async def test_private_channel_access_control() -> None:
    ws_id = uuid4()
    channel_id = uuid4()
    member_uid = uuid4()
    admin_uid = uuid4()

    private_channel = SimpleNamespace(
        id=channel_id,
        workspace_id=ws_id,
        name="exec-ops",
        channel_type=ChannelType.TEXT,
        visibility=ChannelVisibility.PRIVATE,
        ai_mode=ChannelAIMode.MENTION_ONLY,
    )

    fake_db = SimpleNamespace(commit=AsyncMock(), refresh=AsyncMock())
    svc = WorkspaceService(db=fake_db)  # type: ignore[arg-type]
    svc.repo.get_channel = AsyncMock(return_value=private_channel)  # type: ignore[method-assign]
    svc.repo.resolve_effective_permissions = AsyncMock(return_value=(set(), []))  # type: ignore[method-assign]
    svc.repo.has_channel_role_access = AsyncMock(return_value=False)  # type: ignore[method-assign]

    # Non-invited regular member is denied
    svc.repo.get_membership = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(user_id=member_uid, role=WorkspaceRole.MEMBER)
    )
    svc.repo.is_channel_member = AsyncMock(return_value=False)  # type: ignore[method-assign]

    with pytest.raises(ForbiddenException) as exc_info:
        await svc.require_channel_access(
            workspace_id=ws_id,
            channel_id=channel_id,
            user_id=member_uid,
        )
    assert exc_info.value.error_code == "WORKSPACE_CHANNEL_FORBIDDEN"

    # Invited private channel member succeeds
    svc.repo.is_channel_member = AsyncMock(return_value=True)  # type: ignore[method-assign]
    _, ch = await svc.require_channel_access(
        workspace_id=ws_id,
        channel_id=channel_id,
        user_id=member_uid,
    )
    assert ch.id == channel_id

    # Workspace Admin bypasses private channel membership check
    svc.repo.get_membership = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(user_id=admin_uid, role=WorkspaceRole.ADMIN)
    )
    svc.repo.is_channel_member = AsyncMock(return_value=False)  # type: ignore[method-assign]
    _, ch_admin = await svc.require_channel_access(
        workspace_id=ws_id,
        channel_id=channel_id,
        user_id=admin_uid,
    )
    assert ch_admin.id == channel_id


@pytest.mark.asyncio
async def test_regenerate_assistant_message_is_non_destructive_and_flagged() -> None:
    ws_id = uuid4()
    channel_id = uuid4()
    thread_id = uuid4()
    actor_id = uuid4()
    human_msg_id = uuid4()
    orig_asst_id = uuid4()
    new_asst_id = uuid4()
    run_id = uuid4()
    now = datetime.now(timezone.utc)

    channel = SimpleNamespace(
        id=channel_id,
        workspace_id=ws_id,
        name="engineering",
        channel_type=ChannelType.TEXT,
        visibility=ChannelVisibility.PUBLIC,
        ai_mode=ChannelAIMode.AUTO_ASSIST,
        custom_instructions=None,
    )
    human_msg = SimpleNamespace(
        id=human_msg_id,
        workspace_id=ws_id,
        channel_id=channel_id,
        thread_id=thread_id,
        sender_type=WorkspaceMessageSenderType.HUMAN,
        sender_user_id=actor_id,
        reply_to_message_id=None,
        content="Explain our deployment checklist",
        status=WorkspaceMessageStatus.COMPLETED,
        turn_index=1,
        is_deleted=False,
    )
    orig_asst_msg = SimpleNamespace(
        id=orig_asst_id,
        workspace_id=ws_id,
        channel_id=channel_id,
        thread_id=thread_id,
        sender_type=WorkspaceMessageSenderType.ASSISTANT,
        sender_user_id=None,
        reply_to_message_id=human_msg_id,
        content="Original answer v1",
        status=WorkspaceMessageStatus.COMPLETED,
        turn_index=2,
        is_deleted=False,
    )

    created_messages: list[SimpleNamespace] = []

    async def _create_message(**kwargs):
        msg = SimpleNamespace(
            id=new_asst_id,
            workspace_id=kwargs["workspace_id"],
            channel_id=kwargs["channel_id"],
            thread_id=kwargs["thread_id"],
            sender_type=kwargs["sender_type"],
            sender_user_id=kwargs["sender_user_id"],
            reply_to_message_id=kwargs["reply_to_message_id"],
            content=kwargs["content"],
            status=kwargs["status"],
            turn_index=3,
            mentions_ai=False,
            mentioned_user_ids=[],
            mentioned_role_ids=[],
            edited_at=None,
            is_deleted=False,
            deleted_at=None,
            citations_json=[],
            metadata_json=dict(kwargs.get("metadata_json") or {}),
            created_at=now,
            updated_at=now,
        )
        created_messages.append(msg)
        return msg

    fake_db = SimpleNamespace(commit=AsyncMock(), refresh=AsyncMock())
    hub = WorkspaceRealtimeHub()
    svc = WorkspaceService(db=fake_db, realtime_hub=hub)  # type: ignore[arg-type]

    svc.repo.get_membership = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(user_id=actor_id, role=WorkspaceRole.MEMBER)
    )
    svc.repo.get_channel = AsyncMock(return_value=channel)  # type: ignore[method-assign]
    svc.repo.get_workspace_by_id = AsyncMock(return_value=SimpleNamespace(default_model="gpt-4.1"))  # type: ignore[method-assign]
    svc.repo.get_agent_run_by_response_message = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(trigger_message_id=human_msg_id)
    )
    svc.repo.resolve_display_names = AsyncMock(return_value={actor_id: "Alice"})  # type: ignore[method-assign]
    svc.repo.create_message = AsyncMock(side_effect=_create_message)  # type: ignore[method-assign]
    svc.repo.create_agent_run = AsyncMock(return_value=SimpleNamespace(id=run_id))  # type: ignore[method-assign]
    svc.repo.update_message_content = AsyncMock()  # type: ignore[method-assign]
    svc.repo.soft_delete_message = AsyncMock()  # type: ignore[method-assign]

    async def _get_message(_ws_id, mid):
        if mid == orig_asst_id:
            return orig_asst_msg
        if mid == human_msg_id:
            return human_msg
        return None

    svc.repo.get_message = AsyncMock(side_effect=_get_message)  # type: ignore[method-assign]

    # Regenerating a human message is rejected
    with pytest.raises(BadRequestException) as bad_exc:
        await svc.regenerate_message(
            workspace_id=ws_id,
            channel_id=channel_id,
            message_id=human_msg_id,
            user_id=actor_id,
            schedule_background=False,
        )
    assert bad_exc.value.error_code == "WORKSPACE_REGENERATE_ASSISTANT_ONLY"

    # Regenerating an assistant message creates a brand-new flagged message without touching original
    res = await svc.regenerate_message(
        workspace_id=ws_id,
        channel_id=channel_id,
        message_id=orig_asst_id,
        user_id=actor_id,
        payload=RegenerateWorkspaceMessageRequest(model_name="gpt-4.1"),
        schedule_background=False,
    )
    assert res.ai_engaged is True
    assert res.ai_run_id == run_id
    assert res.message.id == new_asst_id
    assert res.message.id != orig_asst_id
    assert res.message.is_regenerated is True
    assert res.message.regenerated_from_message_id == orig_asst_id
    assert res.message.regenerated_by_name == "Alice"
    assert res.message.model_name == "gpt-4.1"
    assert orig_asst_msg.content == "Original answer v1"
    assert orig_asst_msg.is_deleted is False
    svc.repo.update_message_content.assert_not_awaited()
    svc.repo.soft_delete_message.assert_not_awaited()

    # SSE stream handle is registered & accessible to any channel member
    handle = hub.get_run_stream(
        run_id=run_id, workspace_id=ws_id, channel_id=channel_id
    )
    assert handle is not None


@pytest.mark.asyncio
async def test_workspace_sse_run_stream_replays_sequenced_events() -> None:
    ws_id = uuid4()
    channel_id = uuid4()
    run_id = uuid4()
    viewer_id = uuid4()

    channel = SimpleNamespace(
        id=channel_id,
        workspace_id=ws_id,
        name="general",
        channel_type=ChannelType.TEXT,
        visibility=ChannelVisibility.PUBLIC,
        ai_mode=ChannelAIMode.AUTO_ASSIST,
    )

    fake_db = SimpleNamespace(commit=AsyncMock(), refresh=AsyncMock())
    hub = WorkspaceRealtimeHub()
    svc = WorkspaceService(db=fake_db, realtime_hub=hub)  # type: ignore[arg-type]
    svc.repo.get_membership = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(user_id=viewer_id, role=WorkspaceRole.MEMBER)
    )
    svc.repo.get_channel = AsyncMock(return_value=channel)  # type: ignore[method-assign]

    handle = hub.create_run_stream(
        run_id=run_id,
        workspace_id=ws_id,
        channel_id=channel_id,
        thread_id=None,
        owner_user_id=uuid4(),
    )
    await handle.publish(event="run_started", route=None, data={"run_id": str(run_id), "model_name": "gpt-4.1"})
    await handle.publish(event="token", route="snapshot", data={"delta": "Hello team"})
    await handle.publish(event="done", route="snapshot", data={"model_name": "gpt-4.1", "status": "completed"})
    await handle.mark_finished("Hello team")

    gen = await svc.stream_run_sse(
        workspace_id=ws_id,
        channel_id=channel_id,
        run_id=run_id,
        user_id=viewer_id,
        after_seq=1,
    )
    frames = [frame async for frame in gen]
    assert len(frames) == 2
    assert "event: token" in frames[0]
    assert "Hello team" in frames[0]
    assert "event: done" in frames[1]
    assert "gpt-4.1" in frames[1]
