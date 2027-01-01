from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from exceptions.app_exception import BadRequestException, ForbiddenException
from modules.coworkspace.model import WorkspaceDocStatus, WorkspaceDocType
from modules.router.workspace_chat.engagement_gate import EngagementDecision
from modules.workspace.collaboration_service import WorkspaceCollaborationService
from modules.workspace.governance_service import WorkspaceGovernanceService
from modules.workspace.model import (
    ALL_WORKSPACE_PERMISSIONS,
    ChannelAIMode,
    ChannelType,
    ChannelVisibility,
    WorkspaceHILStatus,
    WorkspaceMessageSenderType,
    WorkspaceMessageStatus,
    WorkspacePermission,
    WorkspaceRole,
)
from modules.workspace.realtime import WorkspaceRealtimeHub
from modules.workspace.repository import build_dm_key
from modules.workspace.schema import (
    CreateChannelDocumentRequest,
    DecideWorkspaceHILRequest,
    EditWorkspaceMessageRequest,
    InsertIntoChannelDocumentRequest,
    PinTopicToWorkspaceMemoryRequest,
    SendWorkspaceMessageRequest,
    ToggleReactionRequest,
    UpdateThreadRequest,
    UpdateUserSidebarPreferenceRequest,
)
from modules.workspace.service import WorkspaceService


@pytest.mark.asyncio
async def test_private_channel_grants_access_via_custom_role_and_blocks_dm_snooping() -> None:
    ws_id = uuid4()
    private_ch_id = uuid4()
    dm_ch_id = uuid4()
    finance_role_id = uuid4()
    member_uid = uuid4()
    admin_uid = uuid4()

    private_channel = SimpleNamespace(
        id=private_ch_id,
        workspace_id=ws_id,
        name="finance-ops",
        channel_type=ChannelType.TEXT,
        visibility=ChannelVisibility.PRIVATE,
        ai_mode=ChannelAIMode.MENTION_ONLY,
    )
    dm_channel = SimpleNamespace(
        id=dm_ch_id,
        workspace_id=ws_id,
        name="dm-123",
        channel_type=ChannelType.DM,
        visibility=ChannelVisibility.PRIVATE,
        ai_mode=ChannelAIMode.MENTION_ONLY,
    )

    fake_db = SimpleNamespace(commit=AsyncMock(), refresh=AsyncMock())
    svc = WorkspaceService(db=fake_db)  # type: ignore[arg-type]

    # 1. Member with @Finance custom role accesses private #finance-ops without explicit channel_members row
    svc.repo.get_membership = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(user_id=member_uid, role=WorkspaceRole.MEMBER)
    )
    svc.repo.get_channel = AsyncMock(return_value=private_channel)  # type: ignore[method-assign]
    svc.repo.is_channel_member = AsyncMock(return_value=False)  # type: ignore[method-assign]
    svc.repo.resolve_effective_permissions = AsyncMock(  # type: ignore[method-assign]
        return_value=(set(), [finance_role_id])
    )
    svc.repo.has_channel_role_access = AsyncMock(return_value=True)  # type: ignore[method-assign]

    _, ch = await svc.require_channel_access(
        workspace_id=ws_id, channel_id=private_ch_id, user_id=member_uid
    )
    assert ch.id == private_ch_id

    # 2. Even Workspace ADMIN is strictly forbidden from reading another user's DM!
    svc.repo.get_membership = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(user_id=admin_uid, role=WorkspaceRole.ADMIN)
    )
    svc.repo.get_channel = AsyncMock(return_value=dm_channel)  # type: ignore[method-assign]
    svc.repo.is_channel_member = AsyncMock(return_value=False)  # type: ignore[method-assign]

    with pytest.raises(ForbiddenException) as exc_info:
        await svc.require_channel_access(
            workspace_id=ws_id, channel_id=dm_ch_id, user_id=admin_uid
        )
    assert exc_info.value.error_code == "WORKSPACE_DM_FORBIDDEN"


@pytest.mark.asyncio
async def test_custom_role_approve_hil_permission_allows_hil_decision() -> None:
    ws_id = uuid4()
    approval_id = uuid4()
    assigned_user = uuid4()
    approver_member = uuid4()
    channel_id = uuid4()

    approval = SimpleNamespace(
        id=approval_id,
        workspace_id=ws_id,
        channel_id=channel_id,
        thread_id=None,
        run_id=uuid4(),
        assigned_to_user_id=assigned_user,
        decided_by_user_id=None,
        tool_name="deploy_release",
        action_summary="Approve production release",
        payload_json={},
        status=WorkspaceHILStatus.PENDING,
        user_feedback=None,
        expires_at=None,
        decided_at=None,
        created_at=datetime.now(timezone.utc),
    )

    fake_db = SimpleNamespace(commit=AsyncMock(), refresh=AsyncMock())
    svc = WorkspaceService(db=fake_db, realtime_hub=WorkspaceRealtimeHub())  # type: ignore[arg-type]
    svc.repo.get_membership = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(user_id=approver_member, role=WorkspaceRole.MEMBER)
    )
    svc.repo.resolve_effective_permissions = AsyncMock(  # type: ignore[method-assign]
        return_value=({WorkspacePermission.APPROVE_HIL.value}, [uuid4()])
    )
    svc.repo.get_hil_approval = AsyncMock(return_value=approval)  # type: ignore[method-assign]
    svc.repo.get_agent_run = AsyncMock(return_value=None)  # type: ignore[method-assign]
    svc.repo.get_channel = AsyncMock(return_value=None)  # type: ignore[method-assign]

    res = await svc.decide_hil_approval(
        workspace_id=ws_id,
        approval_id=approval_id,
        actor_user_id=approver_member,
        payload=DecideWorkspaceHILRequest(approved=True, user_feedback="Approved by @ReleaseLead"),
        schedule_resume=False,
    )
    assert res.approval.status == WorkspaceHILStatus.APPROVED
    assert res.approval.decided_by_user_id == approver_member


@pytest.mark.asyncio
async def test_announcement_channel_restricts_top_level_posts_and_role_mentions_suppress_ai() -> None:
    ws_id = uuid4()
    ch_id = uuid4()
    member_uid = uuid4()
    now = datetime.now(timezone.utc)

    ann_channel = SimpleNamespace(
        id=ch_id,
        workspace_id=ws_id,
        name="announcements",
        channel_type=ChannelType.ANNOUNCEMENT,
        visibility=ChannelVisibility.PUBLIC,
        ai_mode=ChannelAIMode.AUTO_ASSIST,
        custom_instructions=None,
    )

    fake_db = SimpleNamespace(commit=AsyncMock(), refresh=AsyncMock())
    fake_router = SimpleNamespace(
        evaluate_engagement=AsyncMock(
            return_value=EngagementDecision(
                engage=False,
                source="human_mention_suppressed",
                confidence=1.0,
                reason="Message mentions teammates/roles.",
            )
        )
    )
    svc = WorkspaceService(
        db=fake_db,  # type: ignore[arg-type]
        query_router=fake_router,  # type: ignore[arg-type]
        realtime_hub=WorkspaceRealtimeHub(),
    )
    svc.repo.get_membership = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(user_id=member_uid, role=WorkspaceRole.MEMBER)
    )
    svc.repo.get_channel = AsyncMock(return_value=ann_channel)  # type: ignore[method-assign]
    svc.repo.resolve_effective_permissions = AsyncMock(return_value=(set(), []))  # type: ignore[method-assign]

    # 1. Regular member cannot post top-level in announcement channel
    with pytest.raises(ForbiddenException) as exc_info:
        await svc.send_message(
            workspace_id=ws_id,
            channel_id=ch_id,
            user_id=member_uid,
            payload=SendWorkspaceMessageRequest(content="Unauthorized broadcast"),
            schedule_background=False,
        )
    assert exc_info.value.error_code == "WORKSPACE_ANNOUNCEMENT_POST_FORBIDDEN"

    # 2. Permitted role CAN post top-level, and @role mention sets has_human_mentions=True
    svc.repo.resolve_effective_permissions = AsyncMock(  # type: ignore[method-assign]
        return_value=({WorkspacePermission.POST_ANNOUNCEMENTS.value}, [])
    )
    role_id = uuid4()
    created_msg = SimpleNamespace(
        id=uuid4(),
        workspace_id=ws_id,
        channel_id=ch_id,
        thread_id=None,
        sender_type=WorkspaceMessageSenderType.HUMAN,
        sender_user_id=member_uid,
        reply_to_message_id=None,
        content="Hey @Finance please review Q3 numbers",
        status=WorkspaceMessageStatus.COMPLETED,
        turn_index=1,
        mentions_ai=False,
        mentioned_user_ids=[],
        mentioned_role_ids=[str(role_id)],
        edited_at=None,
        is_deleted=False,
        deleted_at=None,
        citations_json=[],
        metadata_json={},
        created_at=now,
        updated_at=now,
    )
    svc.repo.list_messages = AsyncMock(return_value=[])  # type: ignore[method-assign]
    svc.repo.get_pending_hil_for_stream = AsyncMock(return_value=None)  # type: ignore[method-assign]
    svc.repo.create_message = AsyncMock(return_value=created_msg)  # type: ignore[method-assign]
    svc.repo.upsert_read_state = AsyncMock(return_value=None)  # type: ignore[method-assign]
    svc.repo.resolve_display_names = AsyncMock(return_value={member_uid: "Alex"})  # type: ignore[method-assign]

    res = await svc.send_message(
        workspace_id=ws_id,
        channel_id=ch_id,
        user_id=member_uid,
        payload=SendWorkspaceMessageRequest(
            content="Hey @Finance please review Q3 numbers",
            mentioned_role_ids=[role_id],
        ),
        schedule_background=False,
    )
    assert res.ai_engaged is False
    eval_req = fake_router.evaluate_engagement.await_args.args[0]
    assert eval_req.has_human_mentions is True


@pytest.mark.asyncio
async def test_invite_redemption_checks_expiry_exhaustion_and_assigns_default_role() -> None:
    ws_id = uuid4()
    user_id = uuid4()
    default_role_id = uuid4()
    now = datetime.now(timezone.utc)

    fake_db = SimpleNamespace(commit=AsyncMock(), refresh=AsyncMock())
    gov = WorkspaceGovernanceService(db=fake_db)  # type: ignore[arg-type]

    # 1. Expired invite fails
    gov.repo.get_invite_by_code = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(
            workspace_id=ws_id,
            is_revoked=False,
            expires_at=now - timedelta(hours=1),
            max_uses=5,
            uses_count=0,
            default_role_id=None,
        )
    )
    with pytest.raises(BadRequestException) as exp_err:
        await gov.redeem_invite(code="EXPIRED1", user_id=user_id)
    assert exp_err.value.error_code == "WORKSPACE_INVITE_EXPIRED"

    # 2. Exhausted invite fails
    gov.repo.get_invite_by_code = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(
            workspace_id=ws_id,
            is_revoked=False,
            expires_at=now + timedelta(hours=24),
            max_uses=2,
            uses_count=2,
            default_role_id=None,
        )
    )
    with pytest.raises(BadRequestException) as exh_err:
        await gov.redeem_invite(code="FULL2", user_id=user_id)
    assert exh_err.value.error_code == "WORKSPACE_INVITE_EXHAUSTED"

    # 3. Valid invite joins workspace, assigns default custom role, and increments uses_count
    valid_inv = SimpleNamespace(
        workspace_id=ws_id,
        is_revoked=False,
        expires_at=now + timedelta(hours=24),
        max_uses=5,
        uses_count=0,
        default_role_id=default_role_id,
    )
    new_member = SimpleNamespace(id=uuid4(), workspace_id=ws_id, user_id=user_id, role=WorkspaceRole.MEMBER)
    ws_obj = SimpleNamespace(
        id=ws_id,
        name="Engineering",
        slug="engineering",
        description=None,
        created_by_user_id=uuid4(),
        default_model=None,
        is_archived=False,
        created_at=now,
        updated_at=now,
    )
    gov.repo.get_invite_by_code = AsyncMock(return_value=valid_inv)  # type: ignore[method-assign]
    gov.repo.get_membership = AsyncMock(return_value=None)  # type: ignore[method-assign]
    gov.repo.upsert_member = AsyncMock(return_value=new_member)  # type: ignore[method-assign]
    gov.repo.set_member_custom_roles = AsyncMock(return_value=[])  # type: ignore[method-assign]
    gov.repo.get_workspace_by_id = AsyncMock(return_value=ws_obj)  # type: ignore[method-assign]
    gov.repo.resolve_effective_permissions = AsyncMock(return_value=({"pin_messages"}, [default_role_id]))  # type: ignore[method-assign]

    joined = await gov.redeem_invite(code="VALID123", user_id=user_id)
    assert joined.workspace.id == ws_id
    assert valid_inv.uses_count == 1
    gov.repo.set_member_custom_roles.assert_awaited_once_with(
        workspace_id=ws_id, member_id=new_member.id, role_ids=[default_role_id]
    )


@pytest.mark.asyncio
async def test_per_user_sidebar_preference_is_isolated_per_account_and_resettable() -> None:
    ws_id = uuid4()
    user_a = uuid4()
    user_b = uuid4()
    store: dict[tuple[str, str], SimpleNamespace] = {}

    fake_db = SimpleNamespace(commit=AsyncMock(), refresh=AsyncMock())
    gov = WorkspaceGovernanceService(db=fake_db)  # type: ignore[arg-type]
    gov.repo.get_membership = AsyncMock(  # type: ignore[method-assign]
        side_effect=lambda w, u: SimpleNamespace(user_id=u, role=WorkspaceRole.MEMBER)
    )
    gov.repo.resolve_effective_permissions = AsyncMock(return_value=(set(), []))  # type: ignore[method-assign]

    async def _get_pref(w, u):
        return store.get((str(w), str(u)))

    async def _upsert_pref(*, workspace_id, user_id, category_order, channel_orders, dm_order, collapsed_category_ids):
        pref = SimpleNamespace(
            category_order=list(category_order),
            channel_orders=dict(channel_orders),
            dm_order=list(dm_order),
            collapsed_category_ids=list(collapsed_category_ids),
        )
        store[(str(workspace_id), str(user_id))] = pref
        return pref

    async def _delete_pref(w, u):
        return store.pop((str(w), str(u)), None) is not None

    gov.repo.get_user_sidebar_preference = _get_pref  # type: ignore[method-assign]
    gov.repo.upsert_user_sidebar_preference = _upsert_pref  # type: ignore[method-assign]
    gov.repo.delete_user_sidebar_preference = _delete_pref  # type: ignore[method-assign]

    # User A saves a custom drag-and-drop order
    saved_a = await gov.update_user_sidebar_preference(
        workspace_id=ws_id,
        user_id=user_a,
        payload=UpdateUserSidebarPreferenceRequest(
            category_order=["cat-2", "cat-1"],
            channel_orders={"cat-2": ["ch-9", "ch-3"]},
            dm_order=["dm-1"],
            collapsed_category_ids=["cat-1"],
        ),
    )
    assert saved_a.preference.has_custom_override is True
    assert saved_a.preference.category_order == ["cat-2", "cat-1"]

    # User B is completely unaffected
    pref_b = await gov.get_user_sidebar_preference(workspace_id=ws_id, user_id=user_b)
    assert pref_b.preference.has_custom_override is False
    assert pref_b.preference.category_order == []

    # User A resets back to workspace admin default
    reset_a = await gov.reset_user_sidebar_preference(workspace_id=ws_id, user_id=user_a)
    assert reset_a.preference.has_custom_override is False


@pytest.mark.asyncio
async def test_social_edit_delete_permissions_reactions_and_forum_solved_memory_pin() -> None:
    ws_id = uuid4()
    ch_id = uuid4()
    thread_id = uuid4()
    author_uid = uuid4()
    other_uid = uuid4()
    mod_uid = uuid4()
    msg_id = uuid4()
    now = datetime.now(timezone.utc)

    forum_ch = SimpleNamespace(
        id=ch_id,
        workspace_id=ws_id,
        name="q-and-a",
        channel_type=ChannelType.FORUM,
        visibility=ChannelVisibility.PUBLIC,
        ai_mode=ChannelAIMode.AUTO_ASSIST,
    )
    msg = SimpleNamespace(
        id=msg_id,
        workspace_id=ws_id,
        channel_id=ch_id,
        thread_id=thread_id,
        sender_type=WorkspaceMessageSenderType.HUMAN,
        sender_user_id=author_uid,
        reply_to_message_id=None,
        content="Use Redis Streams for fanout.",
        status=WorkspaceMessageStatus.COMPLETED,
        turn_index=2,
        mentions_ai=False,
        mentioned_user_ids=[],
        mentioned_role_ids=[],
        edited_at=None,
        is_deleted=False,
        deleted_at=None,
        citations_json=[],
        metadata_json={},
        created_at=now,
        updated_at=now,
    )
    thread = SimpleNamespace(
        id=thread_id,
        workspace_id=ws_id,
        channel_id=ch_id,
        parent_message_id=None,
        title="How should we scale WS broadcasts?",
        created_by_user_id=author_uid,
        ai_mode=ChannelAIMode.AUTO_ASSIST,
        turn_counter=2,
        tags=["architecture"],
        solved_message_id=None,
        source_document_id=None,
        source_document_quote=None,
        is_archived=False,
        last_message_at=now,
        created_at=now,
        updated_at=now,
    )

    added_rows: list[object] = []
    fake_db = SimpleNamespace(
        add=lambda obj: added_rows.append(obj),
        commit=AsyncMock(),
        refresh=AsyncMock(),
    )
    svc = WorkspaceService(db=fake_db, realtime_hub=WorkspaceRealtimeHub())  # type: ignore[arg-type]
    svc.repo.get_channel = AsyncMock(return_value=forum_ch)  # type: ignore[method-assign]
    svc.repo.get_message = AsyncMock(return_value=msg)  # type: ignore[method-assign]
    svc.repo.get_thread = AsyncMock(return_value=thread)  # type: ignore[method-assign]
    svc.repo.resolve_display_names = AsyncMock(return_value={author_uid: "Alex"})  # type: ignore[method-assign]
    svc.repo.get_reactions_for_messages = AsyncMock(return_value={msg_id: []})  # type: ignore[method-assign]
    svc.repo.get_attachments_for_messages = AsyncMock(return_value={msg_id: []})  # type: ignore[method-assign]
    svc.repo.get_pinned_message_ids = AsyncMock(return_value=set())  # type: ignore[method-assign]

    # 1. Another regular member cannot edit or delete author's message
    svc.repo.get_membership = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(user_id=other_uid, role=WorkspaceRole.MEMBER)
    )
    svc.repo.resolve_effective_permissions = AsyncMock(return_value=(set(), []))  # type: ignore[method-assign]

    with pytest.raises(ForbiddenException):
        await svc.edit_message(
            workspace_id=ws_id,
            channel_id=ch_id,
            message_id=msg_id,
            user_id=other_uid,
            payload=EditWorkspaceMessageRequest(content="Tampered"),
        )
    with pytest.raises(ForbiddenException):
        await svc.delete_message(
            workspace_id=ws_id, channel_id=ch_id, message_id=msg_id, user_id=other_uid
        )

    # 2. Forum thread author marks msg as Solved AND pins solved answer into Workspace Memory
    svc.repo.get_membership = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(user_id=author_uid, role=WorkspaceRole.MEMBER)
    )
    res_thread = await svc.update_thread(
        workspace_id=ws_id,
        channel_id=ch_id,
        thread_id=thread_id,
        user_id=author_uid,
        payload=UpdateThreadRequest(
            solved_message_id=msg_id,
            pin_solved_to_workspace_memory=True,
        ),
    )
    assert res_thread.thread.solved_message_id == msg_id
    assert len(added_rows) == 1  # WorkspaceMemory entry added!

    # 3. Moderator with DELETE_ANY_MESSAGE can soft-delete another user's message
    svc.repo.get_membership = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(user_id=mod_uid, role=WorkspaceRole.MEMBER)
    )
    svc.repo.resolve_effective_permissions = AsyncMock(  # type: ignore[method-assign]
        return_value=({WorkspacePermission.DELETE_ANY_MESSAGE.value}, [])
    )

    async def _soft_del(m):
        m.is_deleted = True
        m.deleted_at = now
        m.content = ""
        return m

    svc.repo.soft_delete_message = _soft_del  # type: ignore[method-assign]
    del_res = await svc.delete_message(
        workspace_id=ws_id, channel_id=ch_id, message_id=msg_id, user_id=mod_uid
    )
    assert del_res.message.is_deleted is True
    assert del_res.message.content == ""

    # 4. Toggle reaction broadcasts and returns summary
    svc.repo.toggle_reaction = AsyncMock(return_value=True)  # type: ignore[method-assign]
    svc.repo.get_reactions_for_messages = AsyncMock(  # type: ignore[method-assign]
        return_value={msg_id: [SimpleNamespace(emoji="🚀", user_id=mod_uid)]}
    )
    react_res = await svc.toggle_reaction(
        workspace_id=ws_id,
        channel_id=ch_id,
        message_id=msg_id,
        user_id=mod_uid,
        payload=ToggleReactionRequest(emoji="🚀"),
    )
    assert react_res.added is True
    assert react_res.reactions[0].emoji == "🚀"
    assert react_res.reactions[0].reacted_by_me is True


@pytest.mark.asyncio
async def test_topic_pulse_catch_me_up_spin_off_and_chat_doc_bridge() -> None:
    ws_id = uuid4()
    ch_id = uuid4()
    doc_id = uuid4()
    topic_id = uuid4()
    user_id = uuid4()
    now = datetime.now(timezone.utc)

    added_entries: list[object] = []
    fake_db = SimpleNamespace(
        add=lambda obj: added_entries.append(obj),
        commit=AsyncMock(),
        refresh=AsyncMock(),
        execute=AsyncMock(return_value=MagicMock(scalars=lambda: MagicMock(all=lambda: []))),
    )
    collab = WorkspaceCollaborationService(
        db=fake_db, realtime_hub=WorkspaceRealtimeHub()  # type: ignore[arg-type]
    )
    collab.ws_repo.can_user_access_workspace_doc = AsyncMock(return_value=True)  # type: ignore[method-assign]
    collab.ws_repo.get_channel = AsyncMock(  # type: ignore[method-assign]
        return_value=SimpleNamespace(
            id=ch_id, workspace_id=ws_id, ai_mode=ChannelAIMode.AUTO_ASSIST, turn_counter=10
        )
    )

    topic_obj = SimpleNamespace(
        id=topic_id,
        stream_id=ch_id,
        title="Q3 Launch Spec",
        summary_brief="Decided to launch on July 15 with Rem split canvas enabled.",
        turn_count=6,
        uncompacted_token_est=120,
        last_turn_index=9,
        is_active=True,
        is_current_focus=True,
        last_touched_at=now,
    )
    collab.mem_repo.get_topics_by_ids = AsyncMock(return_value=[topic_obj])  # type: ignore[method-assign]
    collab.mem_repo.create_topic_bucket = AsyncMock(return_value=topic_obj)  # type: ignore[method-assign]
    collab.mem_repo.list_topics_for_stream = AsyncMock(return_value=[topic_obj])  # type: ignore[method-assign]

    # 1. Catch-Me-Up builds digest from unread messages + active Topic Buckets
    collab.ws_repo.get_channel_read_states_map = AsyncMock(return_value={ch_id: 7})  # type: ignore[method-assign]
    collab.ws_repo.list_messages = AsyncMock(  # type: ignore[method-assign]
        return_value=[
            SimpleNamespace(
                id=uuid4(),
                sender_type=WorkspaceMessageSenderType.HUMAN,
                sender_user_id=user_id,
                content="We locked July 15 as the launch date.",
                turn_index=8,
                is_deleted=False,
            )
        ]
    )
    collab.ws_repo.resolve_display_names = AsyncMock(return_value={user_id: "Sam"})  # type: ignore[method-assign]
    digest = await collab.catch_me_up(workspace_id=ws_id, channel_id=ch_id, user_id=user_id)
    assert digest.missed_message_count == 1
    assert "Q3 Launch Spec" in digest.summary_markdown
    assert "July 15" in digest.summary_markdown

    # 2. Pin Topic Bucket decision to Workspace Shared Memory (Zone 1)
    pin_res = await collab.pin_topic_to_workspace_memory(
        workspace_id=ws_id,
        channel_id=ch_id,
        topic_id=topic_id,
        user_id=user_id,
        payload=PinTopicToWorkspaceMemoryRequest(category="fact", is_pinned=True),
    )
    assert "Q3 Launch Spec" in pin_res.content
    assert len(added_entries) == 1

    # 3. Chat/Topic -> Doc bridge inserts Topic Bucket brief into a channel CoWorkspace doc
    fake_doc = SimpleNamespace(
        id=doc_id,
        workspace_id=ws_id,
        workspace_channel_id=ch_id,
        workspace_thread_id=None,
        owner_user_id=user_id,
        title="Launch Plan",
        doc_type=WorkspaceDocType.DOCUMENT,
        status=WorkspaceDocStatus.DRAFT,
        current_version=1,
        current_revision=SimpleNamespace(content_text="# Launch Plan"),
        created_at=now,
        updated_at=now,
    )
    collab.doc_repo.get_document_by_id = AsyncMock(return_value=fake_doc)  # type: ignore[method-assign]

    async def _create_rev(*, document, version_number, content_text, **kwargs):
        document.current_version = version_number
        return SimpleNamespace(content_text=content_text)

    collab.doc_repo.create_revision = _create_rev  # type: ignore[method-assign]
    ins_res = await collab.insert_into_channel_document(
        workspace_id=ws_id,
        channel_id=ch_id,
        document_id=doc_id,
        user_id=user_id,
        payload=InsertIntoChannelDocumentRequest(
            heading="Decisions", source_topic_id=topic_id
        ),
    )
    assert ins_res.document.current_version == 2
    assert "## Decisions" in ins_res.document.content_text
    assert "Q3 Launch Spec" in ins_res.document.content_text

    # 4. Doc -> Chat bridge opens a dedicated thread anchored to highlighted quote
    created_thread = SimpleNamespace(
        id=uuid4(),
        workspace_id=ws_id,
        channel_id=ch_id,
        parent_message_id=None,
        title="Doc discussion: Launch Plan",
        created_by_user_id=user_id,
        ai_mode=ChannelAIMode.AUTO_ASSIST,
        turn_counter=0,
        tags=[],
        solved_message_id=None,
        source_document_id=doc_id,
        source_document_quote="Launch on July 15",
        is_archived=False,
        last_message_at=None,
        created_at=now,
        updated_at=now,
    )
    collab.ws_repo.create_thread = AsyncMock(return_value=created_thread)  # type: ignore[method-assign]
    disc_res = await collab.discuss_doc_quote_in_thread(
        workspace_id=ws_id,
        channel_id=ch_id,
        document_id=doc_id,
        user_id=user_id,
        quote="Launch on July 15",
    )
    assert disc_res.thread.source_document_id == doc_id
    assert disc_res.thread.source_document_quote == "Launch on July 15"


def test_build_dm_key_is_deterministic_regardless_of_order_and_duplicates() -> None:
    u1, u2, u3 = uuid4(), uuid4(), uuid4()
    assert build_dm_key([u1, u2]) == build_dm_key([u2, u1, u1])
    assert build_dm_key([u1, u2, u3]) == build_dm_key([u3, u1, u2])
