from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from exceptions.app_exception import NotFoundException
from modules.model_memory.personal_chat.memory_control import (
    FOLDER_MEMORY_TOKEN_BUDGET,
    GLOBAL_MEMORY_TOKEN_BUDGET,
    CreateMemoryEntryRequest,
    MemoryCategory,
    MemoryControlService,
    _select_within_budget,
    build_zone1_memory_prefix,
)


def _scalar_result(*, one_or_none=None, all_items=None) -> MagicMock:
    scalars = MagicMock()
    scalars.all.return_value = list(all_items or [])
    res = MagicMock()
    res.scalar_one_or_none.return_value = one_or_none
    res.scalars.return_value = scalars
    return res


@pytest.mark.asyncio
async def test_identity_projection_strips_sensitive_pii_and_keeps_preferred_name_and_country() -> None:
    profile = SimpleNamespace(
        user_id=uuid4(),
        first_name="Maria",
        nickname="Ria",
        last_name="Santos",
        cellphone_number="+639171234567",
        street="123 Private St",
        postal_code="1000",
        country="Philippines",
    )
    db = MagicMock()
    db.execute = AsyncMock(return_value=_scalar_result(one_or_none=profile))

    svc = MemoryControlService(db=db)
    res = await svc.get_identity_context(owner_user_id=profile.user_id)
    assert res.preferred_name == "Ria"
    assert res.country == "Philippines"
    assert res.is_active is True
    dumped = res.model_dump(by_alias=True)
    assert "+639171234567" not in str(dumped)
    assert "123 Private St" not in str(dumped)


@pytest.mark.asyncio
async def test_build_zone1_memory_prefix_orders_tier1_tier2_tier3_and_respects_caps() -> None:
    uid = uuid4()
    fid = uuid4()
    now = datetime.now(timezone.utc)

    profile = SimpleNamespace(first_name="Alex", nickname=None, country="Philippines")
    global_rows = [
        SimpleNamespace(
            id=uuid4(),
            category="rule",
            content="Always report currency in PHP with two decimal places.",
            token_count=12,
            is_pinned=True,
            updated_at=now,
        ),
        SimpleNamespace(
            id=uuid4(),
            category="preference",
            content="Use concise bullet summaries.",
            token_count=6,
            is_pinned=False,
            updated_at=now,
        ),
    ]
    folder_rows = [
        SimpleNamespace(
            id=uuid4(),
            category="fact",
            content="Fiscal year runs April to March.",
            token_count=8,
            is_pinned=True,
            updated_at=now,
        )
    ]

    db = MagicMock()
    db.execute = AsyncMock(
        side_effect=[
            _scalar_result(one_or_none=profile),
            _scalar_result(all_items=global_rows),
            _scalar_result(all_items=folder_rows),
        ]
    )

    prefix = await build_zone1_memory_prefix(db, owner_user_id=uid, folder_id=fid)
    assert prefix is not None
    idx_identity = prefix.index("### User Identity")
    idx_global = prefix.index("### Standing User Preferences & Rules")
    idx_project = prefix.index("### Project Memory")
    assert idx_identity < idx_global < idx_project
    assert "Preferred name: Alex" in prefix
    assert "Always report currency in PHP" in prefix
    assert "Fiscal year runs April to March." in prefix


def test_select_within_budget_marks_overflow_entries_paused_while_keeping_pinned_active() -> None:
    rows = [
        SimpleNamespace(id=uuid4(), content="Pinned rule", token_count=300, is_pinned=True),
        SimpleNamespace(id=uuid4(), content="Active pref", token_count=120, is_pinned=False),
        SimpleNamespace(id=uuid4(), content="Overflow pref", token_count=100, is_pinned=False),
    ]
    annotated, used_total, active_tokens = _select_within_budget(
        rows, GLOBAL_MEMORY_TOKEN_BUDGET
    )
    assert used_total == 520
    assert active_tokens == 420
    assert [inc for _, inc in annotated] == [True, True, False]


@pytest.mark.asyncio
async def test_folder_memory_rejects_unowned_folder_and_lists_conversation_topics() -> None:
    db = MagicMock()
    db.execute = AsyncMock(return_value=_scalar_result(one_or_none=None))

    svc = MemoryControlService(db=db)
    with pytest.raises(NotFoundException):
        await svc.create_folder_memory(
            owner_user_id=uuid4(),
            folder_id=uuid4(),
            payload=CreateMemoryEntryRequest(
                category=MemoryCategory.FACT,
                content="Should fail for unowned folder.",
            ),
        )

    # Conversation topics visibility
    uid = uuid4()
    cid = uuid4()
    now = datetime.now(timezone.utc)
    topic_row = SimpleNamespace(
        id=uuid4(),
        title="Q4 Operating Margin",
        summary_brief="### Pinned Rules\n- Turn #2: Use PHP.",
        turn_count=4,
        uncompacted_token_est=320,
        last_turn_index=6,
        is_active=True,
        is_current_focus=True,
        last_touched_at=now,
    )
    db.execute = AsyncMock(
        side_effect=[
            _scalar_result(one_or_none=cid),
            _scalar_result(all_items=[topic_row]),
        ]
    )
    topics_res = await svc.list_conversation_topics(
        owner_user_id=uid,
        conversation_id=cid,
    )
    assert len(topics_res.topics) == 1
    assert topics_res.topics[0].title == "Q4 Operating Margin"
    assert topics_res.topics[0].has_summary_brief is True
    assert FOLDER_MEMORY_TOKEN_BUDGET == 600
