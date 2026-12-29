from uuid import UUID

from fastapi import APIRouter, Depends, Query, status
from loguru import logger

from dependencies.current_user import require_user_profile_and_get_id
from dependencies.rate_limit import rate_limit_by_user
from modules.personal_chat.chat.model import ConversationStatus
from modules.personal_chat.chat.schema import (
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationMessageOutlineResponse,
    ConversationMessagesResponse,
    CreateConversationRequest,
    DeleteResourceResponse,
    ForkConversationRequest,
    ForkConversationResponse,
    PinDocumentRequest,
    PinnedDocumentListResponse,
    PinnedDocumentResponse,
    SwitchBranchRequest,
    SwitchBranchResponse,
    UpdateConversationRequest,
)
from modules.personal_chat.chat.service import ChatService

router = APIRouter(
    prefix="/api/private/chat/conversations",
    tags=["Personal Chat: Conversations, Branching & Pinned Documents"],
)


# =====================================================================
# Conversation CRUD
# =====================================================================


@router.post(
    "",
    summary="Create a new personal chat conversation",
    status_code=status.HTTP_201_CREATED,
    response_model=ConversationDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def create_conversation(
    payload: CreateConversationRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: ChatService = Depends(),
) -> ConversationDetailResponse:
    logger.info("User {} creating personal chat conversation.", user_id)
    return await service.create_conversation(owner_user_id=user_id, payload=payload)


@router.get(
    "",
    summary="List personal chat conversations using keyset cursor pagination",
    status_code=status.HTTP_200_OK,
    response_model=ConversationListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_conversations(
    folder_id: UUID | None = Query(default=None),
    conv_status: ConversationStatus | None = Query(default=None, alias="status"),
    include_empty: bool = Query(
        default=False,
        description="Include conversations with zero messages (excluded by default so empty chats do not clutter history).",
    ),
    limit: int = Query(default=20, ge=1, le=100),
    cursor: str | None = Query(default=None),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: ChatService = Depends(),
) -> ConversationListResponse:
    return await service.list_conversations(
        owner_user_id=user_id,
        folder_id=folder_id,
        status=conv_status,
        include_empty=include_empty,
        limit=limit,
        cursor=cursor,
    )


@router.get(
    "/{conversation_id}",
    summary="Get a personal chat conversation by ID",
    status_code=status.HTTP_200_OK,
    response_model=ConversationDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def get_conversation(
    conversation_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: ChatService = Depends(),
) -> ConversationDetailResponse:
    return await service.get_conversation(
        owner_user_id=user_id,
        conversation_id=conversation_id,
    )


@router.patch(
    "/{conversation_id}",
    summary="Update conversation metadata, folder, instructions, or status",
    status_code=status.HTTP_200_OK,
    response_model=ConversationDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def update_conversation(
    conversation_id: UUID,
    payload: UpdateConversationRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: ChatService = Depends(),
) -> ConversationDetailResponse:
    return await service.update_conversation(
        owner_user_id=user_id,
        conversation_id=conversation_id,
        payload=payload,
    )


@router.delete(
    "/{conversation_id}",
    summary="Delete a personal chat conversation",
    status_code=status.HTTP_200_OK,
    response_model=DeleteResourceResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def delete_conversation(
    conversation_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: ChatService = Depends(),
) -> DeleteResourceResponse:
    logger.info("User {} deleting conversation {}.", user_id, conversation_id)
    return await service.delete_conversation(
        owner_user_id=user_id,
        conversation_id=conversation_id,
    )


# =====================================================================
# Active Branch Transcript, Branch Switching & Copy-on-Fork
# =====================================================================


@router.get(
    "/{conversation_id}/messages",
    summary="Get keyset-paginated active-branch messages with sibling branch info and citations",
    status_code=status.HTTP_200_OK,
    response_model=ConversationMessagesResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_conversation_messages(
    conversation_id: UUID,
    limit: int = Query(default=30, ge=1, le=100),
    before_cursor: str | None = Query(default=None),
    around_message_id: UUID | None = Query(
        default=None,
        description="Optional target message UUID to center the returned transcript window around (for jumping to older turns).",
    ),
    hydrate_images: bool = Query(default=True),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: ChatService = Depends(),
) -> ConversationMessagesResponse:
    return await service.list_messages(
        owner_user_id=user_id,
        conversation_id=conversation_id,
        limit=limit,
        before_cursor=before_cursor,
        around_message_id=around_message_id,
        hydrate_images=hydrate_images,
    )


@router.get(
    "/{conversation_id}/messages/outline",
    summary="Get lightweight active-branch user message outline for jump-to-turn navigation",
    status_code=status.HTTP_200_OK,
    response_model=ConversationMessageOutlineResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_conversation_message_outline(
    conversation_id: UUID,
    limit: int = Query(default=100, ge=1, le=500),
    preview_chars: int = Query(default=120, ge=20, le=300),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: ChatService = Depends(),
) -> ConversationMessageOutlineResponse:
    return await service.get_message_outline(
        owner_user_id=user_id,
        conversation_id=conversation_id,
        limit=limit,
        preview_chars=preview_chars,
    )


@router.post(
    "/{conversation_id}/branches/switch",
    summary="Switch the active message branch to a selected sibling/target message",
    status_code=status.HTTP_200_OK,
    response_model=SwitchBranchResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def switch_conversation_branch(
    conversation_id: UUID,
    payload: SwitchBranchRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: ChatService = Depends(),
) -> SwitchBranchResponse:
    return await service.switch_branch(
        owner_user_id=user_id,
        conversation_id=conversation_id,
        payload=payload,
    )


@router.post(
    "/{conversation_id}/fork",
    summary="Copy-on-Fork a conversation up to a source message into a new independent chat",
    status_code=status.HTTP_201_CREATED,
    response_model=ForkConversationResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=20, window_sec=60))],
)
async def fork_conversation(
    conversation_id: UUID,
    payload: ForkConversationRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: ChatService = Depends(),
) -> ForkConversationResponse:
    logger.info(
        "User {} forking conversation {} at message {}.",
        user_id,
        conversation_id,
        payload.source_message_id,
    )
    return await service.fork_conversation(
        owner_user_id=user_id,
        conversation_id=conversation_id,
        payload=payload,
    )


# =====================================================================
# Conversation Pinned RAG Documents
# =====================================================================


@router.post(
    "/{conversation_id}/documents",
    summary="Pin an owned RAG document to a conversation",
    status_code=status.HTTP_201_CREATED,
    response_model=PinnedDocumentResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def pin_conversation_document(
    conversation_id: UUID,
    payload: PinDocumentRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: ChatService = Depends(),
) -> PinnedDocumentResponse:
    return await service.pin_document(
        owner_user_id=user_id,
        conversation_id=conversation_id,
        payload=payload,
    )


@router.get(
    "/{conversation_id}/documents",
    summary="List RAG documents pinned to a conversation",
    status_code=status.HTTP_200_OK,
    response_model=PinnedDocumentListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_conversation_documents(
    conversation_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: ChatService = Depends(),
) -> PinnedDocumentListResponse:
    return await service.list_pinned_documents(
        owner_user_id=user_id,
        conversation_id=conversation_id,
    )


@router.delete(
    "/{conversation_id}/documents/{document_id}",
    summary="Unpin a RAG document from a conversation",
    status_code=status.HTTP_200_OK,
    response_model=DeleteResourceResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def unpin_conversation_document(
    conversation_id: UUID,
    document_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    service: ChatService = Depends(),
) -> DeleteResourceResponse:
    return await service.unpin_document(
        owner_user_id=user_id,
        conversation_id=conversation_id,
        document_id=document_id,
    )
