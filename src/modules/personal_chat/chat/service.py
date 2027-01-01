import asyncio
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

from fastapi import Depends
from loguru import logger
from sqlalchemy.exc import IntegrityError

from core.runtime_config import get_runtime_config
from core.settings import settings
from database.s3_service import S3StorageService
from exceptions.app_exception import ConflictException, NotFoundException
from modules.model_memory.personal_chat.service import PersonalMemoryService
from modules.personal_chat.chat.model import (
    CitationType,
    Conversation,
    ConversationDocument,
    ConversationStatus,
    Message,
    MessageCitation,
    MessageRole,
)
from modules.personal_chat.chat.repository import ChatRepository
from modules.personal_chat.chat.schema import (
    BranchMessageItem,
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationMessageOutlineResponse,
    ConversationMessagesResponse,
    ConversationResponse,
    CreateConversationRequest,
    DeleteResourceResponse,
    EffectiveChatContext,
    ForkConversationRequest,
    ForkConversationResponse,
    MessageAttachmentItem,
    MessageCitationItem,
    MessageOutlineItem,
    PinDocumentRequest,
    PinnedDocumentItem,
    PinnedDocumentListResponse,
    PinnedDocumentResponse,
    SwitchBranchRequest,
    SwitchBranchResponse,
    UpdateConversationRequest,
)
from modules.rag.ingestion_pipeline.model import Document, IngestionStatus
from modules.rag.ingestion_pipeline.schema import is_image_mime_type
from utils.maintain_cache_key import MaintainCacheKeyUtils
from utils.pagination import decode_keyset_cursor, encode_keyset_cursor
from utils.schema_response import SchemaResponseDetails


def get_personal_memory_service() -> PersonalMemoryService:
    """FastAPI DI provider for PersonalMemoryService lifecycle hooks."""
    return PersonalMemoryService()


def get_optional_s3_service() -> S3StorageService | None:
    """FastAPI DI provider returning S3StorageService when S3 is enabled."""
    if not settings.ENABLE_S3:
        return None
    return S3StorageService()


def _conversation_to_response(conv: Conversation) -> ConversationResponse:
    return ConversationResponse(
        id=conv.id,
        owner_user_id=conv.owner_user_id,
        folder_id=conv.folder_id,
        title=conv.title,
        custom_instructions=conv.custom_instructions,
        model_override=conv.model_override,
        visibility=conv.visibility,
        status=conv.status,
        active_leaf_message_id=conv.active_leaf_message_id,
        forked_from_conversation_id=conv.forked_from_conversation_id,
        forked_from_message_id=conv.forked_from_message_id,
        turn_count=conv.turn_count,
        last_message_at=conv.last_message_at,
        created_at=conv.created_at,
        updated_at=conv.updated_at,
    )


def _conv_pin_to_item(
    pin: ConversationDocument,
    doc: Document,
) -> PinnedDocumentItem:
    return PinnedDocumentItem(
        document_id=doc.id,
        filename=doc.filename,
        file_type=doc.file_type,
        mime_type=doc.mime_type,
        file_size_bytes=doc.file_size_bytes,
        status=doc.status,
        pinned_at=pin.created_at or datetime.now(timezone.utc),
    )


def _resolve_active_path(
    all_messages: list[Message],
    active_leaf_id: UUID | None,
) -> list[Message]:
    """Walk parent pointers from `active_leaf_id` to root (chronological root -> leaf)."""
    if not all_messages:
        return []
    by_id = {m.id: m for m in all_messages}
    start_msg = by_id.get(active_leaf_id) if active_leaf_id else all_messages[-1]
    if start_msg is None:
        start_msg = all_messages[-1]

    path: list[Message] = []
    visited: set[UUID] = set()
    curr: Message | None = start_msg
    while curr is not None and curr.id not in visited:
        visited.add(curr.id)
        path.append(curr)
        curr = by_id.get(curr.parent_message_id) if curr.parent_message_id else None
    path.reverse()
    return path


def _resolve_downward_leaf(
    all_messages: list[Message],
    target_message_id: UUID,
) -> UUID:
    """Walk downward along latest children from `target_message_id` to resolve the branch leaf."""
    children_by_parent: dict[UUID | None, list[Message]] = {}
    for msg in all_messages:
        children_by_parent.setdefault(msg.parent_message_id, []).append(msg)

    curr = target_message_id
    visited: set[UUID] = {curr}
    while True:
        children = children_by_parent.get(curr) or []
        if not children:
            return curr
        next_child = children[-1].id
        if next_child in visited:
            return curr
        visited.add(next_child)
        curr = next_child


def _build_sibling_map(all_messages: list[Message]) -> dict[UUID | None, list[UUID]]:
    siblings: dict[UUID | None, list[UUID]] = {}
    for msg in all_messages:
        siblings.setdefault(msg.parent_message_id, []).append(msg.id)
    return siblings


class ChatService:
    """Business logic for personal conversations, message/thread branching, pins & context."""

    def __init__(
        self,
        repo: ChatRepository = Depends(),
        memory_service: PersonalMemoryService = Depends(get_personal_memory_service),
        s3_service: S3StorageService | None = Depends(get_optional_s3_service),
    ) -> None:
        self.repo = repo
        self.memory_service = memory_service
        self.s3_service = s3_service

    # ------------------------------------------------------------------
    # Conversation CRUD
    # ------------------------------------------------------------------

    async def create_conversation(
        self,
        *,
        owner_user_id: UUID,
        payload: CreateConversationRequest,
    ) -> ConversationDetailResponse:
        if payload.folder_id is not None:
            folder = await self.repo.get_owned_folder(
                owner_user_id=owner_user_id,
                folder_id=payload.folder_id,
            )
            if folder is None:
                raise NotFoundException(
                    message="Folder not found.",
                    error_code="FOLDER_NOT_FOUND",
                )

        try:
            conv = await self.repo.create_conversation(
                owner_user_id=owner_user_id,
                title=payload.title,
                folder_id=payload.folder_id,
                custom_instructions=payload.custom_instructions,
                model_override=payload.model_override,
            )
            await self.repo.db.commit()
            await self.repo.db.refresh(conv)
        except Exception:
            await self.repo.db.rollback()
            raise

        return ConversationDetailResponse(
            conversation=_conversation_to_response(conv),
            response_details=SchemaResponseDetails(
                status=True,
                description="Conversation created successfully.",
                count=1,
            ),
        )

    async def list_conversations(
        self,
        *,
        owner_user_id: UUID,
        folder_id: UUID | None = None,
        status: ConversationStatus | None = None,
        include_empty: bool = False,
        limit: int = 20,
        cursor: str | None = None,
    ) -> ConversationListResponse:
        cursor_ts, cursor_id = (
            decode_keyset_cursor(cursor) if cursor else (None, None)
        )
        rows, has_more = await self.repo.list_conversations(
            owner_user_id=owner_user_id,
            folder_id=folder_id,
            status=status,
            include_empty=include_empty,
            limit=limit,
            cursor_ts=cursor_ts,
            cursor_id=cursor_id,
        )
        items = [_conversation_to_response(row) for row in rows]
        next_cursor: str | None = None
        if has_more and rows:
            last = rows[-1]
            anchor_ts = last.last_message_at or last.created_at
            next_cursor = encode_keyset_cursor(anchor_ts, last.id)

        return ConversationListResponse(
            conversations=items,
            next_cursor=next_cursor,
            has_more=has_more,
            response_details=SchemaResponseDetails(
                status=True,
                description="Conversations retrieved successfully.",
                count=len(items),
            ),
        )

    async def get_conversation(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> ConversationDetailResponse:
        conv = await self.repo.get_conversation_by_id(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        if conv is None:
            raise NotFoundException(
                message="Conversation not found.",
                error_code="CONVERSATION_NOT_FOUND",
            )
        return ConversationDetailResponse(
            conversation=_conversation_to_response(conv),
            response_details=SchemaResponseDetails(
                status=True,
                description="Conversation retrieved successfully.",
                count=1,
            ),
        )

    async def update_conversation(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        payload: UpdateConversationRequest,
    ) -> ConversationDetailResponse:
        conv = await self.repo.get_conversation_by_id(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        if conv is None:
            raise NotFoundException(
                message="Conversation not found.",
                error_code="CONVERSATION_NOT_FOUND",
            )

        updates = payload.model_dump(exclude_unset=True)
        if "title" in updates and updates["title"] is None:
            updates.pop("title")
        if "status" in updates and updates["status"] is None:
            updates.pop("status")

        if "folder_id" in updates and updates["folder_id"] is not None:
            folder = await self.repo.get_owned_folder(
                owner_user_id=owner_user_id,
                folder_id=updates["folder_id"],
            )
            if folder is None:
                raise NotFoundException(
                    message="Folder not found.",
                    error_code="FOLDER_NOT_FOUND",
                )

        if updates:
            try:
                conv = await self.repo.update_conversation(conv, updates)
                await self.repo.db.commit()
                await self.repo.db.refresh(conv)
            except Exception:
                await self.repo.db.rollback()
                raise

        return ConversationDetailResponse(
            conversation=_conversation_to_response(conv),
            response_details=SchemaResponseDetails(
                status=True,
                description="Conversation updated successfully.",
                count=1,
            ),
        )

    async def delete_conversation(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> DeleteResourceResponse:
        conv = await self.repo.get_conversation_by_id(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        if conv is None:
            raise NotFoundException(
                message="Conversation not found.",
                error_code="CONVERSATION_NOT_FOUND",
            )

        try:
            await self.repo.delete_conversation(conv)
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise

        # Clean up Qdrant topic vectors + Redis cache for deleted conversation (fixes BUG-03)
        try:
            if self.memory_service is not None:
                await self.memory_service.on_conversation_delete(
                    user_id=owner_user_id,
                    conversation_id=conversation_id,
                )
            elif settings.ENABLE_REDIS:
                await MaintainCacheKeyUtils().invalidate_conversation_memory_cache(
                    conversation_id=conversation_id,
                    include_turns=True,
                )
        except Exception as exc:
            logger.warning(
                "Post-delete memory cleanup skipped for conversation={} ({}: {}).",
                conversation_id,
                type(exc).__name__,
                exc,
            )

        return DeleteResourceResponse(
            deleted=True,
            resource_id=conversation_id,
            response_details=SchemaResponseDetails(
                status=True,
                description="Conversation deleted successfully.",
                count=1,
            ),
        )

    # ------------------------------------------------------------------
    # Active Branch Transcript, Message Branching & Copy-on-Fork
    # ------------------------------------------------------------------

    async def _hydrate_citations(
        self,
        citations: list[MessageCitation],
        *,
        hydrate_images: bool = True,
        citation_meta: dict[str, Any] | None = None,
    ) -> list[MessageCitationItem]:
        if not citations:
            return []

        ordered = sorted(citations, key=lambda c: c.citation_index)
        signed_urls: dict[UUID, str] = {}

        if hydrate_images and self.s3_service is not None:
            image_targets = [
                (cit.id, cit.chunk_asset.storage_key)
                for cit in ordered
                if cit.citation_type == CitationType.IMAGE_ASSET
                and cit.chunk_asset is not None
                and cit.chunk_asset.storage_key
            ]
            if image_targets:
                async def _sign_one(cit_id: UUID, key: str) -> tuple[UUID, str | None]:
                    try:
                        url = await self.s3_service.generate_download_url(
                            object_key=key,
                            expires_in=settings.EXPIRES_IN,
                        )
                        return cit_id, url
                    except Exception as exc:
                        logger.warning(
                            "Citation image signing failed for key='{}' ({}: {}).",
                            key,
                            type(exc).__name__,
                            exc,
                        )
                        return cit_id, None

                results = await asyncio.gather(
                    *(_sign_one(cid, key) for cid, key in image_targets)
                )
                signed_urls = {cid: url for cid, url in results if url is not None}

        meta_map = citation_meta if isinstance(citation_meta, dict) else {}
        items: list[MessageCitationItem] = []
        for cit in ordered:
            per_cit = meta_map.get(str(cit.citation_index))
            per_cit_dict = per_cit if isinstance(per_cit, dict) else {}
            bbox_val = per_cit_dict.get("bbox")
            if bbox_val is None and cit.chunk_asset is not None:
                raw_bbox = getattr(cit.chunk_asset, "bbox", None)
                if raw_bbox:
                    bbox_val = list(raw_bbox)
            cited_flag = per_cit_dict.get("cited_in_answer")
            items.append(
                MessageCitationItem(
                    id=cit.id,
                    citation_index=cit.citation_index,
                    citation_type=cit.citation_type,
                    document_id=cit.document_id,
                    document_filename=(
                        getattr(cit.document, "filename", None)
                        if cit.document is not None
                        else None
                    ),
                    file_type=(
                        getattr(cit.document, "file_type", None)
                        if cit.document is not None
                        else None
                    ),
                    mime_type=(
                        getattr(cit.document, "mime_type", None)
                        if cit.document is not None
                        else None
                    ),
                    chunk_asset_id=cit.chunk_asset_id,
                    tabular_table_id=cit.tabular_table_id,
                    duckdb_table_name=(
                        cit.tabular_table.duckdb_table_name
                        if cit.tabular_table is not None
                        else None
                    ),
                    qdrant_chunk_id=cit.qdrant_chunk_id,
                    page_number=cit.page_number,
                    section_path=per_cit_dict.get("section_path"),
                    relevance_score=cit.relevance_score,
                    excerpt=cit.excerpt,
                    bbox=bbox_val if isinstance(bbox_val, list) else None,
                    cited_in_answer=True if cited_flag is None else bool(cited_flag),
                    image_url=signed_urls.get(cit.id),
                    external_url=per_cit_dict.get("external_url"),
                    source_title=per_cit_dict.get("source_title"),
                )
            )
        return items

    async def _hydrate_attachments_batch(
        self,
        *,
        owner_user_id: UUID | None,
        messages: list[Message],
        hydrate_images: bool = True,
    ) -> list[list[MessageAttachmentItem]]:
        """Parse persisted `metadata_json['attachments']`, refresh live status, and sign image previews."""
        raw_per_msg: list[list[dict]] = []
        all_doc_ids: list[UUID] = []

        for msg in messages:
            meta = msg.metadata_json if isinstance(msg.metadata_json, dict) else {}
            raw_list = meta.get("attachments")
            entries = [e for e in raw_list if isinstance(e, dict)] if isinstance(raw_list, list) else []
            raw_per_msg.append(entries)
            for entry in entries:
                raw_id = entry.get("document_id") or entry.get("documentId")
                if raw_id:
                    try:
                        all_doc_ids.append(UUID(str(raw_id)))
                    except (ValueError, TypeError):
                        pass

        if not all_doc_ids:
            return [[] for _ in messages]

        docs_by_id: dict[UUID, Document] = {}
        if owner_user_id is not None and hasattr(self.repo, "get_owned_documents_by_ids"):
            try:
                docs = await self.repo.get_owned_documents_by_ids(
                    owner_user_id=owner_user_id,
                    document_ids=all_doc_ids,
                )
                docs_by_id = {d.id: d for d in docs}
            except Exception as exc:
                logger.warning(
                    "Attachment metadata lookup failed for user={} ({}: {}).",
                    owner_user_id,
                    type(exc).__name__,
                    exc,
                )

        signed_urls: dict[UUID, str] = {}
        if hydrate_images and self.s3_service is not None and docs_by_id:
            image_targets = [
                (doc.id, doc.storage_key)
                for doc in docs_by_id.values()
                if doc.storage_key and is_image_mime_type(doc.mime_type)
            ]
            if image_targets:
                async def _sign_one(doc_id: UUID, key: str) -> tuple[UUID, str | None]:
                    try:
                        url = await self.s3_service.generate_download_url(
                            object_key=key,
                            expires_in=settings.EXPIRES_IN,
                        )
                        return doc_id, url
                    except Exception as exc:
                        logger.warning(
                            "Attachment image preview signing failed for key='{}' ({}: {}).",
                            key,
                            type(exc).__name__,
                            exc,
                        )
                        return doc_id, None

                results = await asyncio.gather(
                    *(_sign_one(did, key) for did, key in image_targets)
                )
                signed_urls = {did: url for did, url in results if url is not None}

        hydrated_per_msg: list[list[MessageAttachmentItem]] = []
        for entries in raw_per_msg:
            items: list[MessageAttachmentItem] = []
            for entry in entries:
                raw_id = entry.get("document_id") or entry.get("documentId")
                if not raw_id:
                    continue
                try:
                    doc_id = UUID(str(raw_id))
                except (ValueError, TypeError):
                    continue
                doc = docs_by_id.get(doc_id)
                mime_type = (
                    doc.mime_type
                    if doc is not None
                    else (entry.get("mime_type") or entry.get("mimeType"))
                )
                kind = (
                    "image"
                    if (entry.get("kind") == "image" or is_image_mime_type(mime_type))
                    else "document"
                )
                raw_status = (
                    doc.status
                    if doc is not None
                    else entry.get("status", IngestionStatus.PENDING)
                )
                try:
                    status_val = (
                        raw_status
                        if isinstance(raw_status, IngestionStatus)
                        else IngestionStatus(str(raw_status))
                    )
                except ValueError:
                    status_val = IngestionStatus.PENDING

                items.append(
                    MessageAttachmentItem(
                        document_id=doc_id,
                        filename=str(
                            doc.filename
                            if doc is not None
                            else (entry.get("filename") or "attachment")
                        ),
                        file_type=str(
                            doc.file_type
                            if doc is not None
                            else (entry.get("file_type") or entry.get("fileType") or "unknown")
                        ),
                        mime_type=mime_type,
                        file_size_bytes=(
                            doc.file_size_bytes
                            if doc is not None
                            else (entry.get("file_size_bytes") or entry.get("fileSizeBytes"))
                        ),
                        kind=kind,
                        status=status_val,
                        preview_url=signed_urls.get(doc_id) if kind == "image" else None,
                    )
                )
            hydrated_per_msg.append(items)

        return hydrated_per_msg

    async def _build_branch_message_items(
        self,
        all_messages: list[Message],
        active_leaf_id: UUID | None,
        *,
        hydrate_images: bool = True,
    ) -> list[BranchMessageItem]:
        active_path = _resolve_active_path(all_messages, active_leaf_id)
        sibling_map = _build_sibling_map(all_messages)
        owner_uid = active_path[0].owner_user_id if active_path else None

        hydrated_citations_per_msg, hydrated_attachments_per_msg = await asyncio.gather(
            asyncio.gather(
                *(
                    self._hydrate_citations(
                        list(msg.citations or []),
                        hydrate_images=hydrate_images,
                        citation_meta=(
                            msg.metadata_json.get("citation_meta")
                            if isinstance(msg.metadata_json, dict)
                            else None
                        ),
                    )
                    for msg in active_path
                )
            ),
            self._hydrate_attachments_batch(
                owner_user_id=owner_uid,
                messages=active_path,
                hydrate_images=hydrate_images,
            ),
        )

        items: list[BranchMessageItem] = []
        for msg, cits, atts in zip(
            active_path, hydrated_citations_per_msg, hydrated_attachments_per_msg
        ):
            siblings = sibling_map.get(msg.parent_message_id, [msg.id])
            try:
                branch_index = siblings.index(msg.id) + 1
            except ValueError:
                branch_index = 1
            items.append(
                BranchMessageItem(
                    id=msg.id,
                    conversation_id=msg.conversation_id,
                    parent_message_id=msg.parent_message_id,
                    turn_index=msg.turn_index,
                    role=msg.role,
                    content=msg.content,
                    status=msg.status,
                    model_name=msg.model_name,
                    token_count=msg.token_count,
                    metadata_json=dict(msg.metadata_json or {}),
                    attachments=atts,
                    citations=cits,
                    branch_index=branch_index,
                    branch_count=max(1, len(siblings)),
                    sibling_ids=siblings,
                    created_at=msg.created_at,
                )
            )
        return items

    async def list_messages(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        limit: int = 30,
        before_cursor: str | None = None,
        around_message_id: UUID | None = None,
        hydrate_images: bool = True,
    ) -> ConversationMessagesResponse:
        conv = await self.repo.get_conversation_by_id(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        if conv is None:
            raise NotFoundException(
                message="Conversation not found.",
                error_code="CONVERSATION_NOT_FOUND",
            )

        cursor_ts, cursor_id = (
            decode_keyset_cursor(before_cursor)
            if (before_cursor and around_message_id is None)
            else (None, None)
        )
        page_msgs, sibling_map, has_more = (
            await self.repo.list_active_branch_messages_page(
                owner_user_id=owner_user_id,
                conversation_id=conversation_id,
                active_leaf_message_id=conv.active_leaf_message_id,
                limit=limit,
                before_cursor_ts=cursor_ts,
                before_cursor_id=cursor_id,
                around_message_id=around_message_id,
            )
        )
        if around_message_id is not None and not page_msgs:
            raise NotFoundException(
                message="Target message not found on the active conversation branch.",
                error_code="MESSAGE_NOT_FOUND",
            )

        hydrated_citations_per_msg, hydrated_attachments_per_msg = await asyncio.gather(
            asyncio.gather(
                *(
                    self._hydrate_citations(
                        list(msg.citations or []),
                        hydrate_images=hydrate_images,
                        citation_meta=(
                            msg.metadata_json.get("citation_meta")
                            if isinstance(msg.metadata_json, dict)
                            else None
                        ),
                    )
                    for msg in page_msgs
                )
            ),
            self._hydrate_attachments_batch(
                owner_user_id=owner_user_id,
                messages=page_msgs,
                hydrate_images=hydrate_images,
            ),
        )

        branch_items: list[BranchMessageItem] = []
        for msg, cits, atts in zip(
            page_msgs, hydrated_citations_per_msg, hydrated_attachments_per_msg
        ):
            siblings = sibling_map.get(msg.parent_message_id, [msg.id])
            try:
                branch_index = siblings.index(msg.id) + 1
            except ValueError:
                branch_index = 1
            branch_items.append(
                BranchMessageItem(
                    id=msg.id,
                    conversation_id=msg.conversation_id,
                    parent_message_id=msg.parent_message_id,
                    turn_index=msg.turn_index,
                    role=msg.role,
                    content=msg.content,
                    status=msg.status,
                    model_name=msg.model_name,
                    token_count=msg.token_count,
                    metadata_json=dict(msg.metadata_json or {}),
                    attachments=atts,
                    citations=cits,
                    branch_index=branch_index,
                    branch_count=max(1, len(siblings)),
                    sibling_ids=siblings,
                    created_at=msg.created_at,
                )
            )

        resolved_leaf = (
            conv.active_leaf_message_id
            if conv.active_leaf_message_id is not None
            else (branch_items[-1].id if branch_items else None)
        )
        next_cursor: str | None = None
        if has_more and page_msgs:
            oldest = page_msgs[0]
            next_cursor = encode_keyset_cursor(oldest.created_at, oldest.id)

        return ConversationMessagesResponse(
            conversation_id=conv.id,
            active_leaf_message_id=resolved_leaf,
            messages=branch_items,
            next_cursor=next_cursor,
            has_more=has_more,
            response_details=SchemaResponseDetails(
                status=True,
                description="Active branch messages retrieved successfully.",
                count=len(branch_items),
            ),
        )

    async def get_message_outline(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        limit: int = 100,
        preview_chars: int = 120,
    ) -> ConversationMessageOutlineResponse:
        """Return a lightweight list of active-branch user prompts for turn-jump navigation."""
        conv = await self.repo.get_conversation_by_id(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        if conv is None:
            raise NotFoundException(
                message="Conversation not found.",
                error_code="CONVERSATION_NOT_FOUND",
            )

        raw_rows = await self.repo.list_active_branch_user_outline(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
            active_leaf_message_id=conv.active_leaf_message_id,
            limit=limit,
        )
        items: list[MessageOutlineItem] = []
        for msg_id, turn_idx, content, created_at in raw_rows:
            compact = " ".join(content.split())
            preview = (
                compact[: preview_chars - 1].rstrip() + "…"
                if len(compact) > preview_chars
                else compact
            )
            items.append(
                MessageOutlineItem(
                    id=msg_id,
                    turn_index=turn_idx,
                    preview=preview,
                    created_at=created_at,
                )
            )

        return ConversationMessageOutlineResponse(
            conversation_id=conv.id,
            active_leaf_message_id=conv.active_leaf_message_id,
            items=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Conversation user message outline retrieved successfully.",
                count=len(items),
            ),
        )

    async def switch_branch(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        payload: SwitchBranchRequest,
    ) -> SwitchBranchResponse:
        conv = await self.repo.get_conversation_by_id(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        if conv is None:
            raise NotFoundException(
                message="Conversation not found.",
                error_code="CONVERSATION_NOT_FOUND",
            )

        all_messages = await self.repo.list_conversation_messages_with_citations(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        msg_ids = {m.id for m in all_messages}
        if payload.target_message_id not in msg_ids:
            raise NotFoundException(
                message="Target message not found in this conversation.",
                error_code="MESSAGE_NOT_FOUND",
            )

        previous_leaf = conv.active_leaf_message_id
        resolved_leaf = _resolve_downward_leaf(all_messages, payload.target_message_id)
        active_path = _resolve_active_path(all_messages, resolved_leaf)
        active_asst_ids = [
            m.id for m in active_path if m.role == MessageRole.ASSISTANT
        ]

        try:
            await self.repo.update_conversation(
                conv,
                {
                    "active_leaf_message_id": resolved_leaf,
                    "turn_count": len(active_asst_ids),
                },
            )
            await self.repo.db.commit()
        except Exception:
            await self.repo.db.rollback()
            raise

        # Sync Personal Memory active-branch flags across Postgres, Qdrant, and Redis
        if self.memory_service is not None:
            try:
                await self.memory_service.on_branch_switch(
                    user_id=owner_user_id,
                    conversation_id=conversation_id,
                    active_assistant_message_ids=active_asst_ids,
                )
            except Exception as exc:
                logger.warning(
                    "Memory branch switch sync failed for conversation={} ({}: {}).",
                    conversation_id,
                    type(exc).__name__,
                    exc,
                )

        branch_items = await self._build_branch_message_items(
            all_messages,
            resolved_leaf,
            hydrate_images=True,
        )
        return SwitchBranchResponse(
            conversation_id=conv.id,
            previous_leaf_message_id=previous_leaf,
            active_leaf_message_id=resolved_leaf,
            messages=branch_items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Conversation branch switched successfully.",
                count=len(branch_items),
            ),
        )

    async def fork_conversation(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        payload: ForkConversationRequest,
    ) -> ForkConversationResponse:
        source_conv = await self.repo.get_conversation_by_id(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        if source_conv is None:
            raise NotFoundException(
                message="Conversation not found.",
                error_code="CONVERSATION_NOT_FOUND",
            )

        dest_folder_id = (
            payload.folder_id
            if payload.folder_id is not None
            else source_conv.folder_id
        )
        if payload.folder_id is not None:
            folder = await self.repo.get_owned_folder(
                owner_user_id=owner_user_id,
                folder_id=payload.folder_id,
            )
            if folder is None:
                raise NotFoundException(
                    message="Destination folder not found.",
                    error_code="FOLDER_NOT_FOUND",
                )

        all_messages = await self.repo.list_conversation_messages_with_citations(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        if payload.source_message_id not in {m.id for m in all_messages}:
            raise NotFoundException(
                message="Source message not found in this conversation.",
                error_code="MESSAGE_NOT_FOUND",
            )

        linear_path = _resolve_active_path(all_messages, payload.source_message_id)
        fork_title = payload.title or f"Fork of {source_conv.title}"

        try:
            forked_conv, copied_msg_id_map = await self.repo.copy_on_fork(
                owner_user_id=owner_user_id,
                source_conversation=source_conv,
                source_message_id=payload.source_message_id,
                linear_messages=linear_path,
                title=fork_title,
                folder_id=dest_folder_id,
                copy_pinned_documents=payload.copy_pinned_documents,
            )
            await self.repo.db.commit()
            await self.repo.db.refresh(forked_conv)
        except Exception:
            await self.repo.db.rollback()
            raise

        # Sync Personal Memory Copy-on-Fork into target conversation (PG + Qdrant + Redis)
        if self.memory_service is not None and copied_msg_id_map:
            try:
                await self.memory_service.on_conversation_fork(
                    user_id=owner_user_id,
                    source_conversation_id=source_conv.id,
                    target_conversation_id=forked_conv.id,
                    copied_message_id_map=copied_msg_id_map,
                )
            except Exception as exc:
                logger.warning(
                    "Memory fork sync failed for source={} target={} ({}: {}).",
                    source_conv.id,
                    forked_conv.id,
                    type(exc).__name__,
                    exc,
                )

        return ForkConversationResponse(
            conversation=_conversation_to_response(forked_conv),
            copied_message_count=len(copied_msg_id_map),
            response_details=SchemaResponseDetails(
                status=True,
                description="Conversation forked successfully.",
                count=len(copied_msg_id_map),
            ),
        )

    # ------------------------------------------------------------------
    # Conversation Pinned RAG Documents & Effective Context Resolver
    # ------------------------------------------------------------------

    async def pin_document(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        payload: PinDocumentRequest,
    ) -> PinnedDocumentResponse:
        conversation = await self.repo.get_conversation_by_id(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        if conversation is None:
            raise NotFoundException(
                message="Conversation not found.",
                error_code="CONVERSATION_NOT_FOUND",
            )

        doc = await self.repo.get_owned_document(
            owner_user_id=owner_user_id,
            document_id=payload.document_id,
        )
        if doc is None:
            raise NotFoundException(
                message="Document not found.",
                error_code="DOCUMENT_NOT_FOUND",
            )

        existing = await self.repo.get_conversation_pin(
            conversation_id=conversation_id,
            document_id=payload.document_id,
        )
        if existing is not None:
            raise ConflictException(
                message="Document is already pinned to this conversation.",
                error_code="DOCUMENT_ALREADY_PINNED",
            )

        try:
            pin = await self.repo.pin_document_to_conversation(
                conversation_id=conversation_id,
                document_id=payload.document_id,
                pinned_by_user_id=owner_user_id,
            )
            await self.repo.db.commit()
        except IntegrityError as exc:
            await self.repo.db.rollback()
            raise ConflictException(
                message="Document is already pinned to this conversation.",
                error_code="DOCUMENT_ALREADY_PINNED",
            ) from exc
        except Exception:
            await self.repo.db.rollback()
            raise

        return PinnedDocumentResponse(
            pinned_document=_conv_pin_to_item(pin, doc),
            response_details=SchemaResponseDetails(
                status=True,
                description="Document pinned to conversation successfully.",
                count=1,
            ),
        )

    async def list_pinned_documents(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> PinnedDocumentListResponse:
        conversation = await self.repo.get_conversation_by_id(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        if conversation is None:
            raise NotFoundException(
                message="Conversation not found.",
                error_code="CONVERSATION_NOT_FOUND",
            )

        pins = await self.repo.list_conversation_pins(conversation_id=conversation_id)
        items = [
            _conv_pin_to_item(pin, pin.document)
            for pin in pins
            if pin.document is not None
        ]
        return PinnedDocumentListResponse(
            pinned_documents=items,
            response_details=SchemaResponseDetails(
                status=True,
                description="Conversation pinned documents retrieved successfully.",
                count=len(items),
            ),
        )

    async def unpin_document(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
        document_id: UUID,
    ) -> DeleteResourceResponse:
        conversation = await self.repo.get_conversation_by_id(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        if conversation is None:
            raise NotFoundException(
                message="Conversation not found.",
                error_code="CONVERSATION_NOT_FOUND",
            )

        try:
            removed = await self.repo.unpin_document_from_conversation(
                conversation_id=conversation_id,
                document_id=document_id,
            )
            if not removed:
                raise NotFoundException(
                    message="Pinned document not found in this conversation.",
                    error_code="PINNED_DOCUMENT_NOT_FOUND",
                )
            await self.repo.db.commit()
        except NotFoundException:
            await self.repo.db.rollback()
            raise
        except Exception:
            await self.repo.db.rollback()
            raise

        return DeleteResourceResponse(
            deleted=True,
            resource_id=document_id,
            response_details=SchemaResponseDetails(
                status=True,
                description="Document unpinned from conversation successfully.",
                count=1,
            ),
        )

    async def resolve_effective_context(
        self,
        *,
        owner_user_id: UUID,
        conversation_id: UUID,
    ) -> EffectiveChatContext:
        """Merge Folder + Conversation custom instructions, model override, and pinned RAG docs."""
        conversation = await self.repo.get_conversation_with_effective_context(
            owner_user_id=owner_user_id,
            conversation_id=conversation_id,
        )
        if conversation is None:
            raise NotFoundException(
                message="Conversation not found.",
                error_code="CONVERSATION_NOT_FOUND",
            )

        folder = conversation.folder

        # Static -> Dynamic Zone 1 ordering (KV-cache friendly):
        # Tier 1 (Safe Profile Identity) -> Tier 2 (Global User Memory) ->
        # Tier 3 (Project/Folder Memory + Folder Instructions) -> Conversation Instructions
        instruction_parts: list[str] = []
        db_session = getattr(self.repo, "db", None)
        if db_session is not None and hasattr(db_session, "execute"):
            try:
                from modules.model_memory.personal_chat.memory_control import (
                    build_zone1_memory_prefix,
                )

                tiered_prefix = await build_zone1_memory_prefix(
                    db_session,
                    owner_user_id=owner_user_id,
                    folder_id=conversation.folder_id,
                )
                if tiered_prefix:
                    instruction_parts.append(tiered_prefix)
            except Exception as exc:
                logger.debug(
                    "Tier 1-3 Zone 1 memory prefix skipped for conv={} ({}: {}).",
                    conversation_id,
                    type(exc).__name__,
                    exc,
                )
        if folder is not None and (folder.custom_instructions or "").strip():
            instruction_parts.append(folder.custom_instructions.strip())
        if (conversation.custom_instructions or "").strip():
            instruction_parts.append(conversation.custom_instructions.strip())
        merged_instructions = "\n\n".join(instruction_parts) if instruction_parts else None

        conv_model = (conversation.model_override or "").strip() or None
        folder_model = (
            (folder.default_model or "").strip() or None if folder is not None else None
        )
        effective_model = (
            conv_model
            or folder_model
            or get_runtime_config().models_active.main_llm_model
        )

        ordered_doc_ids: list[UUID] = []
        seen_ids: set[UUID] = set()
        if folder is not None:
            for pin in folder.pinned_documents or []:
                if pin.document_id not in seen_ids:
                    seen_ids.add(pin.document_id)
                    ordered_doc_ids.append(pin.document_id)
        for pin in conversation.pinned_documents or []:
            if pin.document_id not in seen_ids:
                seen_ids.add(pin.document_id)
                ordered_doc_ids.append(pin.document_id)

        return EffectiveChatContext(
            conversation_id=conversation.id,
            folder_id=conversation.folder_id,
            custom_instructions=merged_instructions,
            effective_model=effective_model,
            pinned_document_ids=ordered_doc_ids if ordered_doc_ids else None,
        )
