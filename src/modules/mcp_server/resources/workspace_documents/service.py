from uuid import UUID

from fastmcp.dependencies import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from modules.coworkspace.model import DocAuthorType
from modules.coworkspace.repository import CoWorkspaceRepository
from modules.coworkspace.schema import (
    CreateDocumentRevisionRequest,
    CreateWorkspaceDocumentRequest,
)
from modules.coworkspace.service import CoWorkspaceService
from modules.mcp_server.dependencies import get_db_session, get_tool_request_scope
from modules.mcp_server.exceptions import GuardrailError
from modules.mcp_server.resources.workspace_documents.schema import (
    AgentWorkspaceDocListResult,
    AgentWorkspaceDocResult,
    AgentWorkspaceDocSummary,
)
from modules.mcp_server.schema import ToolRequestScope

_MAX_READ_CHARS = 24_000


def _parse_uuid(raw: str, label: str) -> UUID:
    cleaned = (raw or "").strip()
    try:
        return UUID(cleaned)
    except (ValueError, TypeError) as exc:
        raise GuardrailError(f"Invalid UUID for {label}: '{raw}'.") from exc


class AgentWorkspaceDocumentService:
    """User- and conversation-scoped FastMCP adapter delegating to `CoWorkspaceService`."""

    def __init__(
        self,
        doc_service: CoWorkspaceService,
        scope: ToolRequestScope | None = None,
    ) -> None:
        self._doc_service = doc_service
        self._scope = scope

    def _require_user_id(self) -> UUID:
        if self._scope is None or self._scope.user_id is None:
            raise GuardrailError(
                "Workspace document tools require an authenticated user request scope."
            )
        return self._scope.user_id

    def _optional_conversation_id(self) -> UUID | None:
        if self._scope is None or not self._scope.thread_id:
            return None
        try:
            return UUID(self._scope.thread_id)
        except (ValueError, TypeError):
            return None

    def _require_conversation_id(self) -> UUID:
        conv_id = self._optional_conversation_id()
        if conv_id is None:
            raise GuardrailError(
                "CoWorkspace document tools require an active conversation scope."
            )
        return conv_id

    async def list_workspace_documents(
        self,
        *,
        limit: int = 20,
    ) -> AgentWorkspaceDocListResult:
        user_id = self._require_user_id()
        conversation_id = self._require_conversation_id()
        capped_limit = max(1, min(50, int(limit)))

        listed = await self._doc_service.list_documents(
            owner_user_id=user_id,
            conversation_id=conversation_id,
            limit=capped_limit,
            offset=0,
        )
        summaries = [
            AgentWorkspaceDocSummary(
                document_id=str(doc.id),
                title=doc.title,
                doc_type=doc.doc_type.value,
                status=doc.status.value,
                current_version=doc.current_version,
                updated_at=doc.updated_at.isoformat(),
            )
            for doc in listed.documents
        ]
        return AgentWorkspaceDocListResult(
            conversation_id=str(conversation_id),
            documents=summaries,
            total=len(summaries),
        )

    async def create_workspace_document(
        self,
        *,
        title: str,
        content_markdown: str,
        change_summary: str | None = None,
    ) -> AgentWorkspaceDocResult:
        user_id = self._require_user_id()
        conversation_id = self._require_conversation_id()
        cleaned_title = (title or "").strip()
        if not cleaned_title:
            raise GuardrailError("title must not be empty.")

        res = await self._doc_service.create_document(
            owner_user_id=user_id,
            payload=CreateWorkspaceDocumentRequest(
                title=cleaned_title,
                conversation_id=conversation_id,
                initial_content=content_markdown or "",
                change_summary=change_summary or "Drafted by AI agent",
            ),
            author_type=DocAuthorType.AGENT,
        )
        return AgentWorkspaceDocResult(
            document_id=str(res.document.id),
            title=res.document.title,
            version_number=res.document.current_version,
            status=res.document.status.value,
            notice="Workspace document created.",
        )

    async def read_workspace_document(
        self,
        *,
        document_id: str,
        version: int | None = None,
    ) -> AgentWorkspaceDocResult:
        user_id = self._require_user_id()
        doc_uuid = _parse_uuid(document_id, "document_id")
        scoped_conv_id = self._optional_conversation_id()

        detail = await self._doc_service.get_document(
            owner_user_id=user_id,
            document_id=doc_uuid,
        )
        if (
            scoped_conv_id is not None
            and detail.document.conversation_id is not None
            and detail.document.conversation_id != scoped_conv_id
        ):
            raise GuardrailError(
                "This CoWorkspace document belongs to a different conversation."
            )

        if version is not None:
            rev_detail = await self._doc_service.get_revision(
                owner_user_id=user_id,
                document_id=doc_uuid,
                version_number=version,
            )
            content = rev_detail.revision.content_text
            ver_num = rev_detail.revision.version_number
        else:
            content = (
                detail.current_revision.content_text
                if detail.current_revision is not None
                else ""
            )
            ver_num = detail.document.current_version

        notice: str | None = None
        if len(content) > _MAX_READ_CHARS:
            content = content[:_MAX_READ_CHARS]
            notice = f"Content truncated to {_MAX_READ_CHARS} characters."

        return AgentWorkspaceDocResult(
            document_id=str(detail.document.id),
            title=detail.document.title,
            version_number=ver_num,
            status=detail.document.status.value,
            content_markdown=content,
            notice=notice,
        )

    async def update_workspace_document(
        self,
        *,
        document_id: str,
        content_markdown: str,
        change_summary: str | None = None,
    ) -> AgentWorkspaceDocResult:
        user_id = self._require_user_id()
        doc_uuid = _parse_uuid(document_id, "document_id")
        scoped_conv_id = self._optional_conversation_id()

        doc_detail = await self._doc_service.get_document(
            owner_user_id=user_id,
            document_id=doc_uuid,
        )
        if (
            scoped_conv_id is not None
            and doc_detail.document.conversation_id is not None
            and doc_detail.document.conversation_id != scoped_conv_id
        ):
            raise GuardrailError(
                "This CoWorkspace document belongs to a different conversation."
            )

        rev_detail = await self._doc_service.create_revision(
            owner_user_id=user_id,
            document_id=doc_uuid,
            payload=CreateDocumentRevisionRequest(
                content_text=content_markdown or "",
                change_summary=change_summary or "Revised by AI agent",
            ),
            author_type=DocAuthorType.AGENT,
        )
        return AgentWorkspaceDocResult(
            document_id=str(doc_uuid),
            title=doc_detail.document.title,
            version_number=rev_detail.revision.version_number,
            status=doc_detail.document.status.value,
            deduplicated=rev_detail.deduplicated,
            notice=(
                "Content unchanged; kept existing revision."
                if rev_detail.deduplicated
                else f"Updated to revision v{rev_detail.revision.version_number}."
            ),
        )


def get_agent_workspace_doc_service(
    db: AsyncSession = Depends(get_db_session),
    scope: ToolRequestScope | None = Depends(get_tool_request_scope),
) -> AgentWorkspaceDocumentService:
    """FastMCP DI provider wiring conversation-scoped `AgentWorkspaceDocumentService`."""
    doc_service = CoWorkspaceService(
        repo=CoWorkspaceRepository(db=db),
    )
    return AgentWorkspaceDocumentService(doc_service=doc_service, scope=scope)


__all__ = [
    "AgentWorkspaceDocumentService",
    "get_agent_workspace_doc_service",
]
