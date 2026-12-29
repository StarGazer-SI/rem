from uuid import UUID

from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import StreamingResponse
from loguru import logger

from dependencies.current_user import require_user_profile_and_get_id
from dependencies.rate_limit import rate_limit_by_user
from exceptions.app_exception import InternalServerException
from modules.personal_chat.agent.hil_service import (
    HILApprovalService,
    get_hil_approval_service,
)
from modules.personal_chat.agent.orchestrator import (
    ChatOrchestratorService,
    get_chat_orchestrator_service,
)
from modules.personal_chat.agent.schema import (
    AgentRunListResponse,
    AgentStepListResponse,
    CancelRunResponse,
    ChatTurnResponse,
    DecideHILRequest,
    HILApprovalDetailResponse,
    HILApprovalListResponse,
    RegenerateMessageRequest,
    ResumeRunRequest,
    SendChatMessageRequest,
    StartConversationMessageRequest,
)

router = APIRouter(
    prefix="/api/private/chat",
    tags=["Personal Chat: Orchestration, SSE Streaming & Runs"],
)

_SSE_HEADERS = {
    "Cache-Control": "no-cache, no-transform",
    "Connection": "keep-alive",
    "Content-Encoding": "identity",
    "X-Accel-Buffering": "no",
}

_SSE_OPEN_FRAME = ": stream-open\n\n"


@router.post(
    "/messages",
    summary="Atomically create a conversation on the first message and stream (SSE) or await (JSON) a detached AI turn",
    status_code=status.HTTP_200_OK,
    response_model=ChatTurnResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def start_conversation_and_send_message(
    payload: StartConversationMessageRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    orchestrator: ChatOrchestratorService = Depends(get_chat_orchestrator_service),
):
    logger.info(
        "User {} starting new conversation with first message (folder_id={}, stream={}).",
        user_id,
        payload.folder_id,
        payload.stream,
    )
    handle, conversation_id, run_id, _user_msg_id, _assistant_msg_id = (
        await orchestrator.start_new_conversation_turn(
            owner_user_id=user_id,
            payload=payload,
        )
    )

    if payload.stream:
        async def _event_gen():
            yield _SSE_OPEN_FRAME
            async for buffered in handle.subscribe(after_seq=0):
                yield buffered.to_sse()

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                **_SSE_HEADERS,
                "X-Agent-Run-Id": str(run_id),
                "X-Conversation-Id": str(conversation_id),
            },
        )

    result = await orchestrator.run_manager.await_completion(
        run_id=run_id,
        owner_user_id=user_id,
    )
    if result is None:
        raise InternalServerException(
            message="Chat orchestration failed before completing.",
            error_code="CHAT_TURN_FAILED",
        )
    return result


@router.post(
    "/conversations/{conversation_id}/messages",
    summary="Send a chat message and stream (SSE) or await (JSON) a detached AI turn",
    status_code=status.HTTP_200_OK,
    response_model=ChatTurnResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def send_chat_message(
    conversation_id: UUID,
    payload: SendChatMessageRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    orchestrator: ChatOrchestratorService = Depends(get_chat_orchestrator_service),
):
    logger.info(
        "User {} sending chat message in conv={} (stream={}).",
        user_id,
        conversation_id,
        payload.stream,
    )
    handle, run_id, _user_msg_id, _assistant_msg_id = (
        await orchestrator.start_message_turn(
            owner_user_id=user_id,
            conversation_id=conversation_id,
            payload=payload,
        )
    )

    if payload.stream:
        async def _event_gen():
            yield _SSE_OPEN_FRAME
            async for buffered in handle.subscribe(after_seq=0):
                yield buffered.to_sse()

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={**_SSE_HEADERS, "X-Agent-Run-Id": str(run_id)},
        )

    result = await orchestrator.run_manager.await_completion(
        run_id=run_id,
        owner_user_id=user_id,
    )
    if result is None:
        raise InternalServerException(
            message="Chat orchestration failed before completing.",
            error_code="CHAT_TURN_FAILED",
        )
    return result


@router.post(
    "/conversations/{conversation_id}/messages/{message_id}/regenerate",
    summary="Regenerate an assistant reply as a new sibling branch via detached background run",
    status_code=status.HTTP_200_OK,
    response_model=ChatTurnResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=20, window_sec=60))],
)
async def regenerate_chat_message(
    conversation_id: UUID,
    message_id: UUID,
    payload: RegenerateMessageRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    orchestrator: ChatOrchestratorService = Depends(get_chat_orchestrator_service),
):
    handle, run_id, _user_msg_id, _assistant_msg_id = (
        await orchestrator.start_regenerate_turn(
            owner_user_id=user_id,
            conversation_id=conversation_id,
            message_id=message_id,
            payload=payload,
        )
    )

    if payload.stream:
        async def _event_gen():
            yield _SSE_OPEN_FRAME
            async for buffered in handle.subscribe(after_seq=0):
                yield buffered.to_sse()

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={**_SSE_HEADERS, "X-Agent-Run-Id": str(run_id)},
        )

    result = await orchestrator.run_manager.await_completion(
        run_id=run_id,
        owner_user_id=user_id,
    )
    if result is None:
        raise InternalServerException(
            message="Chat regeneration failed before completing.",
            error_code="CHAT_TURN_FAILED",
        )
    return result


@router.get(
    "/runs/{run_id}/stream",
    summary="Re-attach to an active or recently finished detached agent run SSE stream",
    status_code=status.HTTP_200_OK,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def reattach_run_stream(
    run_id: UUID,
    after_seq: int = Query(default=0, ge=0),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    orchestrator: ChatOrchestratorService = Depends(get_chat_orchestrator_service),
) -> StreamingResponse:
    async def _gen():
        yield _SSE_OPEN_FRAME
        async for frame in orchestrator.stream_run_sse(
            owner_user_id=user_id,
            run_id=run_id,
            after_seq=after_seq,
        ):
            yield frame

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={**_SSE_HEADERS, "X-Agent-Run-Id": str(run_id)},
    )


@router.post(
    "/runs/{run_id}/resume",
    summary="Resume a failed or checkpoint-paused agent run from its exact LangGraph checkpoint",
    status_code=status.HTTP_200_OK,
    response_model=ChatTurnResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=20, window_sec=60))],
)
async def resume_agent_run(
    run_id: UUID,
    payload: ResumeRunRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    orchestrator: ChatOrchestratorService = Depends(get_chat_orchestrator_service),
):
    handle, resumed_run_id, _user_msg_id, _assistant_msg_id = (
        await orchestrator.start_resume_run(
            owner_user_id=user_id,
            run_id=run_id,
            payload=payload,
        )
    )

    if payload.stream:
        async def _event_gen():
            yield _SSE_OPEN_FRAME
            async for buffered in handle.subscribe(after_seq=0):
                yield buffered.to_sse()

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={**_SSE_HEADERS, "X-Agent-Run-Id": str(resumed_run_id)},
        )

    result = await orchestrator.run_manager.await_completion(
        run_id=resumed_run_id,
        owner_user_id=user_id,
    )
    if result is None:
        raise InternalServerException(
            message="Resumed agent run failed before completing.",
            error_code="CHAT_TURN_FAILED",
        )
    return result


@router.post(
    "/runs/{run_id}/cancel",
    summary="Explicitly cancel an in-flight background agent run",
    status_code=status.HTTP_200_OK,
    response_model=CancelRunResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def cancel_agent_run(
    run_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    orchestrator: ChatOrchestratorService = Depends(get_chat_orchestrator_service),
) -> CancelRunResponse:
    return await orchestrator.cancel_run(
        owner_user_id=user_id,
        run_id=run_id,
    )


@router.get(
    "/conversations/{conversation_id}/runs",
    summary="List keyset-paginated AI runs for a conversation (audit, tokens & Decimal cost)",
    status_code=status.HTTP_200_OK,
    response_model=AgentRunListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_conversation_runs(
    conversation_id: UUID,
    limit: int = Query(default=20, ge=1, le=100),
    cursor: str | None = Query(default=None),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    orchestrator: ChatOrchestratorService = Depends(get_chat_orchestrator_service),
) -> AgentRunListResponse:
    return await orchestrator.list_runs(
        owner_user_id=user_id,
        conversation_id=conversation_id,
        limit=limit,
        cursor=cursor,
    )


@router.get(
    "/runs/{run_id}/steps",
    summary="List discrete execution steps for an AI agent run",
    status_code=status.HTTP_200_OK,
    response_model=AgentStepListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_agent_run_steps(
    run_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    orchestrator: ChatOrchestratorService = Depends(get_chat_orchestrator_service),
) -> AgentStepListResponse:
    return await orchestrator.list_steps(
        owner_user_id=user_id,
        run_id=run_id,
    )


# =====================================================================
# Human-in-the-Loop (HIL) Approvals & Deterministic Resume Endpoints
# =====================================================================


@router.get(
    "/hil/pending",
    summary="List active non-expired pending HIL approvals across conversations",
    status_code=status.HTTP_200_OK,
    response_model=HILApprovalListResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def list_pending_hil_approvals(
    conversation_id: UUID | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=100),
    user_id: UUID = Depends(require_user_profile_and_get_id),
    hil_service: HILApprovalService = Depends(get_hil_approval_service),
) -> HILApprovalListResponse:
    return await hil_service.list_pending(
        owner_user_id=user_id,
        conversation_id=conversation_id,
        limit=limit,
    )


@router.get(
    "/hil/{approval_id}",
    summary="Inspect a single HIL approval record (action summary, proposed payload & expiry)",
    status_code=status.HTTP_200_OK,
    response_model=HILApprovalDetailResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=60, window_sec=60))],
)
async def get_hil_approval_detail(
    approval_id: UUID,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    hil_service: HILApprovalService = Depends(get_hil_approval_service),
) -> HILApprovalDetailResponse:
    return await hil_service.get_detail(
        owner_user_id=user_id,
        approval_id=approval_id,
    )


@router.post(
    "/hil/{approval_id}/decide",
    summary="Approve or reject a pending HIL checkpoint and deterministically resume the LangGraph run",
    status_code=status.HTTP_200_OK,
    response_model=ChatTurnResponse,
    dependencies=[Depends(rate_limit_by_user(max_requests=30, window_sec=60))],
)
async def decide_hil_approval(
    approval_id: UUID,
    payload: DecideHILRequest,
    user_id: UUID = Depends(require_user_profile_and_get_id),
    hil_service: HILApprovalService = Depends(get_hil_approval_service),
):
    handle, run_id, _user_msg_id, _assistant_msg_id = (
        await hil_service.decide_and_resume(
            owner_user_id=user_id,
            approval_id=approval_id,
            payload=payload,
        )
    )

    if payload.stream:
        async def _event_gen():
            yield _SSE_OPEN_FRAME
            async for buffered in handle.subscribe(after_seq=0):
                yield buffered.to_sse()

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={**_SSE_HEADERS, "X-Agent-Run-Id": str(run_id)},
        )

    result = await hil_service.orchestrator.run_manager.await_completion(
        run_id=run_id,
        owner_user_id=user_id,
    )
    if result is None:
        raise InternalServerException(
            message="HIL resumed execution failed before completing.",
            error_code="CHAT_TURN_FAILED",
        )
    return result
