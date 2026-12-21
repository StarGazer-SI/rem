"""Real HTTP/ASGI SSE client and frame parser for live Project Rem E2E evaluation.

Supports both execution targets defined in ``02_end_to_end_route_evaluation.md``:
- ``--target asgi``: In-process ``httpx.AsyncClient(transport=ASGITransport(app=app))``
- ``--target http://127.0.0.1:8000``: Live HTTP/TCP Uvicorn server

Records every SSE frame (``id``, ``event``, ``data``) with millisecond timestamps, exact
Time-to-First-Token (TTFT), total latency, tool calls, citations, HIL interrupts,
stagnation signals, token counts, and exact ``Decimal`` USD cost.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from decimal import Decimal, InvalidOperation
import json
import time
from typing import Any
from uuid import UUID

import httpx
from pydantic import BaseModel, Field


class ParsedSSEEvent(BaseModel):
    """Single parsed SSE frame emitted by Project Rem's detached agent run stream."""

    seq: int | None = Field(default=None)
    event: str = Field(...)
    route: str | None = Field(default=None)
    data: dict[str, Any] = Field(default_factory=dict)
    elapsed_ms: float = Field(default=0.0, ge=0.0)


class CapturedTurnTrace(BaseModel):
    """Aggregated telemetry and output for one chat/HIL/resume SSE turn."""

    run_id: str | None = Field(default=None)
    status_code: int = Field(default=200)
    selected_route: str | None = Field(default=None)
    events: list[ParsedSSEEvent] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    document_updates: list[dict[str, Any]] = Field(default_factory=list)
    hil_events: list[dict[str, Any]] = Field(default_factory=list)
    stagnation_events: list[dict[str, Any]] = Field(default_factory=list)
    child_labourer_cycles: int = Field(default=0, ge=0)
    final_answer: str = Field(default="")
    ttft_ms: float | None = Field(default=None, ge=0.0)
    total_latency_ms: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    cost_usd: Decimal = Field(default=Decimal("0.000000"))
    error_message: str | None = Field(default=None)


def parse_sse_block(raw_block: str, *, elapsed_ms: float = 0.0) -> ParsedSSEEvent | None:
    """Parse one blank-line-delimited SSE frame block into a ``ParsedSSEEvent``."""
    event_id: int | None = None
    event_name: str | None = None
    data_lines: list[str] = []

    for raw_line in raw_block.splitlines():
        line = raw_line.rstrip("\r")
        if not line or line.startswith(":"):
            continue
        if line.startswith("id:"):
            raw_id = line[3:].strip()
            try:
                event_id = int(raw_id)
            except ValueError:
                event_id = None
        elif line.startswith("event:"):
            event_name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())

    if not event_name and not data_lines:
        return None

    raw_data = "\n".join(data_lines).strip()
    payload: dict[str, Any] = {}
    if raw_data:
        try:
            decoded = json.loads(raw_data)
            if isinstance(decoded, dict):
                payload = decoded
            else:
                payload = {"value": decoded}
        except json.JSONDecodeError:
            payload = {"raw": raw_data}

    # Project Rem wire payload wraps {"seq", "event", "route", "data"}
    inner_data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    resolved_seq = payload.get("seq", event_id)
    if resolved_seq is not None:
        try:
            resolved_seq = int(resolved_seq)
        except (TypeError, ValueError):
            resolved_seq = event_id
    resolved_event = str(event_name or payload.get("event") or "message")
    resolved_route = payload.get("route")
    if resolved_route is not None:
        resolved_route = str(resolved_route)

    return ParsedSSEEvent(
        seq=resolved_seq,
        event=resolved_event,
        route=resolved_route,
        data=inner_data,
        elapsed_ms=round(elapsed_ms, 2),
    )


async def iter_sse_events(
    lines: AsyncIterator[str],
    *,
    start_perf: float | None = None,
) -> AsyncIterator[ParsedSSEEvent]:
    """Incrementally parse an async line stream into ``ParsedSSEEvent`` objects."""
    t0 = start_perf if start_perf is not None else time.perf_counter()
    buf: list[str] = []

    async for line in lines:
        if line == "":
            if buf:
                elapsed = (time.perf_counter() - t0) * 1000.0
                parsed = parse_sse_block("\n".join(buf), elapsed_ms=elapsed)
                buf.clear()
                if parsed is not None:
                    yield parsed
        else:
            buf.append(line)

    if buf:
        elapsed = (time.perf_counter() - t0) * 1000.0
        parsed = parse_sse_block("\n".join(buf), elapsed_ms=elapsed)
        if parsed is not None:
            yield parsed


def _coerce_decimal(value: Any) -> Decimal:
    if value is None or value == "":
        return Decimal("0.000000")
    try:
        return Decimal(str(value)).quantize(Decimal("0.000001"))
    except (InvalidOperation, ValueError):
        return Decimal("0.000000")


def assemble_trace_from_events(
    events: list[ParsedSSEEvent],
    *,
    run_id: str | None = None,
    status_code: int = 200,
    total_latency_ms: float = 0.0,
) -> CapturedTurnTrace:
    """Fold a list of parsed SSE events into a structured ``CapturedTurnTrace``."""
    selected_route: str | None = None
    tokens_buf: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    document_updates: list[dict[str, Any]] = []
    hil_events: list[dict[str, Any]] = []
    stagnation_events: list[dict[str, Any]] = []
    child_cycles = 0
    ttft_ms: float | None = None
    final_answer_from_done: str | None = None
    error_message: str | None = None

    for ev in events:
        if ev.route and selected_route is None:
            selected_route = ev.route

        etype = ev.event
        data = ev.data

        if etype == "route_selected":
            if data.get("route"):
                selected_route = str(data["route"])
        elif etype == "token":
            chunk = str(data.get("token") or data.get("text") or data.get("delta") or "")
            if chunk and ttft_ms is None:
                ttft_ms = ev.elapsed_ms
            tokens_buf.append(chunk)
        elif etype in {"step_started", "step_completed"}:
            step_type = str(data.get("step_type") or data.get("type") or "")
            detail_text = json.dumps(data, ensure_ascii=False).lower()
            if "stagnation" in detail_text or "warn_repetitive" in detail_text or "blocked_stagnant" in detail_text:
                stagnation_events.append({"event": etype, "seq": ev.seq, **data})
            if step_type in {"plan_step", "verify"} or "cycle" in data:
                cycle_val = data.get("cycle")
                if isinstance(cycle_val, int):
                    child_cycles = max(child_cycles, cycle_val)
                elif etype == "step_started" and step_type == "plan_step":
                    child_cycles += 1
            if etype == "step_completed" and (data.get("tool_name") or step_type == "tool_call"):
                tool_calls.append(
                    {
                        "name": data.get("tool_name") or data.get("name"),
                        "arguments": data.get("arguments") or data.get("input_payload") or {},
                        "success": data.get("success", data.get("status") != "failed"),
                        "latency_ms": data.get("latency_ms"),
                        "error": data.get("error") or data.get("error_message"),
                    }
                )
        elif etype == "citations":
            raw_cits = data.get("citations") or data.get("items") or []
            if isinstance(raw_cits, list):
                citations.extend(c for c in raw_cits if isinstance(c, dict))
        elif etype == "document_updated":
            document_updates.append(dict(data))
        elif etype == "hil_required":
            hil_events.append({"seq": ev.seq, **data})
        elif etype == "done":
            if data.get("answer") or data.get("final_answer") or data.get("model_answer"):
                final_answer_from_done = str(
                    data.get("answer") or data.get("final_answer") or data.get("model_answer")
                )
            if isinstance(data.get("cycles_used"), int):
                child_cycles = max(child_cycles, int(data["cycles_used"]))
            if isinstance(data.get("citations"), list) and not citations:
                citations.extend(c for c in data["citations"] if isinstance(c, dict))
            if data.get("blocker_reason"):
                stagnation_events.append(
                    {"event": "done_blocked", "blocker_reason": data["blocker_reason"]}
                )
        elif etype == "error":
            error_message = str(data.get("message") or data.get("error") or data)

    final_answer = final_answer_from_done if final_answer_from_done is not None else "".join(tokens_buf)
    return CapturedTurnTrace(
        run_id=run_id,
        status_code=status_code,
        selected_route=selected_route,
        events=events,
        tool_calls=tool_calls,
        citations=citations,
        document_updates=document_updates,
        hil_events=hil_events,
        stagnation_events=stagnation_events,
        child_labourer_cycles=child_cycles,
        final_answer=final_answer,
        ttft_ms=ttft_ms,
        total_latency_ms=round(total_latency_ms, 2),
        error_message=error_message,
    )


class EvalSSEClient:
    """Async HTTP/ASGI client driving real Project Rem personal chat & HIL endpoints."""

    def __init__(
        self,
        *,
        access_token: str,
        target: str = "asgi",
        app: Any = None,
        extra_headers: dict[str, str] | None = None,
        timeout_sec: float = 180.0,
    ) -> None:
        self.target = target
        self.access_token = access_token
        headers = {
            "Authorization": f"Bearer {access_token}",
            "Accept": "text/event-stream, application/json",
        }
        if extra_headers:
            headers.update(extra_headers)

        timeout = httpx.Timeout(timeout_sec, connect=15.0)
        if target == "asgi":
            if app is None:
                from main import app as default_app

                app = default_app
            self._client = httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://eval-asgi.local",
                headers=headers,
                timeout=timeout,
            )
        else:
            self._client = httpx.AsyncClient(
                base_url=target.rstrip("/"),
                headers=headers,
                timeout=timeout,
            )

    async def close(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> EvalSSEClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

    async def create_conversation(
        self,
        *,
        title: str,
        custom_instructions: str | None = None,
    ) -> UUID:
        body: dict[str, Any] = {"title": title}
        if custom_instructions:
            body["customInstructions"] = custom_instructions
        resp = await self._client.post("/api/private/chat/conversations", json=body)
        resp.raise_for_status()
        data = resp.json()
        conv = data.get("conversation") or data
        return UUID(str(conv["id"]))

    async def pin_document(self, conversation_id: UUID, document_id: UUID) -> dict[str, Any]:
        resp = await self._client.post(
            f"/api/private/chat/conversations/{conversation_id}/documents",
            json={"documentId": str(document_id)},
        )
        resp.raise_for_status()
        return resp.json()

    async def _stream_post(
        self,
        url: str,
        payload: dict[str, Any],
    ) -> CapturedTurnTrace:
        t0 = time.perf_counter()
        events: list[ParsedSSEEvent] = []
        run_id: str | None = None
        status_code = 200

        async with self._client.stream("POST", url, json=payload) as resp:
            status_code = resp.status_code
            run_id = resp.headers.get("X-Agent-Run-Id") or resp.headers.get("x-agent-run-id")
            if status_code >= 400:
                body_bytes = await resp.aread()
                total_ms = (time.perf_counter() - t0) * 1000.0
                return CapturedTurnTrace(
                    run_id=run_id,
                    status_code=status_code,
                    total_latency_ms=round(total_ms, 2),
                    error_message=body_bytes.decode("utf-8", errors="replace"),
                )
            async for parsed in iter_sse_events(resp.aiter_lines(), start_perf=t0):
                events.append(parsed)

        total_ms = (time.perf_counter() - t0) * 1000.0
        return assemble_trace_from_events(
            events,
            run_id=run_id,
            status_code=status_code,
            total_latency_ms=total_ms,
        )

    async def _enrich_trace_from_run_audit(
        self,
        conversation_id: UUID,
        trace: CapturedTurnTrace,
    ) -> CapturedTurnTrace:
        """Enrich trace with DB-recorded tokens, exact Decimal cost, and AgentSteps."""
        if not trace.run_id:
            return trace
        try:
            runs_resp = await self._client.get(
                f"/api/private/chat/conversations/{conversation_id}/runs",
                params={"limit": 10},
            )
            if runs_resp.status_code == 200:
                runs_data = runs_resp.json().get("runs") or []
                for run in runs_data:
                    if str(run.get("id")) == str(trace.run_id):
                        trace.prompt_tokens = int(run.get("promptTokens", run.get("prompt_tokens", 0)) or 0)
                        trace.completion_tokens = int(
                            run.get("completionTokens", run.get("completion_tokens", 0)) or 0
                        )
                        raw_cost = run.get("estimatedCostUsd", run.get("estimated_cost_usd"))
                        trace.cost_usd = _coerce_decimal(raw_cost)
                        if not trace.selected_route and run.get("route"):
                            trace.selected_route = str(run["route"])
                        break
        except Exception:
            pass

        try:
            steps_resp = await self._client.get(f"/api/private/chat/runs/{trace.run_id}/steps")
            if steps_resp.status_code == 200:
                steps = steps_resp.json().get("steps") or []
                step_tools: list[dict[str, Any]] = []
                for step in steps:
                    tname = step.get("toolName") or step.get("tool_name")
                    if tname:
                        step_tools.append(
                            {
                                "name": tname,
                                "arguments": step.get("inputPayload") or step.get("input_payload") or {},
                                "output": step.get("outputPayload") or step.get("output_payload"),
                                "success": str(step.get("status", "")).lower() != "failed",
                                "latency_ms": step.get("latencyMs") or step.get("latency_ms"),
                                "error": step.get("errorMessage") or step.get("error_message"),
                            }
                        )
                if step_tools:
                    trace.tool_calls = step_tools
        except Exception:
            pass
        return trace

    async def send_message_sse(
        self,
        conversation_id: UUID,
        content: str,
    ) -> CapturedTurnTrace:
        trace = await self._stream_post(
            f"/api/private/chat/conversations/{conversation_id}/messages",
            {
                "content": content,
                "stream": True,
            },
        )
        return await self._enrich_trace_from_run_audit(conversation_id, trace)

    async def list_pending_hil(self, conversation_id: UUID | None = None) -> list[dict[str, Any]]:
        params = {"conversation_id": str(conversation_id)} if conversation_id else {}
        resp = await self._client.get("/api/private/chat/hil/pending", params=params)
        resp.raise_for_status()
        return resp.json().get("approvals") or []

    async def decide_hil_sse(
        self,
        approval_id: UUID | str,
        *,
        decision: str,
        conversation_id: UUID,
        user_feedback: str | None = None,
    ) -> CapturedTurnTrace:
        payload: dict[str, Any] = {"decision": decision, "stream": True}
        if user_feedback:
            payload["userFeedback"] = user_feedback
        trace = await self._stream_post(
            f"/api/private/chat/hil/{approval_id}/decide",
            payload,
        )
        return await self._enrich_trace_from_run_audit(conversation_id, trace)

    async def cancel_run(self, run_id: UUID | str) -> dict[str, Any]:
        resp = await self._client.post(f"/api/private/chat/runs/{run_id}/cancel")
        resp.raise_for_status()
        return resp.json()

    async def resume_run_sse(
        self,
        run_id: UUID | str,
        *,
        conversation_id: UUID,
        user_guidance: str | None = None,
    ) -> CapturedTurnTrace:
        payload: dict[str, Any] = {"stream": True}
        if user_guidance:
            payload["userGuidance"] = user_guidance
        trace = await self._stream_post(
            f"/api/private/chat/runs/{run_id}/resume",
            payload,
        )
        return await self._enrich_trace_from_run_audit(conversation_id, trace)

    async def list_workspace_documents(self, conversation_id: UUID | None = None) -> list[dict[str, Any]]:
        params = {"conversation_id": str(conversation_id)} if conversation_id else {}
        resp = await self._client.get("/api/private/chat/documents", params=params)
        if resp.status_code != 200:
            return []
        data = resp.json()
        return data.get("documents") or data.get("items") or []
