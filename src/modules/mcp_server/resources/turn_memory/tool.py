from typing import Annotated

from fastmcp import FastMCP
from fastmcp.dependencies import Depends
from pydantic import Field

from modules.mcp_server.resources.turn_memory.schema import InspectPrevTurnsResponse
from modules.mcp_server.resources.turn_memory.service import (
    TurnMemoryService,
    get_memory_service,
)

turn_memory_mcp = FastMCP("turn-memory-tools")


@turn_memory_mcp.tool(
    version="0.2",
    title="Inspect Previous Turns",
    name="inspect_prev_turns",
    description=(
        "Retrieve full verbatim details of specific earlier conversation turns from the active "
        "chat thread when topic summaries or briefs omit exact quotes, numbers, payloads, or "
        "prior decisions. Pass exact turn UUIDs or chronological turn numbers in `turn_ids` "
        "(e.g., ['4'] or ['turn_4']) or `turn_numbers` (e.g., [4])."
    ),
    output_schema=InspectPrevTurnsResponse.model_json_schema(),
    tags={"single_step", "multi_step", "agentic"},
)
async def inspect_prev_turns_tool(
    turn_ids: Annotated[
        list[str] | None,
        Field(
            description=(
                "Up to 3 turn identifiers from the active thread: exact turn UUIDs "
                "or chronological turn references like '4' or 'turn_4'."
            )
        ),
    ] = None,
    turn_numbers: Annotated[
        list[int] | None,
        Field(
            description=(
                "Optional alias for chronological 1-based turn numbers (e.g., [1, 4])."
            )
        ),
    ] = None,
    thread_id: Annotated[
        str | None,
        Field(
            description=(
                "Optional thread ID; omitted during active chat turns because the "
                "server enforces the current thread automatically."
            )
        ),
    ] = None,
    service: TurnMemoryService = Depends(get_memory_service),
) -> InspectPrevTurnsResponse:
    combined: list[str] = []
    for raw in turn_ids or []:
        s = str(raw).strip()
        if s:
            combined.append(s)
    for num in turn_numbers or []:
        combined.append(str(num))
    return await service.inspect_prev_turns(
        turn_ids=combined,
        thread_id=thread_id,
    )
