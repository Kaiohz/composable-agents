import logging
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, status

from src.application.requests.chat import CreateThreadRequest
from src.application.responses.thread_history import ThreadHistory
from src.application.use_cases.create_thread import CreateThreadUseCase
from src.application.use_cases.delete_thread import DeleteThreadUseCase
from src.application.use_cases.get_thread import GetThreadUseCase
from src.application.use_cases.get_thread_history import GetThreadHistoryUseCase
from src.application.use_cases.get_tool_call import GetToolCallUseCase
from src.application.use_cases.list_pending_hitl import ListPendingHitlUseCase
from src.application.use_cases.list_threads import ListThreadsUseCase
from src.application.use_cases.list_tool_calls import ListToolCallsUseCase
from src.dependencies import (
    get_create_thread_use_case,
    get_delete_thread_use_case,
    get_get_thread_history_use_case,
    get_get_thread_use_case,
    get_get_tool_call_use_case,
    get_list_pending_hitl_use_case,
    get_list_threads_use_case,
    get_list_tool_calls_use_case,
)
from src.domain.entities.message import Message
from src.domain.entities.thread import Thread
from src.domain.entities.tool_call import ToolCall, ToolCallStatus
from src.domain.errors.messages import ErrorMessage
from src.domain.errors.thread import ThreadNotFoundError
from src.domain.logging.messages import LogMessage

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/threads", tags=["threads"])


@router.post("", status_code=status.HTTP_201_CREATED)
async def create_thread(
    body: CreateThreadRequest,
    use_case: Annotated[CreateThreadUseCase, Depends(get_create_thread_use_case)],
) -> Thread:
    logger.info(LogMessage.THREAD_CREATING, body.agent_name)
    thread = await use_case.execute(body.agent_name)
    logger.info(LogMessage.THREAD_CREATED, thread.id, thread.agent_name)
    return thread


@router.get("")
async def list_threads(
    use_case: Annotated[ListThreadsUseCase, Depends(get_list_threads_use_case)],
) -> list[Thread]:
    threads = await use_case.execute()
    logger.info(LogMessage.THREAD_LISTED, len(threads))
    return threads


@router.get("/{thread_id}")
async def get_thread(
    thread_id: str,
    use_case: Annotated[GetThreadUseCase, Depends(get_get_thread_use_case)],
) -> Thread:
    logger.info(LogMessage.THREAD_GETTING, thread_id)
    return await use_case.execute(thread_id)


@router.delete("/{thread_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_thread(
    thread_id: str,
    use_case: Annotated[DeleteThreadUseCase, Depends(get_delete_thread_use_case)],
) -> None:
    logger.info(LogMessage.THREAD_DELETING, thread_id)
    await use_case.execute(thread_id)


@router.get("/{thread_id}/messages")
async def list_messages(
    thread_id: str,
    use_case: Annotated[GetThreadUseCase, Depends(get_get_thread_use_case)],
) -> list[Message]:
    thread = await use_case.execute(thread_id)
    logger.info(LogMessage.THREAD_MESSAGES_LISTED, thread_id, len(thread.messages))
    return thread.messages


@router.get("/{thread_id}/tool-calls")
async def list_tool_calls(
    thread_id: str,
    use_case: Annotated[ListToolCallsUseCase, Depends(get_list_tool_calls_use_case)],
    status: str | None = None,
    turn_id: str | None = None,
    limit: int = 200,
    offset: int = 0,
) -> list[ToolCall]:
    """The runtime tool-call rows of a thread (light: args + result summary).

    Args:
        thread_id: Conversation thread identifier.
        status: Optional lifecycle filter (pending/completed/…).
        turn_id: Optional turn filter.
        limit/offset: Pagination (default 200 rows, 500 max).
        use_case: ListToolCallsUseCase wired at startup.

    Returns:
        The tool call rows, newest first.
    """
    parsed_status = ToolCallStatus(status) if status else None
    await get_get_thread_use_case().execute(thread_id)  # 404 for unknown/foreign threads
    logger.info(LogMessage.THREAD_TOOL_CALLS_LISTED, thread_id)
    return await use_case.execute(thread_id, status=parsed_status, turn_id=turn_id, limit=limit, offset=offset)


@router.get("/{thread_id}/hitl/pending")
async def list_pending_hitl(
    thread_id: str,
    use_case: Annotated[ListPendingHitlUseCase, Depends(get_list_pending_hitl_use_case)],
) -> list[ToolCall]:
    """The gates awaiting an owner decision, with their exact tool_call ids.

    The DB-backed replacement for the "deriving gates from the thread
    projection" pattern: subagent gates INCLUDED (their ids stream through
    the trace, the root checkpoint never exposed them).
    """
    await get_get_thread_use_case().execute(thread_id)  # 404 for unknown/foreign threads
    gates = await use_case.execute(thread_id)
    logger.info(LogMessage.THREAD_HITL_PENDING_LISTED, thread_id, len(gates))
    return gates


@router.get("/{thread_id}/tool-calls/{tool_call_id}")
async def get_tool_call(
    thread_id: str,
    use_case: Annotated[GetToolCallUseCase, Depends(get_get_tool_call_use_case)],
    tool_call_id: str,
    include_result: bool = False,
) -> dict:
    """One tool call row; ``include_result=true`` joins the FULL result.

    Args:
        thread_id: Conversation thread identifier.
        tool_call_id: The langgraph tool call id (row primary key).
        include_result: When true, the ``result`` key carries the full
            TOOL_RESULT payload (fetched from the trace by its event id).
        use_case: GetToolCallUseCase wired at startup.
    """
    await get_get_thread_use_case().execute(thread_id)  # 404 for unknown/foreign threads
    payload = await use_case.execute(thread_id, tool_call_id, include_result=include_result)
    if payload is None:
        raise ThreadNotFoundError(ErrorMessage.THREAD_TOOL_CALL_NOT_FOUND.format(tool_call_id=tool_call_id))
    return payload


@router.get("/{thread_id}/history")
async def get_thread_history(
    thread_id: str,
    use_case: Annotated[GetThreadHistoryUseCase, Depends(get_get_thread_history_use_case)],
    turn_limit: int = 20,
    before: str | None = None,
) -> ThreadHistory:
    """Return the thread's recent history grouped by turn (LAZY read).

    Only the ``turn_limit`` most recent turns (default 20, max 50); the
    streaming fragments are aggregated SQL-side; ``has_older``/``oldest_ts``
    drive the client's load-older pagination (``before= oldest_ts``).
    """
    logger.info(LogMessage.THREAD_GETTING, thread_id)
    before_ts = datetime.fromisoformat(before) if before else None
    return await use_case.execute(thread_id, turn_limit=turn_limit, before_ts=before_ts)
