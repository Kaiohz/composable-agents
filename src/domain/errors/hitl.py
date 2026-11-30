"""Human-in-the-loop domain errors."""

from src.domain.errors.base import DomainError
from src.domain.errors.codes import ErrorCode


class InvalidHitlActionError(DomainError):
    """Invalid HITL action submitted for an interrupted tool call."""

    status_code = ErrorCode.BAD_REQUEST


class PendingGatesNotFoundError(DomainError):
    """A resume named gates while the thread has NO pending gate (already
    decided, or the park predates the tool_calls table)."""

    status_code = ErrorCode.CONFLICT


class HitlGateNotPendingError(DomainError):
    """A decision references a tool call that is not pending — already
    decided by a concurrent resume, or never parked."""

    status_code = ErrorCode.CONFLICT


class HitlCoverageError(DomainError):
    """The decisions do not cover every pending gate (or cover more).
    The detail carries the explicit pending and provided id lists."""

    status_code = ErrorCode.UNPROCESSABLE_ENTITY
