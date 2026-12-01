"""Chat domain service — the HITL gate-coverage contract.

Pure selection rules extracted from SendMessageUseCase (CRAP gate): the use
case maps the mismatch IDs to their centralized domain errors, the service
computes the mismatches.
"""


def unmatched_gate_ids(pending_ids: list[str], provided_ids: list[str]) -> list[str]:
    """Decision ids that do NOT match any pending gate (a decided or unknown
    gate) — mapped by the caller to HitlGateNotPendingError (409)."""
    return [gate_id for gate_id in provided_ids if gate_id not in pending_ids]


def uncovered_gate_ids(pending_ids: list[str], provided_ids: list[str]) -> list[str]:
    """Pending gates WITHOUT a decision in the provided payload — mapped by
    the caller to HitlCoverageError (422 with the explicit lists)."""
    return [gate_id for gate_id in pending_ids if gate_id not in provided_ids]
