"""Execution state for structured sessions, independent of the controller's stop latch."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ExecutionState:
    action_status: str = "idle"
    motion_permission: str = "enabled"
    session_status: str = "active"
    incident: dict | None = None

    def camera(self, paused):
        if self.session_status == "active":
            self.motion_permission = "paused" if paused else "enabled"

    def resolved(self, receipt):
        if receipt["data"].get("abort"):
            self.action_status = "aborted"
        elif receipt["status"] == "blocked":
            self.action_status = "rejected"
        elif receipt["status"] == "interrupted":
            self.action_status = "interrupted"
        else:
            self.action_status = "completed"

    def snapshot(self):
        return dict(action_status=self.action_status, motion_permission=self.motion_permission,
                    session_status=self.session_status, incident=self.incident)

    def lock(self, session, reason):
        """Latch before any further I/O. The station stops and detaches before analysis."""
        if self.session_status != "active":
            return
        if self.action_status == "running":
            self.action_status = "interrupted"
        self.motion_permission = "locked"
        self.session_status = "read_only"
        self.incident = dict(reason=str(reason)[:350], stop_confirmed=None)
        detach = getattr(session, "detach_after_fault", None)
        if detach:
            try:
                self.incident.update(detach(reason))
            except Exception as exc:
                self.incident["shutdown_error"] = str(exc)[:240]
                session.errors.append(f"Station shutdown failed: {exc}")
        store = session.structured.store
        store.bump("motion_locked")
        session.rec.event(dict(kind="motion_locked", **self.snapshot()))

    def finish(self):
        if self.action_status == "running":
            self.action_status = "interrupted"
        self.session_status = "finished"
        self.motion_permission = "locked"


def execution(session):
    if not hasattr(session, "execution_state"):
        session.execution_state = ExecutionState()
    return session.execution_state
