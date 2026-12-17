"""Create one private Grok bot in the isolated profile.

This ports the verified New Bot dialog path from the Acceptance 02 pilot.
It clicks the Hebrew ``Bot חדש`` control, requires a name-only dialog
(``ביטול`` / ``יצירה``, no permission controls), and records ownership only
after the roster shows exactly one new agent id. It does not send a chat
message and does not call ``createAgent`` over Electron RPC.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from transcription_review_agent.codex_desktop.execution_boundary import (
    require_provider_execution,
)
from transcription_review_agent.grok_desktop.registry import (
    DuplicateResourceError,
    ResourceKind,
    ResourceRegistry,
)
from transcription_review_agent.grok_desktop.transcript import (
    classify_preflight,
    preflight_expression,
    select_expression,
)

CreationStatus = Literal["ready", "uncertain", "error", "blocked"]
Submission = Literal["unestablished", "not_submitted", "may_have_submitted"]
_RETRYABLE_PRESUBMISSION = frozenset(
    {"session_startup_failed", "operator_reconciled_presubmission"}
)
_HISTORY_LIMIT = 8
_DETAIL_LIMIT = 160

_BOT_NAME = re.compile(r"^[\w .,'-]{1,72}$", re.UNICODE)
_CANCEL = "ביטול"
_CREATE = "יצירה"
_NEW_LABEL = "Bot חדש"
_CANCEL_CODES = (0x05D1, 0x05D9, 0x05D8, 0x05D5, 0x05DC)
_CREATE_CODES = (0x05D9, 0x05E6, 0x05D9, 0x05E8, 0x05D4)


class CdpSession(Protocol):
    def evaluate(self, expression: str) -> Any: ...

    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class BotCreationRequest:
    request_id: str
    bot_name: str
    source_document_id: str
    local_id: str = ""


@dataclass(frozen=True, slots=True)
class BotCreationResult:
    status: CreationStatus
    request_id: str
    agent_id: str = ""
    bot_name: str = ""
    reason: str = ""
    sent: bool = False
    replayed: bool = False
    ownership_evidence: str = ""
    submission: Submission = "unestablished"
    detail: str = ""
    prior_reason: str = ""

    def to_public_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "request_id": self.request_id,
            "agent_id": self.agent_id,
            "bot_name": self.bot_name,
            "reason": self.reason,
            "sent": self.sent,
            "replayed": self.replayed,
            "ownership_evidence": self.ownership_evidence,
            "submission": self.submission,
            "detail": self.detail,
            "prior_reason": self.prior_reason,
        }


class BotCreationJournal:
    """Exactly-once create journal.

    A ready bot is reused. A result that may have submitted is never retried.
    Only a record this journal marked ``not_submitted`` can be replaced, and
    only when the caller passes a fresh authorization. An unfinished
    ``creation_started`` reservation stays fail-closed.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._records: dict[str, BotCreationResult] = {}
        self._history: dict[str, list[dict[str, object]]] = {}
        self._snapshot: bytes | None = None
        if path.is_file():
            self._snapshot = path.read_bytes()
            self._records = self._read(self._snapshot)

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        """Reload from disk and hold the journal across one reservation or completion.

        The lock is released before the Desktop session starts. An interrupted
        reservation stays fail-closed for every later caller. Completion uses
        this same lock, reloads, and updates only its own request. Lock
        identity is ``<journal>.lock``.
        """

        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_name(self.path.name + ".lock")
        descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o644)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            self._reload()
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            os.close(descriptor)

    def _reload(self) -> None:
        self._history = {}
        if self.path.is_file():
            self._snapshot = self.path.read_bytes()
            self._records = self._read(self._snapshot)
        else:
            self._snapshot = None
            self._records = {}

    def begin(
        self, request: BotCreationRequest, *, retry_authorized: bool = False
    ) -> BotCreationResult | None:
        existing = self._records.get(request.request_id)
        if existing is None:
            return None
        if existing.status == "ready" and existing.agent_id:
            return BotCreationResult(
                status="ready",
                request_id=existing.request_id,
                agent_id=existing.agent_id,
                bot_name=existing.bot_name,
                reason=existing.reason or "creation_reused",
                sent=existing.sent,
                replayed=True,
                ownership_evidence=existing.ownership_evidence,
                submission=existing.submission,
                detail=existing.detail,
                prior_reason=existing.prior_reason,
            )
        if retry_authorized and _retryable_presubmission(existing):
            if not _same_bot_name(existing.bot_name, request.bot_name):
                return self._replay(existing)
            self._rearm(request, existing)
            return None
        return self._replay(existing)

    def reconcile_unestablished(
        self, request: BotCreationRequest, *, rationale: str
    ) -> BotCreationResult:
        """Record one operator decision for one unfinished reservation.

        This does not open a session and does not submit creation. The journal
        is reloaded under the creation lock, and only this request is updated.
        The stored bot name must already match the request. A missing,
        mismatched, or already resolved record is left unchanged.
        """

        with self.exclusive():
            existing = self._records.get(request.request_id)
            if existing is None:
                return BotCreationResult(
                    status="error",
                    request_id=request.request_id,
                    bot_name=request.bot_name,
                    reason="reconciliation_refused",
                    replayed=True,
                )
            if not _same_bot_name(existing.bot_name, request.bot_name):
                return BotCreationResult(
                    status="error",
                    request_id=existing.request_id,
                    bot_name=existing.bot_name,
                    reason="identity_mismatch",
                    replayed=True,
                    submission=existing.submission,
                )
            if _reconciled_presubmission(existing):
                return self._replay(existing)
            if not _unestablished_reservation(existing):
                return self._replay(existing)
            text = " ".join(rationale.split())
            if not text or len(text) > _DETAIL_LIMIT:
                return BotCreationResult(
                    status="error",
                    request_id=existing.request_id,
                    bot_name=existing.bot_name,
                    reason="rationale_rejected",
                    replayed=True,
                )
            archived = existing.to_public_dict()
            reconciled = BotCreationResult(
                status="error",
                request_id=existing.request_id,
                bot_name=existing.bot_name,
                reason="operator_reconciled_presubmission",
                sent=False,
                submission="not_submitted",
                prior_reason=existing.reason,
                detail=text,
            )
            self._records[request.request_id] = reconciled
            self._history[request.request_id] = _append_history(
                self._history.get(request.request_id, []), archived
            )
            self._commit()
            return reconciled

    def has_open_reservation(self, request_id: str) -> bool:
        existing = self._records.get(request_id)
        return existing is not None and _unestablished_reservation(existing)

    def reserve(self, request: BotCreationRequest) -> None:
        """Publish one reservation. The caller must already hold ``exclusive``."""
        if request.request_id in self._records:
            raise ValueError("creation request is already reserved")
        self._records[request.request_id] = BotCreationResult(
            status="uncertain",
            request_id=request.request_id,
            bot_name=request.bot_name,
            reason="creation_started",
            sent=False,
        )
        self._commit()

    def finish(self, result: BotCreationResult) -> None:
        """Record one completion and keep every other request.

        A stale in-memory snapshot is discarded. The file is reloaded under
        ``exclusive``, the request id and bot name are checked, and only that
        entry is replaced. The same completion can be recorded again. A
        different result cannot overwrite a completed entry, which is what
        previously failed the whole write when another request had reserved.
        """

        with self.exclusive():
            existing = self._records.get(result.request_id)
            if existing is None or existing.request_id != result.request_id:
                raise ValueError("creation request was not reserved")
            if existing.bot_name and not _same_bot_name(
                existing.bot_name, result.bot_name
            ):
                raise ValueError("creation request identity changed")
            if _same_creation(existing, result):
                return
            if not _open_creation(existing):
                raise ValueError("creation result conflicts with the stored result")
            self._records[result.request_id] = result
            self._commit()

    def _replay(
        self, existing: BotCreationResult, *, reason: str = ""
    ) -> BotCreationResult:
        return BotCreationResult(
            status="uncertain" if existing.status != "error" else "error",
            request_id=existing.request_id,
            agent_id=existing.agent_id,
            bot_name=existing.bot_name,
            reason=reason or existing.reason or "prior_creation_not_ready",
            sent=existing.sent,
            replayed=True,
            ownership_evidence=existing.ownership_evidence,
            submission=existing.submission,
            detail=existing.detail,
            prior_reason=existing.prior_reason,
        )

    def _rearm(self, request: BotCreationRequest, existing: BotCreationResult) -> None:
        """Replace one proven pre-submission record with a new reservation.

        The caller must already hold ``exclusive``. The previous record is
        appended to history before the new reservation is committed. A crash
        after this write is an unestablished reservation and is not retried.
        """

        self._history[request.request_id] = _append_history(
            self._history.get(request.request_id, []), existing.to_public_dict()
        )
        self._records[request.request_id] = BotCreationResult(
            status="uncertain",
            request_id=request.request_id,
            bot_name=existing.bot_name,
            reason="creation_started",
            sent=False,
            submission="unestablished",
            prior_reason=existing.reason,
        )
        self._commit()

    def _commit(self) -> None:
        current = self.path.read_bytes() if self.path.is_file() else None
        if current != self._snapshot:
            raise ValueError("bot creation journal was replaced")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        attempts: dict[str, dict[str, object]] = {}
        for key, value in self._records.items():
            payload = value.to_public_dict()
            history = self._history.get(key, [])
            if history:
                payload["history"] = history
            attempts[key] = payload
        body = {
            "schema_version": "grok-bot-creation-journal-v1",
            "attempts": attempts,
        }
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        text = json.dumps(body, indent=2, sort_keys=True) + "\n"
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, self.path)
        self._snapshot = text.encode("utf-8")

    def _read(self, payload: bytes) -> dict[str, BotCreationResult]:
        raw = json.loads(payload)
        if not isinstance(raw, dict) or raw.get("schema_version") != (
            "grok-bot-creation-journal-v1"
        ):
            raise ValueError("bot creation journal is invalid")
        attempts = raw.get("attempts")
        if not isinstance(attempts, dict):
            raise ValueError("bot creation journal is invalid")
        out: dict[str, BotCreationResult] = {}
        for key, item in attempts.items():
            if not isinstance(item, dict):
                raise ValueError("bot creation journal is invalid")
            request_id = str(key)
            body_id = item.get("request_id")
            if not isinstance(body_id, str) or body_id != request_id:
                raise ValueError(
                    "bot creation journal request id does not match its key"
                )
            out[request_id] = _result_from_json(item)
            history = item.get("history")
            if isinstance(history, list):
                self._history[request_id] = [
                    entry for entry in history if isinstance(entry, dict)
                ][-_HISTORY_LIMIT:]
        return out


_ROSTER = r"""
(() => {
  function rowName(node) {
    const desc = String(node.getAttribute("aria-description") || "");
    const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT);
    let n;
    while ((n = walker.nextNode())) {
      const t = String(n.textContent || "").replace(/\s+/g, " ").trim();
      if (!t) continue;
      if (desc && (desc === t || desc.indexOf(t) === 0)) continue;
      return t.slice(0, 80);
    }
    return "";
  }
  const rows = Array.from(document.querySelectorAll("button[data-agent-id]")).map(b => ({
    id: String(b.getAttribute("data-agent-id") || ""),
    name: rowName(b)
  }));
  return {count: rows.length, rows: rows};
})()
"""

_CLICK_NEW = f"""
(() => {{
  const buttons = Array.from(document.querySelectorAll("button")).filter(
    b => b.getAttribute("aria-label") === {_NEW_LABEL!r}
  );
  if (buttons.length !== 1) return {{ok: false, count: buttons.length}};
  buttons[0].click();
  return {{ok: true, count: 1}};
}})()
"""

_SNAP = f"""
(() => {{
  const dialog = document.querySelector('[role="dialog"]');
  const menu = Array.from(document.querySelectorAll('[role="menuitem"]')).slice(0, 8).map(
    el => String(el.textContent || "").replace(/\\s+/g, " ").trim().slice(0, 60)
  );
  if (!dialog) return {{dialog: false, menu: menu}};
  const inputs = Array.from(dialog.querySelectorAll("input, textarea")).filter(el => {{
    const t = String(el.getAttribute("type") || "").toLowerCase();
    return t !== "hidden" && t !== "checkbox";
  }}).map(el => ({{
    tag: el.tagName,
    type: String(el.getAttribute("type") || ""),
    placeholder: String(el.getAttribute("placeholder") || "").slice(0, 80),
    aria: String(el.getAttribute("aria-label") || "").slice(0, 80)
  }}));
  const buttons = Array.from(dialog.querySelectorAll("button")).map(
    b => String(b.getAttribute("aria-label") || b.textContent || "").replace(/\\s+/g, " ").trim().slice(0, 60)
  ).filter(t => t && !/צורת|צבע|סגיר/.test(t));
  const checks = dialog.querySelectorAll('input[type="checkbox"], [role="switch"]').length;
  const blob = buttons.join(" ") + " " + menu.join(" ");
  const codes = (text) => Array.from(text).map(ch => ch.codePointAt(0));
  const nameOnly = checks === 0 && inputs.length === 1 && buttons.length === 2
    && buttons.slice().sort().join("|") === [{_CANCEL!r}, {_CREATE!r}].sort().join("|");
  return {{
    dialog: true,
    checks: checks,
    inputCount: inputs.length,
    buttonCodes: buttons.map(codes),
    menuCount: menu.length,
    permissionText: /allow|approve|connector|execution|vault|אפשר|אשר/i.test(blob),
    nameOnly: nameOnly
  }};
}})()
"""


def _fill_expression(bot_name: str) -> str:
    return f"""
(() => {{
  const dialog = document.querySelector('[role="dialog"]');
  if (!dialog) return {{ok: false, reason: "no-dialog"}};
  if (dialog.querySelectorAll('input[type="checkbox"], [role="switch"]').length) {{
    return {{ok: false, reason: "permission-control"}};
  }}
  const inputs = Array.from(dialog.querySelectorAll("input, textarea")).filter(el => {{
    const t = String(el.getAttribute("type") || "").toLowerCase();
    return t !== "hidden" && t !== "checkbox";
  }});
  const wanted = {_CREATE!r};
  const buttons = Array.from(dialog.querySelectorAll("button")).filter(
    b => String(b.getAttribute("aria-label") || b.textContent || "").replace(/\\s+/g, " ").trim() === wanted
  );
  if (inputs.length !== 1 || buttons.length !== 1) {{
    return {{ok: false, reason: "shape", inputs: inputs.length, buttons: buttons.length}};
  }}
  const el = inputs[0];
  const proto = el.tagName === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  Object.getOwnPropertyDescriptor(proto, "value").set.call(el, {bot_name!r});
  el.dispatchEvent(new Event("input", {{bubbles: true}}));
  el.dispatchEvent(new Event("change", {{bubbles: true}}));
  if (buttons[0].disabled) return {{ok: false, reason: "create-disabled"}};
  buttons[0].click();
  return {{ok: true}};
}})()
"""


class GrokBotCreator:
    """Create one private bot through the isolated Desktop dialog."""

    def __init__(
        self,
        *,
        open_session: Any,
        journal: BotCreationJournal,
        registry: ResourceRegistry,
        sleeper: Any = time.sleep,
        roster_timeout: float = 20.0,
        preflight_timeout: float = 25.0,
        retry_authorized: bool = False,
    ) -> None:
        self._open_session = open_session
        self._journal = journal
        self._registry = registry
        self._sleep = sleeper
        self._roster_timeout = roster_timeout
        self._preflight_timeout = preflight_timeout
        self.retry_authorized = retry_authorized

    def create(self, request: BotCreationRequest) -> BotCreationResult:
        with self._journal.exclusive():
            prior = self._journal.begin(request, retry_authorized=self.retry_authorized)
            if prior is not None:
                return prior
            name = " ".join(request.bot_name.split())
            if not _BOT_NAME.fullmatch(name):
                return BotCreationResult(
                    status="error",
                    request_id=request.request_id,
                    bot_name=name,
                    reason="bad_bot_name",
                )
            require_provider_execution()
            if not self._journal.has_open_reservation(request.request_id):
                self._journal.reserve(request)
        try:
            session = self._open_session()
        except Exception as exc:  # noqa: BLE001 - startup must finish the journal
            return self._finish(
                request,
                "error",
                reason="session_startup_failed",
                bot_name=name,
                sent=False,
                submission="not_submitted",
                detail=_startup_detail(exc),
            )
        try:
            before = self._wait_roster(session)
            before_ids = {row["id"] for row in before if row["id"]}
            if not before_ids:
                return self._finish(
                    request,
                    "error",
                    reason="roster_not_ready",
                    bot_name=name,
                    sent=False,
                )
            if any(row["name"] == name for row in before):
                return self._finish(
                    request,
                    "error",
                    reason="name_already_present",
                    bot_name=name,
                    sent=False,
                )
            clicked = session.evaluate(_CLICK_NEW)
            if not isinstance(clicked, dict) or clicked.get("ok") is not True:
                return self._finish(
                    request,
                    "error",
                    reason="new_button_not_unique",
                    bot_name=name,
                    sent=False,
                )
            self._sleep(1.0)
            snap = session.evaluate(_SNAP)
            if not _name_only_dialog(snap):
                return self._finish(
                    request,
                    "error",
                    reason="create_dialog_not_name_only",
                    bot_name=name,
                    sent=False,
                )
            created = session.evaluate(_fill_expression(name))
            if not isinstance(created, dict):
                # The expression clicks Create before it returns. A non-object
                # result cannot show that the click did not run, so this is
                # not retried.
                return self._finish(
                    request,
                    "uncertain",
                    reason="create_result_malformed",
                    bot_name=name,
                    sent=True,
                )
            if created.get("ok") is not True:
                # The create click was not confirmed. Treat as uncertain when the
                # dialog accepted the click shape but reported failure after.
                status: CreationStatus = (
                    "uncertain"
                    if created.get("reason") == "create-disabled"
                    else "error"
                )
                return self._finish(
                    request,
                    status,
                    reason=str(created.get("reason") or "create_not_confirmed"),
                    bot_name=name,
                    sent=status == "uncertain",
                )
            # From here a create may have started. Failures are uncertain.
            fresh = self._wait_new_bot(session, before_ids, name)
            if fresh is None:
                return self._finish(
                    request,
                    "uncertain",
                    reason="new_bot_not_unique",
                    bot_name=name,
                    sent=True,
                )
            agent_id = fresh["id"]
            selected = session.evaluate(select_expression(agent_id))
            if not isinstance(selected, dict) or selected.get("ok") is not True:
                return self._finish(
                    request,
                    "uncertain",
                    reason="select_failed",
                    agent_id=agent_id,
                    bot_name=name,
                    sent=True,
                )
            refusal = self._wait_preflight(session, agent_id, name, request.request_id)
            if refusal:
                return self._finish(
                    request,
                    "uncertain",
                    reason=refusal,
                    agent_id=agent_id,
                    bot_name=name,
                    sent=True,
                )
            evidence = (
                "Created in the isolated profile by one New Bot dialog submit. "
                f"Request {request.request_id}. Agent {agent_id} named {name} "
                "was the only new roster id. No chat message was submitted."
            )
            local_id = request.local_id or f"grok-bot-{request.source_document_id}"
            try:
                self._registry.register_owned(
                    local_id=local_id,
                    provider="grok",
                    kind=ResourceKind.GROK_BOT,
                    provider_id=agent_id,
                    ownership_evidence=evidence,
                    source_document_id=request.source_document_id,
                )
            except DuplicateResourceError as exc:
                return self._finish(
                    request,
                    "uncertain",
                    reason=f"ownership_conflict:{exc}",
                    agent_id=agent_id,
                    bot_name=name,
                    sent=True,
                )
            return self._finish(
                request,
                "ready",
                reason="created",
                agent_id=agent_id,
                bot_name=name,
                sent=True,
                ownership_evidence=evidence,
            )
        except Exception as exc:  # noqa: BLE001 - create must finish the journal
            return self._finish(
                request,
                "uncertain",
                reason=f"create_exception:{type(exc).__name__}",
                bot_name=name,
                sent=True,
                submission="may_have_submitted",
            )
        finally:
            try:
                session.close()
            except Exception:  # noqa: BLE001
                pass

    def _finish(
        self,
        request: BotCreationRequest,
        status: CreationStatus,
        *,
        reason: str,
        bot_name: str,
        sent: bool,
        agent_id: str = "",
        ownership_evidence: str = "",
        submission: Submission | None = None,
        detail: str = "",
    ) -> BotCreationResult:
        if submission is None:
            submission = "may_have_submitted" if sent else "unestablished"
        result = BotCreationResult(
            status=status,
            request_id=request.request_id,
            agent_id=agent_id,
            bot_name=bot_name,
            reason=reason,
            sent=sent,
            ownership_evidence=ownership_evidence,
            submission=submission,
            detail=detail[:_DETAIL_LIMIT],
        )
        self._journal.finish(result)
        return result

    def _wait_roster(self, session: CdpSession) -> list[dict[str, str]]:
        deadline = time.monotonic() + self._roster_timeout
        rows: list[dict[str, str]] = []
        while True:
            rows = _as_rows(session.evaluate(_ROSTER))
            if rows:
                return rows
            if time.monotonic() >= deadline:
                return rows
            self._sleep(1.0)

    def _wait_new_bot(
        self, session: CdpSession, before_ids: set[str], name: str
    ) -> dict[str, str] | None:
        deadline = time.monotonic() + self._roster_timeout
        while True:
            rows = _as_rows(session.evaluate(_ROSTER))
            after_ids = {row["id"] for row in rows if row["id"]}
            fresh = [
                row
                for row in rows
                if row["id"] not in before_ids and row["name"] == name
            ]
            new_ids = sorted(after_ids - before_ids)
            if len(fresh) == 1 and new_ids == [fresh[0]["id"]]:
                return fresh[0]
            if time.monotonic() >= deadline:
                return None
            self._sleep(1.0)

    def _wait_preflight(
        self, session: CdpSession, agent_id: str, bot_name: str, request_id: str
    ) -> str:
        deadline = time.monotonic() + self._preflight_timeout
        last = "not_checked"
        while True:
            raw = session.evaluate(preflight_expression(agent_id, bot_name, request_id))
            if not isinstance(raw, dict):
                last = "preflight_invalid"
            else:
                refusal = classify_preflight(raw) or ""
                if refusal == "":
                    confirm = session.evaluate(
                        preflight_expression(agent_id, bot_name, request_id)
                    )
                    if isinstance(confirm, dict) and not classify_preflight(confirm):
                        return ""
                    last = (
                        classify_preflight(confirm)
                        if isinstance(confirm, dict)
                        else "preflight_invalid"
                    ) or "preflight_unstable"
                    return last
                last = refusal
                if refusal in {
                    "not_active",
                    "wrong_bot",
                    "unexpected_draft",
                    "prior_user_turns",
                    "prior_test_activity",
                }:
                    return refusal
            if time.monotonic() >= deadline:
                return last or "preflight_timeout"
            self._sleep(1.0)


def _result_from_json(item: dict[str, object]) -> BotCreationResult:
    submission = item.get("submission")
    if submission not in {"unestablished", "not_submitted", "may_have_submitted"}:
        submission = "unestablished"
    return BotCreationResult(
        status=item["status"],  # type: ignore[arg-type]
        request_id=str(item["request_id"]),
        agent_id=str(item.get("agent_id") or ""),
        bot_name=str(item.get("bot_name") or ""),
        reason=str(item.get("reason") or ""),
        sent=item.get("sent") is True,
        replayed=item.get("replayed") is True,
        ownership_evidence=str(item.get("ownership_evidence") or ""),
        submission=submission,  # type: ignore[arg-type]
        detail=str(item.get("detail") or "")[:_DETAIL_LIMIT],
        prior_reason=str(item.get("prior_reason") or ""),
    )


def _open_creation(result: BotCreationResult) -> bool:
    """True for the reservation written before the Desktop session."""

    return (
        result.status == "uncertain"
        and result.reason == "creation_started"
        and result.sent is False
        and result.agent_id == ""
    )


def _same_creation(stored: BotCreationResult, result: BotCreationResult) -> bool:
    """True when two completions describe the same stored outcome."""

    left = stored.to_public_dict()
    right = result.to_public_dict()
    left["replayed"] = False
    right["replayed"] = False
    return left == right


def _same_bot_name(stored: str, proposed: str) -> bool:
    """True when both names normalize to the same non-empty name."""

    stored_name = " ".join(stored.split())
    proposed_name = " ".join(proposed.split())
    return bool(stored_name) and stored_name == proposed_name


def _reconciled_presubmission(existing: BotCreationResult) -> bool:
    return (
        existing.status == "error"
        and existing.reason == "operator_reconciled_presubmission"
        and existing.submission == "not_submitted"
        and existing.sent is False
        and existing.agent_id == ""
    )


def _retryable_presubmission(existing: BotCreationResult) -> bool:
    """True only for a failure this journal explicitly marked unsent.

    ``sent`` and an empty agent id are not the proof. The proof is the
    ``not_submitted`` mark written by the startup handler or by an operator
    reconciliation, together with one of the two reasons that produce it.
    """

    return (
        existing.status == "error"
        and existing.submission == "not_submitted"
        and existing.reason in _RETRYABLE_PRESUBMISSION
        and existing.sent is False
        and existing.agent_id == ""
    )


def _unestablished_reservation(existing: BotCreationResult) -> bool:
    """The reservation write is still the current record.

    This is the ambiguous boundary. It is not evidence that submission did
    not happen, so only an explicit reconcile may move it.
    """

    return (
        existing.status == "uncertain"
        and existing.reason == "creation_started"
        and existing.submission == "unestablished"
        and existing.sent is False
        and existing.agent_id == ""
    )


def _append_history(
    history: list[dict[str, object]], archived: dict[str, object]
) -> list[dict[str, object]]:
    kept = [dict(entry) for entry in history if isinstance(entry, dict)]
    archived = dict(archived)
    archived.pop("history", None)
    kept.append(archived)
    return kept[-_HISTORY_LIMIT:]


def _startup_detail(exc: BaseException) -> str:
    """Stable host code only. Exception text can contain local paths."""

    from transcription_review_agent.grok_desktop.transport import (
        classify_host_failure,
    )

    return classify_host_failure(exc)[:_DETAIL_LIMIT]


def document_bot_name(batch_id: str, document_id: int) -> str:
    return f"VS Archive {batch_id} doc {document_id}"[:72]


def _name_only_dialog(snap: object) -> bool:
    if not isinstance(snap, dict) or snap.get("dialog") is not True:
        return False
    if (
        snap.get("nameOnly") is not True
        or snap.get("checks") != 0
        or snap.get("permissionText") is not False
        or snap.get("inputCount") != 1
        or snap.get("menuCount") != 0
    ):
        return False
    button_codes = snap.get("buttonCodes")
    if not isinstance(button_codes, list) or not button_codes:
        return False
    if isinstance(button_codes[0], int):
        button_codes = [button_codes]
    normalized = sorted(tuple(item) for item in button_codes)
    return normalized == [_CANCEL_CODES, _CREATE_CODES]


def _as_rows(value: object) -> list[dict[str, str]]:
    if isinstance(value, dict) and "rows" in value:
        value = value.get("rows")
    if isinstance(value, dict) and "id" in value:
        value = [value]
    if not isinstance(value, list):
        return []
    rows: list[dict[str, str]] = []
    for item in value:
        if not isinstance(item, dict):
            continue
        rows.append(
            {"id": str(item.get("id") or ""), "name": str(item.get("name") or "")}
        )
    return rows
