"""Codex Desktop execution boundary that this integration can actually enforce.

``send_message_to_thread`` is called with ``hostId``, ``prompt``, and
``threadId``. ``create_thread`` accepts ``prompt``, ``target``, and an optional
``title``. Neither tool argument set includes a sandbox mode, a tool allowlist,
or a switch that disables Computer Use.

The thread filesystem profile can limit shell writes to the Codex directory.
Computer Use (``unified-computer-use`` / ``@oai/sky``) is a separate plugin and
is not covered by that profile. It can drive whichever Windows window the model
selects, including an already-open browser or editor. A sentence in the task
prompt does not turn that plugin off. A pipe, a separate thread, a working
directory, or a previous successful task does not turn it off either.

Closing Cursor is not a product control. When this module cannot prove
graphical non-interference, provider dispatch fails closed.
"""

from __future__ import annotations

import fcntl
import json
import os
import secrets
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

SEND_ARGUMENT_KEYS = frozenset({"hostId", "prompt", "threadId"})
MODEL_TURN_TOOLS = frozenset({"create_thread", "send_message_to_thread"})
BLOCK_SCHEMA = "desktop-containment-block-v1"
BLOCK_REASON = "desktop_containment_unavailable"
AUTHORIZATION_SCHEMA = "desktop-supervised-authorization-v1"
STOP_SCHEMA = "desktop-emergency-stop-v1"
RESUME_SCHEMA = "desktop-supervised-resume-v1"
SUPERVISED_WARNING = (
    "Supervised desktop execution is authorized for this process only. "
    "Desktop interference remains possible. Stay at the computer. "
    "This authorization is not graphical containment, and it does not "
    "cancel an active Codex turn."
)


def containment_available() -> bool:
    """False: this pipe client cannot confine Computer Use.

    The return value is the assessed capability of the current integration.
    It does not read an environment variable, a configuration flag, or an
    operator acknowledgement. Those are not enforcement.
    """

    return False


def dispatch_containment_probe() -> object:
    """Value consulted before a desktop provider action.

    Production calls ``containment_available``. A test may replace this
    function with a synthetic state. Replacement is not a live override.
    """

    return containment_available()


class DesktopContainmentBlocked(RuntimeError):
    """A desktop provider action stopped before any interactive call."""

    def __init__(self, state: str, detail: str = "") -> None:
        self.state = state
        self.detail = detail
        self.sent = False
        self.retry = False
        self.gui_fallback = False
        super().__init__(self.human_message())

    @property
    def reason_code(self) -> str:
        return f"{BLOCK_REASON}:{self.state}"

    def human_message(self) -> str:
        extra = f" ({self.detail})" if self.detail else ""
        return (
            "Desktop provider dispatch is blocked because enforceable "
            f"graphical containment is {self.state}{extra}. No provider task "
            "was sent. No GUI fallback will run. This failure is not retried."
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": BLOCK_SCHEMA,
            "status": "blocked",
            "sent": False,
            "reason": BLOCK_REASON,
            "containment_state": self.state,
            "detail": self.detail,
            "retry": False,
            "gui_fallback": False,
        }


def require_desktop_dispatch_containment() -> None:
    """Raise unless graphical non-interference is affirmatively established.

    False, a non-boolean, and a probe exception are all unsafe. A warning is
    not a successful check.
    """

    try:
        value = dispatch_containment_probe()
    except DesktopContainmentBlocked:
        raise
    except Exception as exc:
        raise DesktopContainmentBlocked("check_failed", type(exc).__name__) from exc
    if value is True:
        return
    if value is False:
        raise DesktopContainmentBlocked("unavailable")
    raise DesktopContainmentBlocked("unknown", type(value).__name__)


class OperatorStopped(DesktopContainmentBlocked):
    """Further dispatch is paused. An active Codex turn is not cancelled."""

    def __init__(self, detail: str = "") -> None:
        super().__init__("operator_stopped", detail)

    @property
    def reason_code(self) -> str:
        return "operator_stopped"

    def human_message(self) -> str:
        extra = f" ({self.detail})" if self.detail else ""
        return (
            "Desktop dispatch is paused by the operator"
            f"{extra}. No further provider task will be sent, and this "
            "pause is not retried. An active Codex turn is not cancelled."
        )


@dataclass(frozen=True, slots=True)
class SupervisedAuthorization:
    """One live owner for one run directory. Not a containment proof.

    Ownership is the non-blocking flock on ``supervised-owner.lock`` plus the
    secret token in memory. The recorded pid is this process's own pid; it is
    not a liveness check, and a reused pid cannot adopt the run. An
    authorization file by itself does not authorize a process.
    """

    run_id: str
    pid: int
    token: str
    run_dir: Path


_ACTIVE: SupervisedAuthorization | None = None
_OWNER_FD: int | None = None


def _authorization_path(run_dir: Path) -> Path:
    return run_dir / "supervised-authorization.json"


def _stop_path(run_dir: Path) -> Path:
    return run_dir / "emergency-stop.json"


def _resume_path(run_dir: Path) -> Path:
    return run_dir / "supervised-resume.json"


def emergency_stop_active(run_dir: Path) -> bool:
    """True when a durable stop file is present. Restart does not clear it."""

    return _stop_path(run_dir).is_file()


def begin_supervised_run(run_dir: Path, run_id: str) -> SupervisedAuthorization:
    """Authorize this process for one run. A stop file refuses the start.

    A second process does not replace an owner that still holds the lock.
    A free lock means the previous owner has exited; the new start writes a
    new token and does not adopt the old file. Emergency stop is a different
    file, so it can be recorded while this process is inside a provider turn.

    The owner lock is acquired without waiting. Publication then uses the
    stop/resume lock: the stop check and the authorization write are one
    critical section. A stop or resume that changes that generation cannot
    leave this start's token active.
    """

    if not run_id.strip():
        raise DesktopContainmentBlocked("unknown", "supervised run id is empty")
    if emergency_stop_active(run_dir):
        raise OperatorStopped("emergency stop is set; resume is required")
    run_dir.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        run_dir / "supervised-owner.lock",
        os.O_CREAT | os.O_RDWR | os.O_CLOEXEC,
        0o644,
    )
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(descriptor)
        raise DesktopContainmentBlocked(
            "unavailable", "supervised run is already owned by another process"
        ) from None
    try:
        with _stop_transition(run_dir):
            if emergency_stop_active(run_dir):
                raise OperatorStopped("emergency stop is set; resume is required")
            epoch = _control_epoch(run_dir)
            authorization = SupervisedAuthorization(
                run_id=run_id.strip(),
                pid=os.getpid(),
                token=secrets.token_hex(16),
                run_dir=run_dir,
            )
            _write_json(
                _authorization_path(run_dir),
                {
                    "schema_version": AUTHORIZATION_SCHEMA,
                    "run_id": authorization.run_id,
                    "pid": authorization.pid,
                    "token": authorization.token,
                    "ownership": "process_lock",
                    "control_epoch": epoch,
                },
            )
            if emergency_stop_active(run_dir) or _control_epoch(run_dir) != epoch:
                _authorization_path(run_dir).unlink(missing_ok=True)
                raise OperatorStopped(
                    "supervised start was invalidated by a stop or resume"
                )
    except Exception:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)
        raise
    global _ACTIVE, _OWNER_FD
    if _OWNER_FD is not None and _OWNER_FD != descriptor:
        fcntl.flock(_OWNER_FD, fcntl.LOCK_UN)
        os.close(_OWNER_FD)
    _OWNER_FD = descriptor
    _ACTIVE = authorization
    print(SUPERVISED_WARNING, file=sys.stderr)
    return authorization


def release_supervised_process_state() -> None:
    """Drop this process's authorization and owner lock. Stop files stay."""

    global _ACTIVE, _OWNER_FD
    _ACTIVE = None
    descriptor = _OWNER_FD
    _OWNER_FD = None
    if descriptor is not None:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def write_emergency_stop(run_dir: Path, reason: str) -> None:
    """Persist a pause. This does not send a Codex cancel, because none exists.

    The control lock covers only this write. It is not the supervised owner
    lock and it is not held across a provider turn, so a stop can be recorded
    while a send is still blocked in the provider.
    """

    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": STOP_SCHEMA,
        "reason": reason,
        "stop_id": secrets.token_hex(16),
        "codex_turn_cancelled": False,
        "retry": False,
        "gui_fallback": False,
    }
    with _stop_transition(run_dir):
        _write_json(_stop_path(run_dir), payload)


def resume_supervised_run(run_dir: Path, run_id: str, *, confirm: bool) -> None:
    """Clear the observed stop after an explicit confirmation. Does not start work.

    A stop published after this resume has chosen its stop id is left in
    place, and only an authorization from that older generation is removed.
    A start published after this stop was already cleared is left in place.
    A fresh supervised authorization is required after the stop that remains
    has been resumed.
    """

    if not confirm:
        raise OperatorStopped("resume was not confirmed")
    if not run_id.strip():
        raise DesktopContainmentBlocked("unknown", "supervised run id is empty")
    with _stop_transition(run_dir):
        authorized = _stop_token(run_dir)
        if authorized is None:
            raise DesktopContainmentBlocked("unknown", "no emergency stop is set")
        epoch_at_stop = _control_epoch(run_dir)
    _resume_observed_stop(run_dir, authorized)
    with _stop_transition(run_dir):
        current = _stop_token(run_dir)
        if current == authorized:
            # Invalidate the stopped run before clearing its stop. A crash
            # in between leaves the run stopped. A newer authorization is
            # not visible here: publication also holds this lock.
            epoch = _control_epoch(run_dir) + 1
            authorization = _authorization_path(run_dir)
            if authorization.exists():
                authorization.unlink()
            _write_json(
                _resume_path(run_dir),
                {
                    "schema_version": RESUME_SCHEMA,
                    "run_id": run_id.strip(),
                    "confirmed": True,
                    "dispatches": False,
                    "control_epoch": epoch,
                },
            )
            _stop_path(run_dir).unlink(missing_ok=True)
            cleared = True
        elif current is None:
            # Another resume already cleared this stop. Do not delete an
            # authorization published by a later start.
            cleared = False
        else:
            # A newer stop is kept. Drop only a token from this generation
            # or older. A start that followed a completed resume has a newer
            # generation and must keep its authorization.
            published = _authorization_epoch(run_dir)
            if published is not None and published <= epoch_at_stop:
                _authorization_path(run_dir).unlink(missing_ok=True)
            cleared = False
    if cleared:
        release_supervised_process_state()
        return
    if current is None:
        return
    raise OperatorStopped("a newer emergency stop is set")


def _resume_observed_stop(run_dir: Path, stop_id: str) -> None:
    """The stop id resume may clear. The control lock is not held.

    A concurrent ``write_emergency_stop`` can publish a newer stop here.
    The following critical section clears only ``stop_id``.
    """

    del run_dir, stop_id


def _stop_token(run_dir: Path) -> str | None:
    """Identity of the current stop file, or None when it is absent.

    Each ``write_emergency_stop`` publishes a new ``stop_id``. A historical
    file without one is identified by its exact text so a newer file is not
    treated as the same stop.
    """

    path = _stop_path(run_dir)
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8")
        payload = json.loads(text)
    except (OSError, json.JSONDecodeError, UnicodeError) as exc:
        raise DesktopContainmentBlocked(
            "unknown", "emergency stop is unreadable"
        ) from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != STOP_SCHEMA:
        raise DesktopContainmentBlocked("unknown", "emergency stop is invalid")
    stop_id = payload.get("stop_id")
    if isinstance(stop_id, str) and stop_id.strip():
        return stop_id
    return "legacy:" + text


def _authorization_epoch(run_dir: Path) -> int | None:
    """Generation stored on the current authorization, if the file is readable."""

    path = _authorization_path(run_dir)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        return None
    if not isinstance(payload, dict):
        return None
    epoch = payload.get("control_epoch")
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        return None
    return epoch


def _control_epoch(run_dir: Path) -> int:
    """Resume generation currently in effect. Absent history is generation 0."""

    path = _resume_path(run_dir)
    if not path.is_file():
        return 0
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError) as exc:
        raise DesktopContainmentBlocked(
            "unknown", "supervised resume record is unreadable"
        ) from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != RESUME_SCHEMA:
        raise DesktopContainmentBlocked(
            "unknown", "supervised resume record is invalid"
        )
    epoch = payload.get("control_epoch", 0)
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise DesktopContainmentBlocked(
            "unknown", "supervised resume record is invalid"
        )
    return epoch


@contextmanager
def _stop_transition(run_dir: Path) -> Iterator[None]:
    """Serialize stop and resume mutations. Released on every exit.

    This is not the supervised owner lock. Emergency stop does not acquire
    that lock, and neither transition is held across ``sender.send``.
    """

    run_dir.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        run_dir / "emergency-stop.lock",
        os.O_CREAT | os.O_RDWR | os.O_CLOEXEC,
        0o644,
    )
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def active_run_dir() -> Path | None:
    """Run directory for this process, including while a stop file is set."""

    authorization = _ACTIVE
    if authorization is None or authorization.pid != os.getpid():
        return None
    return authorization.run_dir


def supervised_authorization_active() -> bool:
    """True only for the process that started this run, and only while unpaused."""

    try:
        _current_authorization()
    except (DesktopContainmentBlocked, OperatorStopped):
        return False
    return _ACTIVE is not None


def require_provider_execution() -> None:
    """Allow one supervised process, or real containment. Nothing else.

    A supervised authorization is not containment. Unattended execution still
    uses ``require_desktop_dispatch_containment``.
    """

    if _ACTIVE is None:
        require_desktop_dispatch_containment()
        return
    _current_authorization()


def _current_authorization() -> SupervisedAuthorization:
    authorization = _ACTIVE
    if authorization is None or authorization.pid != os.getpid():
        raise DesktopContainmentBlocked("unknown", "supervised authorization mismatch")
    if emergency_stop_active(authorization.run_dir):
        raise OperatorStopped(authorization.run_id)
    path = _authorization_path(authorization.run_dir)
    if not path.is_file():
        raise DesktopContainmentBlocked("unknown", "supervised authorization mismatch")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DesktopContainmentBlocked(
            "unknown", "supervised authorization mismatch"
        ) from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != AUTHORIZATION_SCHEMA
        or payload.get("run_id") != authorization.run_id
        or payload.get("pid") != authorization.pid
        or payload.get("token") != authorization.token
        or payload.get("control_epoch") != _control_epoch(authorization.run_dir)
    ):
        raise DesktopContainmentBlocked("unknown", "supervised authorization mismatch")
    return authorization


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(temporary, path)


def pipe_call_starts_model_turn(method: str, params: dict[str, object]) -> bool:
    """True when an app-tools call would start a Codex model turn."""

    if method != "tools/call":
        return False
    tool = params.get("tool")
    return isinstance(tool, str) and tool in MODEL_TURN_TOOLS
