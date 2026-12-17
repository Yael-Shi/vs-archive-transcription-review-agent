"""Dispatch stops when graphical containment is not enforced.

The production probe stays closed. A synthetic true result in one test only
shows that the gate is the probe. It does not show Windows input isolation.
No test starts a provider or touches the operator desktop.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from test_codex_desktop import REQUEST, THREAD, Scripted, _read, _request, _send_ok
from test_desktop_dispatch import _Stub, _task
from test_grok_desktop import AGENT, NAME
from transcription_review_agent.codex_desktop.client import CodexDesktopClient
from transcription_review_agent.codex_desktop.execution_boundary import (
    DesktopContainmentBlocked,
    containment_available,
    require_desktop_dispatch_containment,
)
from transcription_review_agent.codex_desktop.journal import AttemptJournal
from transcription_review_agent.codex_desktop.models import CodexRequest
from transcription_review_agent.codex_desktop.pipe import (
    PipeError,
    PowershellCodexTransport,
)
from transcription_review_agent.codex_desktop.thread_create import (
    CodexThreadCreator,
    ThreadCreationJournal,
    ThreadCreationRequest,
    bootstrap_prompt,
)
from transcription_review_agent.grok_desktop.adapter import GrokDesktopAdapter
from transcription_review_agent.grok_desktop.create_bot import (
    BotCreationJournal,
    BotCreationRequest,
    GrokBotCreator,
)
from transcription_review_agent.grok_desktop.models import ExchangeRequest
from transcription_review_agent.grok_desktop.registry import ResourceRegistry
from transcription_review_agent.review.browser_qa_isolation import (
    BrowserQaContext,
    require_isolated_browser_qa,
)
from transcription_review_agent.review.desktop_dispatch import (
    dispatch_challenge_batch,
    dispatch_task,
)
from transcription_review_agent.review.desktop_execution import assess_review_dispatch
from transcription_review_agent.review.reproducible_localization import (
    CodexCliRunner,
    ModelCall,
)

pytestmark = pytest.mark.closed_desktop_containment


class _Dead:
    def __init__(self) -> None:
        self.calls = 0

    def call(
        self, method: str, params: dict[str, object], *, timeout_s: float
    ) -> object:
        del method, params, timeout_s
        self.calls += 1
        raise AssertionError("desktop transport was called")


def _blocked_send(tmp_path: Path, request: CodexRequest) -> DesktopContainmentBlocked:
    transport = _Dead()
    client = CodexDesktopClient(
        transport,  # type: ignore[arg-type]
        AttemptJournal(tmp_path / "attempts.json"),
        sleeper=lambda _seconds: None,
        clock=lambda: 0,
    )
    with pytest.raises(DesktopContainmentBlocked) as raised:
        client.send(request)
    assert raised.value.sent is False
    assert raised.value.retry is False
    assert raised.value.gui_fallback is False
    assert raised.value.to_dict()["status"] == "blocked"
    assert raised.value.to_dict()["reason"] == "desktop_containment_unavailable"
    assert transport.calls == 0
    assert not (tmp_path / "attempts.json").exists()
    return raised.value


def test_false_containment_blocks_provider_dispatch(tmp_path: Path) -> None:
    assert containment_available() is False
    _blocked_send(tmp_path, _request())


def test_unknown_containment_blocks_provider_dispatch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "transcription_review_agent.codex_desktop.execution_boundary"
        ".containment_available",
        lambda: None,
    )
    blocked = _blocked_send(tmp_path, _request())
    assert blocked.state == "unknown"


def test_containment_check_exception_blocks_provider_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken() -> bool:
        raise RuntimeError("probe unavailable")

    monkeypatch.setattr(
        "transcription_review_agent.codex_desktop.execution_boundary"
        ".containment_available",
        broken,
    )
    with pytest.raises(DesktopContainmentBlocked) as raised:
        require_desktop_dispatch_containment()
    assert raised.value.state == "check_failed"
    assert raised.value.retry is False


def test_a_warning_does_not_authorize_dispatch(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    import logging

    monkeypatch.setenv("VS_ARCHIVE_DESKTOP_CONTAINMENT", "1")
    monkeypatch.setenv("CODEX_COMPUTER_USE", "0")
    with caplog.at_level(logging.WARNING):
        logging.getLogger("containment").warning("containment unavailable")
        with pytest.raises(DesktopContainmentBlocked) as raised:
            require_desktop_dispatch_containment()
    assert raised.value.state == "unavailable"
    assert "containment unavailable" in caplog.text


def test_indexed_band_localization_cannot_bypass_the_guard(tmp_path: Path) -> None:
    request_id = (
        "batch-000001.482.indexed-band-localization-experiment.dsp_5c7117c0ef22ae1b.a1"
    )
    _blocked_send(
        tmp_path,
        CodexRequest(
            thread_id=THREAD,
            request_id=request_id,
            message=f"indexed band only\ntransport_request_id: {request_id}\n",
        ),
    )


def test_historical_recovery_localization_cannot_bypass_the_guard(
    tmp_path: Path,
) -> None:
    request_id = (
        "batch-000001.482.indexed-band-localization-experiment.rcv_c3c6a2d8c3472260.a1"
    )
    _blocked_send(
        tmp_path,
        CodexRequest(
            thread_id=THREAD,
            request_id=request_id,
            message=f"recovery subject only\ntransport_request_id: {request_id}\n",
        ),
    )


def test_bootstrap_and_thread_creation_cannot_bypass_the_guard(tmp_path: Path) -> None:
    transport = _Dead()
    creator = CodexThreadCreator(
        transport,  # type: ignore[arg-type]
        ThreadCreationJournal(tmp_path / "create.json"),
    )
    request_id = "create.batch-000001.482.containment"
    with pytest.raises(DesktopContainmentBlocked):
        creator.create(
            ThreadCreationRequest(
                request_id=request_id,
                title="containment gate",
                prompt=bootstrap_prompt(
                    request_id=request_id,
                    batch_id="batch-000001",
                    document_id=482,
                    role="indexed band localization only",
                ),
                source_thread_id=THREAD,
            )
        )
    assert transport.calls == 0
    assert not (tmp_path / "create.json").exists()


def test_direct_pipe_call_cannot_bypass_the_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise AssertionError("powershell was launched")

    monkeypatch.setattr(
        "transcription_review_agent.codex_desktop.pipe.subprocess.run", fake_run
    )
    transport = PowershellCodexTransport()
    for tool in ("send_message_to_thread", "create_thread"):
        with pytest.raises(DesktopContainmentBlocked):
            transport.call("tools/call", {"tool": tool}, timeout_s=1)


def test_read_thread_inspection_does_not_require_containment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_run(
        command: list[str], input: str | None = None, **_kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        if command[0] == "wslpath":
            return subprocess.CompletedProcess(
                command, 0, stdout="C:\\pipe.ps1\n", stderr=""
            )
        assert input is not None
        assert json.loads(input)["action"] == "call"
        return subprocess.CompletedProcess(
            command, 0, stdout='{"ok": false, "error": "inspection stopped"}', stderr=""
        )

    monkeypatch.setattr(
        "transcription_review_agent.codex_desktop.pipe.subprocess.run", fake_run
    )
    with pytest.raises(PipeError, match="inspection stopped"):
        PowershellCodexTransport().call(
            "tools/call", {"tool": "read_thread"}, timeout_s=1
        )


def test_direct_grok_exchange_and_bot_creation_are_blocked(tmp_path: Path) -> None:
    opened: list[str] = []

    def open_session() -> object:
        opened.append("session")
        raise AssertionError("grok session opened")

    adapter = GrokDesktopAdapter(
        registry=ResourceRegistry(tmp_path / "registry.json"),
        diagnostics_dir=tmp_path / "diagnostics",
        open_session=open_session,  # type: ignore[arg-type]
        check_profile=lambda: None,
    )
    with pytest.raises(DesktopContainmentBlocked):
        adapter.exchange(
            ExchangeRequest(
                agent_id=AGENT,
                bot_name=NAME,
                message="request grok-containment-01",
                request_id="grok-containment-01",
            )
        )
    creator = GrokBotCreator(
        open_session=open_session,
        journal=BotCreationJournal(tmp_path / "bots.json"),
        registry=ResourceRegistry(tmp_path / "bots-registry.json"),
    )
    with pytest.raises(DesktopContainmentBlocked):
        creator.create(
            BotCreationRequest(
                request_id="create-grok-containment-01",
                bot_name=NAME,
                source_document_id="482",
            )
        )
    assert opened == []


def test_first_pass_and_challenge_dispatch_stop_without_a_send(tmp_path: Path) -> None:
    task = _task(tmp_path)
    first = _Stub("request_id: {id}\n")
    record = dispatch_task(
        first,
        task,
        preservation_dir=tmp_path / "raw-first",
        validate=lambda _raw, _request: None,
    )
    assert record.outcome == "blocked"
    assert record.reason == "desktop_containment_unavailable:unavailable"
    assert record.installed_path is None
    assert first.sent == 0
    challenge_request = task.request.model_copy(
        update={
            "stage": "challenge",
            "round_index": 1,
            "task_id": task.request.task_id.replace(
                ":first_pass:r0:", ":challenge:r1:"
            ),
            "job_id": task.request.job_id.replace(":first_pass:r0:", ":challenge:r1:"),
        }
    )
    challenge = replace(task, request=challenge_request)
    second = _Stub("request_id: {id}\n")
    records = dispatch_challenge_batch(
        [(second, challenge)],
        preservation_dir=tmp_path / "raw-challenge",
        validate=lambda _raw, _request: None,
    )
    assert [item.outcome for item in records] == ["blocked"]
    assert second.sent == 0
    again = dispatch_task(
        first,
        task,
        preservation_dir=tmp_path / "raw-first",
        validate=lambda _raw, _request: None,
    )
    assert again.outcome == "blocked"
    assert first.sent == 0
    assert list((tmp_path / "raw-first").rglob("*")) == []
    for provider in ("gpt", "grok"):
        for stage in ("first_pass", "challenge"):
            assessment = assess_review_dispatch(provider, stage, automatic=True)
            assert assessment.executable is False


def test_blocked_dispatch_does_not_use_a_gui_or_cli_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("fallback runner was constructed")

    monkeypatch.setattr(
        "transcription_review_agent.review.reproducible_localization.CodexCliRunner",
        forbidden,
    )
    test_first_pass_and_challenge_dispatch_stop_without_a_send(tmp_path)


def test_default_browser_qa_does_not_use_the_operator_browser() -> None:
    with pytest.raises(DesktopContainmentBlocked) as raised:
        require_isolated_browser_qa()
    assert "not_headless" in raised.value.detail
    assert "profile_not_isolated" in raised.value.detail
    operator = BrowserQaContext(
        headless=True,
        isolated_user_data_dir=(r"C:\Users\User\AppData\Local\Google\Chrome\User Data"),
    )
    with pytest.raises(DesktopContainmentBlocked) as operator_block:
        require_isolated_browser_qa(operator)
    assert "profile_not_isolated" in operator_block.value.detail
    attached = BrowserQaContext(
        headless=True,
        isolated_user_data_dir=r"C:\qa\isolated-profile",
        attach_to_existing_browser=True,
        uses_computer_use=True,
        uses_global_input=True,
    )
    with pytest.raises(DesktopContainmentBlocked) as attached_block:
        require_isolated_browser_qa(attached)
    assert "existing_browser" in attached_block.value.detail
    assert "computer_use" in attached_block.value.detail
    require_isolated_browser_qa(
        BrowserQaContext(
            headless=True,
            isolated_user_data_dir=r"C:\qa\isolated-profile",
        )
    )


def test_codex_cli_execution_cannot_bypass_the_guard(tmp_path: Path) -> None:
    runner = CodexCliRunner(
        executable=tmp_path / "codex",
        output_dir=tmp_path / "out",
        timeout_seconds=5,
    )
    with pytest.raises(DesktopContainmentBlocked):
        runner.run(
            ModelCall(
                candidate_id="case-1",
                image_path="page.jpg",
                prompt="locate",
                request_sha256="a" * 64,
                prompt_sha256="b" * 64,
            )
        )
    with pytest.raises(DesktopContainmentBlocked):
        runner.run_staged_image(
            image=tmp_path / "page.jpg",
            prompt="locate",
            cwd=tmp_path,
            last_message=tmp_path / "last.txt",
            schema_path=None,
            codex_home=tmp_path / "home",
        )


def test_synthetic_containment_is_not_windows_isolation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A true probe reaches a scripted transport. That is not desktop isolation."""

    monkeypatch.setattr(
        "transcription_review_agent.codex_desktop.execution_boundary"
        ".dispatch_containment_probe",
        lambda: True,
    )
    transport = Scripted([_send_ok(), _read("CODEX_DESKTOP_IPC_OK")])
    client = CodexDesktopClient(
        transport,
        AttemptJournal(tmp_path / "attempts.json"),
        sleeper=lambda _seconds: None,
        clock=lambda: 0,
    )
    result = client.send(_request())
    assert result.status.value == "success"
    assert transport.calls[0][1]["tool"] == "send_message_to_thread"
    assert containment_available() is False
    assert REQUEST in result.reply or result.reply == "CODEX_DESKTOP_IPC_OK"
