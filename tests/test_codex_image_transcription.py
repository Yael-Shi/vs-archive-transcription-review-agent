"""Mocked Codex execution for one staged original page."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

from test_original_image_stage import TRANSCRIPTION, _png, _stage
from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.review import reproducible_localization as runner_module
from transcription_review_agent.review.codex_image_transcription import (
    execute_codex_image_transcription,
    is_json_schema_document,
    prepare_image_codex_home,
)
from transcription_review_agent.review.errors import (
    ReviewIntegrityError,
    ReviewOutputRejected,
    ReviewPolicyError,
)
from transcription_review_agent.review.first_pass_contract import first_pass_schema_text
from transcription_review_agent.review.provider_output_contract import (
    render_output_example,
)
from transcription_review_agent.review.reproducible_localization import (
    LocalizationRunError,
)

TEXT = "Henriette\n  Duval\t\né"


def _replace_templates(value: object, text: str) -> object:
    if isinstance(value, str):
        if "TEMPLATE" in value:
            return text
        return value
    if isinstance(value, list):
        return [_replace_templates(item, text) for item in value]
    if isinstance(value, dict):
        return {key: _replace_templates(item, text) for key, item in value.items()}
    return value


def _valid_output(stage) -> bytes:
    example = json.loads(render_output_example(stage_request(stage)))
    filled = _replace_templates(example, TEXT)
    return json.dumps(filled, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"


def stage_request(stage):
    from transcription_review_agent.review.models import WorkRequest

    path = stage.codex_execution.work_request_path
    return WorkRequest.model_validate_json(path.read_bytes())


def _home(tmp_path: Path) -> Path:
    return prepare_image_codex_home(tmp_path / "codex-home")


def _install(monkeypatch: pytest.MonkeyPatch, writer):
    seen: dict[str, object] = {"n": 0}

    def fake(argv, *, timeout, cwd, stdin=None, env=None):
        del timeout
        seen["n"] = int(seen["n"]) + 1
        seen["argv"] = list(argv)
        seen["cwd"] = cwd
        seen["stdin"] = stdin
        seen["env"] = env
        output = Path(argv[argv.index("-o") + 1])
        reservation = json.loads(
            (output.parent / "reservation.json").read_text(encoding="utf-8")
        )
        assert reservation["status"] == "reserved"
        code, stdout, stderr = writer(list(argv))
        return subprocess.CompletedProcess(list(argv), code, stdout, stderr)

    monkeypatch.setattr(runner_module, "_run_bounded_process", fake)
    return seen


def test_staged_output_schema_is_not_a_json_schema(tmp_path: Path) -> None:
    stage, _sealed = _stage(tmp_path, _png())
    assert stage.codex_execution is not None
    payload = json.loads(stage.codex_execution.output_schema_path.read_text())
    assert payload == json.loads(first_pass_schema_text())
    assert is_json_schema_document(payload) is False
    assert is_json_schema_document({"type": "object", "properties": {}}) is True


def test_mocked_exec_uses_the_staged_image_prompt_and_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent_home = os.environ.get("CODEX_HOME")
    stage, sealed = _stage(tmp_path, _png())
    assert stage.codex_execution is not None
    raw = _valid_output(stage)

    def writer(argv: list[str]):
        Path(argv[argv.index("-o") + 1]).write_bytes(raw)
        return 0, b'{"model":"mock-model"}\n', b""

    grok_mode = stat.S_IMODE(stage.grok.directory.stat().st_mode)
    stage.grok.directory.chmod(0o000)
    seen = _install(monkeypatch, writer)
    try:
        result = execute_codex_image_transcription(
            stage,
            executable=tmp_path / "codex",
            capture_dir=tmp_path / "capture",
            codex_home=_home(tmp_path),
            timeout_seconds=5,
        )
    finally:
        stage.grok.directory.chmod(grok_mode)
    argv = seen["argv"]
    assert isinstance(argv, list)
    cwd = stage.codex_execution.working_directory.resolve()
    image = stage.codex_execution.image_path.resolve()
    assert seen["cwd"] == cwd
    assert argv[argv.index("-i") + 1] == str(image)
    assert image.read_bytes() == _png()
    assert sha256_bytes(image.read_bytes()) == stage.gpt.sha256 == result.image_sha256
    assert argv[-1] == "-"
    prompt = seen["stdin"]
    assert isinstance(prompt, bytes)
    saved = result.raw_output_path.with_name("last.stdin").read_bytes()
    assert prompt == saved
    staged = (cwd / "prompt.txt").read_bytes()
    assert prompt.startswith(staged)
    assert prompt != b"prompt.txt"
    text = prompt.decode("utf-8")
    request = json.loads((cwd / "work_request.json").read_text(encoding="utf-8"))
    assert request["provider_interface"] == "GPT_WORK"
    assert request["task_id"] == result.task_id
    assert request["job_id"] == f"job:{request['task_id']}"
    assert request["attempt"] == 1
    assert request["batch_id"] == stage.batch_id
    assert request["document_id"] == stage.document_id
    assert request["source_bundle_sha256"] == stage.source_bundle_sha256
    assert request["page_ids"] == ["page_001"]
    for field in (
        "Read these files in this working directory before answering:",
        "work_request.json",
        "output_schema.json",
        "output_example.json",
        f"task_id: {request['task_id']}",
        f"job_id: {request['job_id']}",
        "attempt: 1",
        "provider_interface=GPT_WORK",
        "schema_version: review-provider-output-v1",
        "page_id: page_001",
        "reading_order: 1",
        stage.gpt.sha256,
        "Do not invent letters, words, or punctuation that are not visible.",
    ):
        assert field in text
    reservation = json.loads(
        result.raw_output_path.with_name("reservation.json").read_text(encoding="utf-8")
    )
    assert reservation["prompt_sha256"] == sha256_bytes(prompt)
    assert "--output-schema" not in argv
    assert "--search" not in argv
    assert "--ephemeral" in argv
    assert argv[argv.index("-a") + 1] == "never"
    assert argv.index("-a") < argv.index("exec")
    assert argv[argv.index("-s") + 1] == "read-only"
    child_env = seen["env"]
    assert isinstance(child_env, dict)
    assert child_env is not os.environ
    assert child_env["CODEX_HOME"] == str((tmp_path / "codex-home").resolve())
    assert os.environ.get("CODEX_HOME") == parent_home
    assert str(stage.grok.directory.resolve()) not in text
    assert str(stage.grok.directory.resolve()) not in "\n".join(
        str(item) for item in argv
    )
    assert result.output.pages[0].diplomatic_transcription == TEXT
    assert result.output.pages[0].regions[0].lines[0].text == TEXT
    assert result.raw_output_path.read_bytes() == raw
    assert "é" in result.raw_output_path.read_text(encoding="utf-8")
    assert "\n  Duval\t" in result.output.pages[0].diplomatic_transcription
    joined = text
    for path in cwd.iterdir():
        assert TRANSCRIPTION.encode("utf-8") not in path.read_bytes()
    assert TRANSCRIPTION not in joined
    assert sealed.is_dir()
    with pytest.raises(ReviewPolicyError, match="refusing to rerun"):
        execute_codex_image_transcription(
            stage,
            executable=tmp_path / "codex",
            capture_dir=tmp_path / "capture",
            codex_home=_home(tmp_path),
            timeout_seconds=5,
        )
    assert seen["n"] == 1


def test_invalid_output_is_preserved_without_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = b'{"schema_version":"review-provider-output-v1","pages":[]}\n'

    def writer(argv: list[str]):
        Path(argv[argv.index("-o") + 1]).write_bytes(raw)
        return 0, b'{"model":"mock-model"}\n', b""

    stage, _sealed = _stage(tmp_path, _png())
    seen = _install(monkeypatch, writer)
    with pytest.raises(ReviewOutputRejected, match="missing mandatory fields"):
        execute_codex_image_transcription(
            stage,
            executable=tmp_path / "codex",
            capture_dir=tmp_path / "capture",
            codex_home=_home(tmp_path),
            timeout_seconds=5,
        )
    attempt = next((tmp_path / "capture").rglob("last.txt"))
    assert attempt.read_bytes() == raw
    reservation = json.loads(attempt.with_name("reservation.json").read_text())
    assert reservation["status"] == "invalid_output"
    with pytest.raises(ReviewPolicyError, match="refusing to rerun"):
        execute_codex_image_transcription(
            stage,
            executable=tmp_path / "codex",
            capture_dir=tmp_path / "capture",
            codex_home=_home(tmp_path),
            timeout_seconds=5,
        )
    assert seen["n"] == 1


def test_timeout_failure_and_missing_message_are_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def timeout(argv, *, timeout, cwd, stdin=None, env=None):
        del argv, cwd, stdin, env
        raise subprocess.TimeoutExpired(["codex"], timeout)

    monkeypatch.setattr(runner_module, "_run_bounded_process", timeout)
    stage, _sealed = _stage(tmp_path / "timeout", _png())
    with pytest.raises(LocalizationRunError, match="timed out"):
        execute_codex_image_transcription(
            stage,
            executable=tmp_path / "codex",
            capture_dir=tmp_path / "timeout-capture",
            codex_home=_home(tmp_path),
            timeout_seconds=3,
        )
    reservation = json.loads(
        next((tmp_path / "timeout-capture").rglob("reservation.json")).read_text()
    )
    assert reservation["status"] == "uncertain"
    with pytest.raises(ReviewPolicyError, match="refusing to rerun"):
        execute_codex_image_transcription(
            stage,
            executable=tmp_path / "codex",
            capture_dir=tmp_path / "timeout-capture",
            codex_home=_home(tmp_path),
            timeout_seconds=3,
        )

    def fail(argv, *, timeout, cwd, stdin=None, env=None):
        del timeout, cwd, stdin, env
        output = Path(argv[argv.index("-o") + 1])
        output.write_bytes(b"partial\n")
        return subprocess.CompletedProcess(list(argv), 2, b"", b"sandbox failed\n")

    monkeypatch.setattr(runner_module, "_run_bounded_process", fail)
    failed_stage, _sealed = _stage(tmp_path / "failed", _png())
    with pytest.raises(LocalizationRunError, match="sandbox failed"):
        execute_codex_image_transcription(
            failed_stage,
            executable=tmp_path / "codex",
            capture_dir=tmp_path / "failed-capture",
            codex_home=_home(tmp_path),
            timeout_seconds=3,
        )
    failed = next((tmp_path / "failed-capture").rglob("last.txt"))
    assert failed.read_bytes() == b"partial\n"
    assert json.loads(failed.with_name("reservation.json").read_text())["status"] == (
        "failed"
    )

    def missing(argv, *, timeout, cwd, stdin=None, env=None):
        del argv, timeout, cwd, stdin, env
        return subprocess.CompletedProcess(["codex"], 0, b"", b"")

    monkeypatch.setattr(runner_module, "_run_bounded_process", missing)
    missing_stage, _sealed = _stage(tmp_path / "missing", _png())
    with pytest.raises(LocalizationRunError, match="no final message"):
        execute_codex_image_transcription(
            missing_stage,
            executable=tmp_path / "codex",
            capture_dir=tmp_path / "missing-capture",
            codex_home=_home(tmp_path),
            timeout_seconds=3,
        )
    assert (
        json.loads(
            next((tmp_path / "missing-capture").rglob("reservation.json")).read_text()
        )["status"]
        == "uncertain"
    )


def test_tampered_schema_is_refused_before_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage, _sealed = _stage(tmp_path, _png())
    assert stage.codex_execution is not None
    stage.codex_execution.output_schema_path.write_text(
        '{"type":"object"}\n', encoding="utf-8"
    )
    called = {"n": 0}

    def fake(argv, *, timeout, cwd, stdin=None, env=None):
        del argv, timeout, cwd, stdin, env
        called["n"] += 1
        return subprocess.CompletedProcess(["codex"], 0, b"", b"")

    monkeypatch.setattr(runner_module, "_run_bounded_process", fake)
    with pytest.raises(ReviewIntegrityError, match="first-pass contract"):
        execute_codex_image_transcription(
            stage,
            executable=tmp_path / "codex",
            capture_dir=tmp_path / "capture",
            codex_home=_home(tmp_path),
            timeout_seconds=5,
        )
    assert called["n"] == 0


def test_ancestor_instruction_file_blocks_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stage, _sealed = _stage(tmp_path, _png())
    (tmp_path / "AGENTS.md").write_text("do not use\n", encoding="utf-8")
    called = {"n": 0}

    def fake(argv, *, timeout, cwd, stdin=None, env=None):
        del argv, timeout, cwd, stdin, env
        called["n"] += 1
        return subprocess.CompletedProcess(["codex"], 0, b"", b"")

    monkeypatch.setattr(runner_module, "_run_bounded_process", fake)
    with pytest.raises(ReviewPolicyError, match="instruction file"):
        execute_codex_image_transcription(
            stage,
            executable=tmp_path / "codex",
            capture_dir=tmp_path / "capture",
            codex_home=_home(tmp_path),
            timeout_seconds=5,
        )
    assert called["n"] == 0
    assert not (tmp_path / "capture").exists()
