"""Challenge continuation keeps a prompt bound to its dispatch attempt.

No test sends a message or starts a desktop application. Fixture files stand
in for provider output.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.review.desktop_dispatch import (
    ATTEMPT_SCHEMA,
    codex_dispatch_message,
    transport_request_id,
)
from transcription_review_agent.review.errors import ReviewIntegrityError
from transcription_review_agent.review.models import WorkRequest
from transcription_review_agent.review.paths import document_root
from test_document_run import (
    _advance,
    _challenge_file,
    _controller,
    _queue_document,
    _write_first_pass,
)
from test_review_workflow import BATCH_ID, DOCUMENT_ID

CURRENT_OPENING = (
    "Read the sealed files at the absolute paths below with the Codex "
    "thread's own file tools. The page and crop images are the evidence. "
    "Do not launch or control any other application.\n"
)
HISTORICAL_OPENING = (
    "Use Codex Desktop in the existing transcription-prj environment. "
    "Open this task by the absolute paths below.\n"
)
RECORDED_FILE_SENTENCE = "Open files by absolute path from there only.\n"
CURRENT_FILE_SENTENCE = "Read files by absolute path from there only.\n"


def _published(tmp_path: Path):
    controller = _controller(tmp_path)
    raw = _write_first_pass(tmp_path, controller)
    first = _advance(tmp_path, controller)
    assert first.stopped_at == "waiting_for_challenge"
    root = (
        _queue_document(tmp_path).parent / f"document_{DOCUMENT_ID}_challenge_round_01"
    )
    return controller, raw, root


def _windows_task(prompt: str, provider: str) -> str:
    needle = f"\\instructions_{provider}.txt"
    line = next(line for line in prompt.splitlines() if needle in line)
    start = line.index("Read ") + len("Read ")
    return line[start:].split(needle, 1)[0]


def _replace_opening(prompt: str, opening: str) -> str:
    return opening + prompt.split("\n", 1)[1]


def _write_attempt(
    tmp_path: Path,
    task: Path,
    prompt: str,
    *,
    sentence: str,
    document_id: int | None = None,
) -> Path:
    request = WorkRequest.model_validate_json(
        (task / "work_request.json").read_text(encoding="utf-8")
    )
    message = codex_dispatch_message(
        prompt=prompt,
        request=request,
        windows_task_dir=_windows_task(prompt, request.provider),
        request_id=transport_request_id(request.task_id),
        file_access_sentence=sentence,
    )
    body: dict[str, object] = {
        "attempt": request.attempt,
        "batch_id": request.batch_id,
        "document_id": request.document_id if document_id is None else document_id,
        "job_id": request.job_id,
        "mechanism": "codex_app_tools_pipe",
        "message_sha256": sha256_bytes(message.encode("utf-8")),
        "provider": request.provider,
        "provider_interface": request.provider_interface,
        "request_id": transport_request_id(request.task_id),
        "round_index": request.round_index,
        "schema_version": ATTEMPT_SCHEMA,
        "source_bundle_sha256": request.source_bundle_sha256,
        "stage": request.stage,
        "task_id": request.task_id,
    }
    path = (
        tmp_path
        / "raw"
        / "dispatch"
        / "challenge_round_01"
        / request.provider
        / f"{body['request_id']}.attempt.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def test_new_challenge_uses_the_current_prompt_and_repeat_keeps_it(
    tmp_path: Path,
) -> None:
    controller, raw, root = _published(tmp_path)
    gpt = (root / "gpt" / "prompt.txt").read_text(encoding="utf-8")
    grok = (root / "grok" / "prompt.txt").read_bytes()
    assert gpt.startswith(CURRENT_OPENING)
    assert b"Ask every time" in grok
    assert b"working directory" in grok
    repeated = _advance(tmp_path, controller)
    assert repeated.stopped_at == "waiting_for_challenge"
    assert (root / "gpt" / "prompt.txt").read_text(encoding="utf-8") == gpt
    assert (root / "grok" / "prompt.txt").read_bytes() == grok
    document = _queue_document(tmp_path)
    for provider, payload in raw.items():
        assert (
            document / provider / "output" / f"transcription_{provider}.json"
        ).read_bytes() == payload


def test_historical_gpt_prompt_remains_and_results_stay_byte_identical(
    tmp_path: Path,
) -> None:
    controller, raw, root = _published(tmp_path)
    gpt_path = root / "gpt" / "prompt.txt"
    grok_path = root / "grok" / "prompt.txt"
    historical = _replace_opening(
        gpt_path.read_text(encoding="utf-8"), HISTORICAL_OPENING
    )
    gpt_path.write_text(historical, encoding="utf-8")
    grok_bytes = grok_path.read_bytes()
    _write_attempt(tmp_path, root / "gpt", historical, sentence=RECORDED_FILE_SENTENCE)

    continued = _advance(tmp_path, controller)
    assert continued.stopped_at == "waiting_for_challenge"
    assert gpt_path.read_text(encoding="utf-8") == historical
    assert grok_path.read_bytes() == grok_bytes
    again = _advance(tmp_path, controller)
    assert again.ledger_sequence == continued.ledger_sequence
    assert gpt_path.read_bytes() == historical.encode("utf-8")
    assert grok_path.read_bytes() == grok_bytes

    gpt_output = _challenge_file(root / "gpt", "CANDIDATE_X")
    grok_output = _challenge_file(root / "grok", "CANDIDATE_Y")
    (root / "gpt" / "output" / "challenge_gpt.json").write_bytes(gpt_output)
    (root / "grok" / "output" / "challenge_grok.json").write_bytes(grok_output)
    collected = _advance(tmp_path, controller)
    assert collected.stopped_at == "waiting_for_human"
    review = document_root(controller.reviews_dir, BATCH_ID, DOCUMENT_ID)
    assert (
        review / "challenge_round_01" / "output" / "challenge_gpt.json"
    ).read_bytes() == gpt_output
    assert (
        review / "challenge_round_01" / "output" / "challenge_grok.json"
    ).read_bytes() == grok_output
    held = _advance(tmp_path, controller)
    assert held.ledger_sequence == collected.ledger_sequence
    assert (root / "gpt" / "output" / "challenge_gpt.json").read_bytes() == gpt_output
    assert (
        root / "grok" / "output" / "challenge_grok.json"
    ).read_bytes() == grok_output
    assert (
        review / "challenge_round_01" / "output" / "challenge_gpt.json"
    ).read_bytes() == gpt_output
    assert (
        review / "challenge_round_01" / "output" / "challenge_grok.json"
    ).read_bytes() == grok_output
    assert gpt_path.read_bytes() == historical.encode("utf-8")
    assert grok_path.read_bytes() == grok_bytes
    document = _queue_document(tmp_path)
    for provider, payload in raw.items():
        assert (
            document / provider / "output" / f"transcription_{provider}.json"
        ).read_bytes() == payload


def test_current_dispatch_sentence_also_binds_a_published_prompt(
    tmp_path: Path,
) -> None:
    controller, _raw, root = _published(tmp_path)
    path = root / "gpt" / "prompt.txt"
    published = _replace_opening(
        path.read_text(encoding="utf-8"),
        "Read only the sealed files already named below.\n",
    )
    path.write_text(published, encoding="utf-8")
    _write_attempt(tmp_path, root / "gpt", published, sentence=CURRENT_FILE_SENTENCE)
    _advance(tmp_path, controller)
    assert path.read_text(encoding="utf-8") == published


def test_unbound_prompt_changes_are_rejected(tmp_path: Path) -> None:
    controller, _raw, root = _published(tmp_path)
    path = root / "gpt" / "prompt.txt"
    historical = _replace_opening(path.read_text(encoding="utf-8"), HISTORICAL_OPENING)
    path.write_text(historical, encoding="utf-8")
    attempt_path = _write_attempt(
        tmp_path, root / "gpt", historical, sentence=RECORDED_FILE_SENTENCE
    )
    original_attempt = attempt_path.read_bytes()

    corrupted = bytearray(historical.encode("utf-8"))
    corrupted[corrupted.index(b"visual")] = ord("V")
    path.write_bytes(bytes(corrupted))
    with pytest.raises(ReviewIntegrityError, match="refusing to change"):
        _advance(tmp_path, controller)
    assert path.read_bytes() == bytes(corrupted)

    path.write_text(historical, encoding="utf-8")
    attempt = json.loads(original_attempt)
    attempt["document_id"] = 999
    attempt_path.write_text(
        json.dumps(attempt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with pytest.raises(ReviewIntegrityError, match="refusing to change"):
        _advance(tmp_path, controller)
    assert path.read_text(encoding="utf-8") == historical
    attempt_path.write_bytes(original_attempt)

    unrelated = historical.replace(
        "This is a visual challenge", "This is an unrelated instruction", 1
    )
    path.write_text(unrelated, encoding="utf-8")
    with pytest.raises(ReviewIntegrityError, match="refusing to change"):
        _advance(tmp_path, controller)
    assert path.read_text(encoding="utf-8") == unrelated

    path.write_text(historical, encoding="utf-8")
    message = codex_dispatch_message(
        prompt=historical,
        request=WorkRequest.model_validate_json(
            (root / "gpt" / "work_request.json").read_text(encoding="utf-8")
        ),
        windows_task_dir=_windows_task(historical, "gpt"),
        request_id=transport_request_id(
            WorkRequest.model_validate_json(
                (root / "gpt" / "work_request.json").read_text(encoding="utf-8")
            ).task_id
        ),
        file_access_sentence="Inspect files by absolute path from there only.\n",
    )
    forged = json.loads(original_attempt)
    forged["message_sha256"] = sha256_bytes(message.encode("utf-8"))
    attempt_path.write_text(
        json.dumps(forged, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with pytest.raises(ReviewIntegrityError, match="refusing to change"):
        _advance(tmp_path, controller)
    assert path.read_text(encoding="utf-8") == historical


def test_missing_attempt_and_missing_prompt_are_rejected(tmp_path: Path) -> None:
    controller, _raw, root = _published(tmp_path)
    path = root / "gpt" / "prompt.txt"
    historical = _replace_opening(path.read_text(encoding="utf-8"), HISTORICAL_OPENING)
    path.write_text(historical, encoding="utf-8")
    with pytest.raises(ReviewIntegrityError, match="refusing to change"):
        _advance(tmp_path, controller)
    assert path.read_text(encoding="utf-8") == historical

    _write_attempt(tmp_path, root / "gpt", historical, sentence=RECORDED_FILE_SENTENCE)
    path.unlink()
    with pytest.raises(ReviewIntegrityError, match="cannot be regenerated"):
        _advance(tmp_path, controller)
    assert not path.exists()


def test_changed_grok_prompt_is_rejected_and_unchanged_grok_is_kept(
    tmp_path: Path,
) -> None:
    controller, _raw, root = _published(tmp_path)
    gpt_path = root / "gpt" / "prompt.txt"
    grok_path = root / "grok" / "prompt.txt"
    historical = _replace_opening(
        gpt_path.read_text(encoding="utf-8"), HISTORICAL_OPENING
    )
    gpt_path.write_text(historical, encoding="utf-8")
    _write_attempt(tmp_path, root / "gpt", historical, sentence=RECORDED_FILE_SENTENCE)
    grok_text = grok_path.read_text(encoding="utf-8")
    changed = grok_text.replace("Ask every time", "Ask never", 1)
    grok_path.write_text(changed, encoding="utf-8")
    request = WorkRequest.model_validate_json(
        (root / "grok" / "work_request.json").read_text(encoding="utf-8")
    )
    body: dict[str, object] = {
        "attempt": request.attempt,
        "batch_id": request.batch_id,
        "document_id": request.document_id,
        "job_id": request.job_id,
        "mechanism": "grok_composer_file_input",
        "message_sha256": "0" * 64,
        "provider": request.provider,
        "provider_interface": request.provider_interface,
        "request_id": transport_request_id(request.task_id),
        "round_index": request.round_index,
        "schema_version": ATTEMPT_SCHEMA,
        "source_bundle_sha256": request.source_bundle_sha256,
        "stage": request.stage,
        "task_id": request.task_id,
    }
    attempt = (
        tmp_path
        / "raw"
        / "dispatch"
        / "challenge_round_01"
        / "grok"
        / f"{body['request_id']}.attempt.json"
    )
    attempt.parent.mkdir(parents=True, exist_ok=True)
    attempt.write_text(
        json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with pytest.raises(ReviewIntegrityError, match="refusing to change"):
        _advance(tmp_path, controller)
    assert grok_path.read_text(encoding="utf-8") == changed
    assert gpt_path.read_text(encoding="utf-8") == historical

    grok_path.write_text(grok_text, encoding="utf-8")
    _advance(tmp_path, controller)
    assert grok_path.read_text(encoding="utf-8") == grok_text
    assert gpt_path.read_text(encoding="utf-8") == historical


def test_prompt_symlink_is_rejected(tmp_path: Path) -> None:
    controller, _raw, root = _published(tmp_path)
    path = root / "gpt" / "prompt.txt"
    held = tmp_path / "held-prompt.txt"
    held.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(held)
    with pytest.raises(ReviewIntegrityError, match="symlink"):
        _advance(tmp_path, controller)
    assert path.is_symlink()
