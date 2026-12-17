"""Challenge recovery stays off the dispatch journal and the controller."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.codex_desktop.execution_boundary import (
    containment_available,
)
from transcription_review_agent.codex_desktop.journal import AttemptJournal
from transcription_review_agent.codex_desktop.models import (
    CodexRequest,
    CodexResult,
    CodexStatus,
)
from transcription_review_agent.review.challenge_recovery import (
    accept_recovered_challenge,
    charly_quote_escape_only,
    preflight_codex_challenge_recovery,
    preflight_grok_challenge_recovery,
    preserve_codex_challenge_recovery,
    preserve_grok_challenge_recovery,
)
from transcription_review_agent.review.document_run import _provider_prompt
from transcription_review_agent.review.errors import (
    ReviewIntegrityError,
    ReviewPolicyError,
)
from transcription_review_agent.review.models import (
    FORBIDDEN_INPUTS,
    ChallengeDecision,
    ChallengeOutput,
    WorkRequest,
)
from transcription_review_agent.review.paths import document_root
from test_review_workflow import (
    BATCH_ID,
    DOCUMENT_ID,
    _controller,
    _deliver_first_pass,
    _page,
)
from transcription_review_agent.review.models import BBox

SHA = "ab6a4d440112c59903074b288e4df2ba2668e2c55c5602a9c1bd7dc0e201ed76"
THREAD = "01a2321a-2831-7a91-a9ef-a3a6178b0f0d"
TURN = "01a2329e-e129-7320-bea9-61ed58771d16"
ENVELOPE = "3ea17c3a0eb5413a82d4c85000139422-envelope"
REQUEST = "batch-000001.482.challenge.r1.gpt.a1"
REASON = "completed desktop turn was not in the last read_thread snapshot"


def _request(provider: str = "gpt") -> WorkRequest:
    task = f"batch-000001:482:challenge:r1:{provider}:a1"
    filename = "challenge_gpt.json" if provider == "gpt" else "challenge_grok.json"
    interface = "GPT_WORK" if provider == "gpt" else "GROK"
    return WorkRequest(
        provider=provider,  # type: ignore[arg-type]
        provider_interface=interface,  # type: ignore[arg-type]
        task_id=task,
        job_id=f"job:{task}",
        batch_id="batch-000001",
        document_id=482,
        stage="challenge",
        round_index=1,
        attempt=1,
        source_bundle_sha256=SHA,
        output_relative_path=f"challenge_round_01/output/{filename}",
        page_ids=["page_001"],
        forbidden_inputs=list(FORBIDDEN_INPUTS),
    )


def _reply(provider: str = "gpt", *, reading: str = "UNRESOLVED") -> bytes:
    request = _request(provider)
    model = ChallengeOutput(
        provider=request.provider,
        provider_interface=request.provider_interface,
        task_id=request.task_id,
        job_id=request.job_id,
        batch_id=request.batch_id,
        document_id=request.document_id,
        attempt=request.attempt,
        source_bundle_sha256=request.source_bundle_sha256,
        round_index=1,
        decisions=[
            ChallengeDecision(
                dispute_id="dsp_aaaaaaaaaaaaaaaa",
                decision=reading,  # type: ignore[arg-type]
                visual_evidence="The crop does not settle the letter.",
                evidence_ref={  # type: ignore[arg-type]
                    "kind": "GROUP",
                    "evidence_id": "grp_aaaaaaaaaaaaaaaa",
                    "page_id": "page_001",
                },
                evidence_assessment="INSUFFICIENT",
            )
        ],
    )
    return model.model_dump_json().encode("utf-8")


def _disputes(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": "review-challenge-input-v3",
                "challenge_contract": "EVIDENCE_BOUND_V1",
                "required_decision_ids": ["dsp_aaaaaaaaaaaaaaaa"],
                "disputes": [
                    {
                        "dispute_id": "dsp_aaaaaaaaaaaaaaaa",
                        "page_id": "page_001",
                        "crop_id": "crop_dsp_aaaaaaaaaaaaaaaa",
                        "group_id": "grp_aaaaaaaaaaaaaaaa",
                        "candidate_x": "alpha",
                        "candidate_y": "beta",
                        "request_visual_evidence": True,
                    }
                ],
                "groups": [
                    {
                        "group_id": "grp_aaaaaaaaaaaaaaaa",
                        "page_id": "page_001",
                        "page_sha256": SHA,
                        "basis": "UNLINKED",
                        "dispute_ids": ["dsp_aaaaaaaaaaaaaaaa"],
                        "crop_id": "crop_dsp_aaaaaaaaaaaaaaaa",
                        "crop_sha256": SHA,
                        "window_kind": "TARGETED",
                        "decisions_independent": True,
                        "evidence_refs": [
                            {
                                "kind": "GROUP",
                                "evidence_id": "grp_aaaaaaaaaaaaaaaa",
                                "page_id": "page_001",
                            },
                            {
                                "kind": "CROP",
                                "evidence_id": "crop_dsp_aaaaaaaaaaaaaaaa",
                                "page_id": "page_001",
                            },
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )


def _attempt(path: Path, request: WorkRequest) -> None:
    path.write_text(
        json.dumps(
            {
                "attempt": request.attempt,
                "batch_id": request.batch_id,
                "document_id": request.document_id,
                "job_id": request.job_id,
                "provider": request.provider,
                "provider_interface": request.provider_interface,
                "request_id": request.task_id.replace(":", "."),
                "round_index": request.round_index,
                "schema_version": "desktop-dispatch-attempt-v1",
                "source_bundle_sha256": request.source_bundle_sha256,
                "stage": request.stage,
                "task_id": request.task_id,
            }
        ),
        encoding="utf-8",
    )


def _journal(path: Path, request_id: str = REQUEST) -> None:
    journal = AttemptJournal(path)
    codex_request = CodexRequest(
        thread_id=THREAD,
        request_id=request_id,
        message=f"challenge {request_id}",
    )
    assert journal.reserve(codex_request) is None
    journal.finish(
        CodexResult(
            status=CodexStatus.TIMEOUT,
            sent=True,
            request_id=request_id,
            thread_id=THREAD,
            dispatch_turn_id=ENVELOPE,
            reason="completion_timeout",
            focus_preserved=True,
        )
    )


def _rollout(path: Path, reply: str, *, thread: str = THREAD, turn: str = TURN) -> None:
    events = [
        {
            "type": "event_msg",
            "payload": {
                "type": "task_started",
                "thread_id": thread,
                "turn_id": turn,
                "turn_attribution": {
                    "turn_id": turn,
                    "turn_trigger": "app_tool_send_message",
                    "parent_turn_id": ENVELOPE,
                },
            },
        },
        {
            "type": "event_msg",
            "payload": {
                "type": "item_completed",
                "thread_id": thread,
                "turn_id": turn,
                "item": {
                    "type": "FunctionCallOutput",
                    "name": "send_message_to_thread",
                    "output": f"<input>request_id: {REQUEST}\n</input>",
                },
            },
        },
        {
            "type": "event_msg",
            "payload": {
                "type": "item_completed",
                "thread_id": thread,
                "turn_id": turn,
                "item": {
                    "type": "AgentMessage",
                    "phase": "final_answer",
                    "content": [{"type": "Text", "text": reply}],
                },
            },
        },
        {
            "type": "event_msg",
            "payload": {
                "type": "task_complete",
                "thread_id": thread,
                "turn_id": turn,
                "last_agent_message": reply,
            },
        },
    ]
    path.write_text(
        "".join(json.dumps(item) + "\n" for item in events), encoding="utf-8"
    )


def _codex_paths(tmp_path: Path) -> dict[str, Path]:
    request = _request()
    disputes = tmp_path / "disputes.json"
    attempt = tmp_path / "attempt.json"
    journal = tmp_path / "journal.json"
    rollout = tmp_path / "rollout.jsonl"
    _disputes(disputes)
    _attempt(attempt, request)
    _journal(journal)
    _rollout(rollout, _reply().decode("utf-8"))
    (tmp_path / "work.json").write_bytes(request.model_dump_json().encode("utf-8"))
    return {
        "disputes": disputes,
        "attempt": attempt,
        "journal": journal,
        "rollout": rollout,
        "work": tmp_path / "work.json",
    }


def test_codex_preflight_writes_nothing_and_preserve_keeps_the_timeout(
    tmp_path: Path,
) -> None:
    paths = _codex_paths(tmp_path)
    request = WorkRequest.model_validate_json(paths["work"].read_text(encoding="utf-8"))
    journal_before = paths["journal"].read_bytes()
    attempt_before = paths["attempt"].read_bytes()
    report = preflight_codex_challenge_recovery(
        journal_path=paths["journal"],
        rollout_path=paths["rollout"],
        work_request=request,
        attempt_path=paths["attempt"],
        disputes_path=paths["disputes"],
        thread_id=THREAD,
        turn_id=TURN,
        dispatch_turn_id=ENVELOPE,
        request_id=REQUEST,
        authorization_reason=REASON,
    )
    assert report["writes"] is False
    assert report["successful_dispatch"] is False
    assert report["journal_status"] == "timeout"
    assert report["turn_id"] == TURN
    assert not (tmp_path / "preservation").exists()
    with pytest.raises(ReviewPolicyError):
        preserve_codex_challenge_recovery(
            authorized=False,
            preservation_dir=tmp_path / "preservation",
            journal_path=paths["journal"],
            rollout_path=paths["rollout"],
            work_request=request,
            attempt_path=paths["attempt"],
            disputes_path=paths["disputes"],
            thread_id=THREAD,
            turn_id=TURN,
            dispatch_turn_id=ENVELOPE,
            request_id=REQUEST,
            authorization_reason=REASON,
        )
    record = preserve_codex_challenge_recovery(
        authorized=True,
        preservation_dir=tmp_path / "preservation",
        journal_path=paths["journal"],
        rollout_path=paths["rollout"],
        work_request=request,
        attempt_path=paths["attempt"],
        disputes_path=paths["disputes"],
        thread_id=THREAD,
        turn_id=TURN,
        dispatch_turn_id=ENVELOPE,
        request_id=REQUEST,
        authorization_reason=REASON,
    )
    again = preserve_codex_challenge_recovery(
        authorized=True,
        preservation_dir=tmp_path / "preservation",
        journal_path=paths["journal"],
        rollout_path=paths["rollout"],
        work_request=request,
        attempt_path=paths["attempt"],
        disputes_path=paths["disputes"],
        thread_id=THREAD,
        turn_id=TURN,
        dispatch_turn_id=ENVELOPE,
        request_id=REQUEST,
        authorization_reason=REASON,
    )
    assert again == record
    record_bytes = record.read_bytes()
    paths["rollout"].write_text(
        paths["rollout"].read_text(encoding="utf-8") + "{}\n", encoding="utf-8"
    )
    repeated = preserve_codex_challenge_recovery(
        authorized=True,
        preservation_dir=tmp_path / "preservation",
        journal_path=paths["journal"],
        rollout_path=paths["rollout"],
        work_request=request,
        attempt_path=paths["attempt"],
        disputes_path=paths["disputes"],
        thread_id=THREAD,
        turn_id=TURN,
        dispatch_turn_id=ENVELOPE,
        request_id=REQUEST,
        authorization_reason=REASON,
    )
    assert repeated.read_bytes() == record_bytes
    stored = json.loads(record.read_text(encoding="utf-8"))
    assert stored["installed"] is False
    assert stored["dispatch_recorded_reply"] is False
    assert stored["recovered_from"] == "completed_desktop_turn"
    assert paths["journal"].read_bytes() == journal_before
    assert paths["attempt"].read_bytes() == attempt_before
    reply_path = record.with_name(f"{REQUEST}.recovered-reply.txt")
    assert sha256_bytes(reply_path.read_bytes()) == stored["reply_sha256"]
    assert (
        json.loads(paths["journal"].read_text(encoding="utf-8"))["attempts"][REQUEST][
            "result"
        ]["status"]
        == "timeout"
    )


def test_codex_recovery_rejects_a_mismatched_turn(tmp_path: Path) -> None:
    paths = _codex_paths(tmp_path)
    request = WorkRequest.model_validate_json(paths["work"].read_text(encoding="utf-8"))
    with pytest.raises(ReviewIntegrityError, match="untouched timeout"):
        preflight_codex_challenge_recovery(
            journal_path=paths["journal"],
            rollout_path=paths["rollout"],
            work_request=request,
            attempt_path=paths["attempt"],
            disputes_path=paths["disputes"],
            thread_id="other-thread",
            turn_id=TURN,
            dispatch_turn_id=ENVELOPE,
            request_id=REQUEST,
            authorization_reason=REASON,
        )
    wrong = tmp_path / "wrong-thread.jsonl"
    _rollout(wrong, _reply().decode("utf-8"), thread="other-thread")
    with pytest.raises(ReviewIntegrityError, match="different thread"):
        preflight_codex_challenge_recovery(
            journal_path=paths["journal"],
            rollout_path=wrong,
            work_request=request,
            attempt_path=paths["attempt"],
            disputes_path=paths["disputes"],
            thread_id=THREAD,
            turn_id=TURN,
            dispatch_turn_id=ENVELOPE,
            request_id=REQUEST,
            authorization_reason=REASON,
        )
    wrong_turn = tmp_path / "wrong.jsonl"
    _rollout(wrong_turn, _reply().decode("utf-8"), turn="turn-other")
    with pytest.raises(ReviewIntegrityError, match="no events"):
        preflight_codex_challenge_recovery(
            journal_path=paths["journal"],
            rollout_path=wrong_turn,
            work_request=request,
            attempt_path=paths["attempt"],
            disputes_path=paths["disputes"],
            thread_id=THREAD,
            turn_id=TURN,
            dispatch_turn_id=ENVELOPE,
            request_id=REQUEST,
            authorization_reason=REASON,
        )


def test_grok_charly_escape_is_exact_and_leaves_the_raw_file(tmp_path: Path) -> None:
    request = _request("grok")
    candidate = _reply("grok").decode("utf-8")
    candidate = candidate.replace(
        "The crop does not settle the letter.",
        'The crop reads \\"Charly\\" and nothing else.',
    )
    original = candidate.replace('\\"Charly\\"', '"Charly"', 1)
    assert not charly_quote_escape_only(original, original.replace("Charly", "Charley"))
    assert charly_quote_escape_only(original, candidate)
    raw = tmp_path / "raw.txt"
    reviewed = tmp_path / "candidate.json"
    raw.write_bytes(original.encode("utf-8"))
    reviewed.write_bytes(candidate.encode("utf-8"))
    disputes = tmp_path / "disputes.json"
    attempt = tmp_path / "attempt.json"
    _disputes(disputes)
    _attempt(attempt, request)
    digest = sha256_bytes(raw.read_bytes())
    before = raw.read_bytes()
    report = preflight_grok_challenge_recovery(
        work_request=request,
        attempt_path=attempt,
        disputes_path=disputes,
        original_path=raw,
        candidate_path=reviewed,
        expected_original_sha256=digest,
        request_id=request.task_id.replace(":", "."),
        authorization_reason="two unescaped quotes around Charly",
    )
    assert report["writes"] is False
    assert report["candidate_is_provider_response"] is False
    assert report["original_sha256"] == digest
    assert report["candidate_sha256"] != digest
    record = preserve_grok_challenge_recovery(
        authorized=True,
        preservation_dir=tmp_path / "preservation",
        work_request=request,
        attempt_path=attempt,
        disputes_path=disputes,
        original_path=raw,
        candidate_path=reviewed,
        expected_original_sha256=digest,
        request_id=request.task_id.replace(":", "."),
        authorization_reason="two unescaped quotes around Charly",
    )
    assert raw.read_bytes() == before
    stored = json.loads(record.read_text(encoding="utf-8"))
    assert stored["repair"] == "charly_interior_quotes"
    assert stored["successful_dispatch"] is False
    again = preserve_grok_challenge_recovery(
        authorized=True,
        preservation_dir=tmp_path / "preservation",
        work_request=request,
        attempt_path=attempt,
        disputes_path=disputes,
        original_path=raw,
        candidate_path=reviewed,
        expected_original_sha256=digest,
        request_id=request.task_id.replace(":", "."),
        authorization_reason="two unescaped quotes around Charly",
    )
    assert again.read_bytes() == record.read_bytes()
    reviewed.write_text(
        candidate.replace("INSUFFICIENT", "SUPPORTS_DECISION"), encoding="utf-8"
    )
    with pytest.raises(ReviewIntegrityError, match="Charly"):
        preserve_grok_challenge_recovery(
            authorized=True,
            preservation_dir=tmp_path / "elsewhere",
            work_request=request,
            attempt_path=attempt,
            disputes_path=disputes,
            original_path=raw,
            candidate_path=reviewed,
            expected_original_sha256=digest,
            request_id=request.task_id.replace(":", "."),
            authorization_reason="two unescaped quotes around Charly",
        )


def test_prompt_wording_does_not_contain_computer_use() -> None:
    text = _provider_prompt(
        "gpt",
        r"C:\pilot\queue\gpt",
        r"C:\pilot\queue\gpt\output\challenge_gpt.json",
    )
    assert r"C:\pilot\queue\gpt\input" in text
    assert "page and crop" in text
    assert containment_available() is False


def test_recovered_intake_is_separate_from_preservation(tmp_path: Path) -> None:
    controller = _controller(tmp_path)
    controller.open_sealed_document(BATCH_ID, DOCUMENT_ID)
    bbox = BBox(x=4, y=4, width=4, height=4)
    _deliver_first_pass(
        controller,
        "gpt",
        [
            _page("page_001", 1, "Ionnes", name="Ionnes", bbox=bbox),
            _page("page_002", 2, "Second page remains."),
        ],
    )
    _deliver_first_pass(
        controller,
        "grok",
        [
            _page("page_001", 1, "Iannes", name="Iannes", bbox=bbox),
            _page("page_002", 2, "Second page remains."),
        ],
    )
    controller.compare(BATCH_ID, DOCUMENT_ID)
    request_path = controller.publish(BATCH_ID, DOCUMENT_ID, "gpt", stage="challenge")
    request = WorkRequest.model_validate_json(request_path.read_text(encoding="utf-8"))
    disputes = json.loads(
        (request_path.parent / "input" / "disputes.json").read_text(encoding="utf-8")
    )
    decisions = []
    for item in disputes["disputes"]:
        decision: dict[str, object] = {
            "dispute_id": item["dispute_id"],
            "decision": "UNRESOLVED",
            "visual_evidence": "The crop does not settle this letter.",
        }
        if disputes.get("challenge_contract") in {
            "EVIDENCE_BOUND_V1",
            "EVIDENCE_BOUND_V2",
        }:
            ref = next(
                group["evidence_refs"][0]
                for group in disputes["groups"]
                if item["dispute_id"] in group["dispute_ids"]
            )
            decision["evidence_ref"] = ref
            decision["evidence_assessment"] = "INSUFFICIENT"
        decisions.append(decision)
    payload = {
        "schema_version": "review-provider-output-v1",
        "provider": request.provider,
        "provider_interface": request.provider_interface,
        "task_id": request.task_id,
        "job_id": request.job_id,
        "batch_id": request.batch_id,
        "document_id": request.document_id,
        "attempt": request.attempt,
        "source_bundle_sha256": request.source_bundle_sha256,
        "stage": "challenge",
        "round_index": request.round_index,
        "decisions": decisions,
    }
    reply = json.dumps(payload)
    attempt = tmp_path / "attempt.json"
    journal = tmp_path / "journal.json"
    rollout = tmp_path / "rollout.jsonl"
    _attempt(attempt, request)
    request_id = request.task_id.replace(":", ".")
    _journal(journal, request_id)
    _rollout(rollout, reply)
    rollout_text = rollout.read_text(encoding="utf-8").replace(REQUEST, request_id)
    rollout.write_text(rollout_text, encoding="utf-8")
    journal_before = journal.read_bytes()
    record = preserve_codex_challenge_recovery(
        authorized=True,
        preservation_dir=tmp_path / "preservation",
        journal_path=journal,
        rollout_path=rollout,
        work_request=request,
        attempt_path=attempt,
        disputes_path=request_path.parent / "input" / "disputes.json",
        thread_id=THREAD,
        turn_id=TURN,
        dispatch_turn_id=ENVELOPE,
        request_id=request_id,
        authorization_reason=REASON,
    )
    output = (
        document_root(controller.reviews_dir, BATCH_ID, DOCUMENT_ID)
        / request.output_relative_path
    )
    assert not output.exists()
    with pytest.raises(ReviewPolicyError):
        accept_recovered_challenge(
            controller,
            authorized=False,
            preservation_dir=tmp_path / "preservation",
            batch_id=BATCH_ID,
            document_id=DOCUMENT_ID,
            provider="gpt",
            request_id=request_id,
        )
    accept_recovered_challenge(
        controller,
        authorized=True,
        preservation_dir=tmp_path / "preservation",
        batch_id=BATCH_ID,
        document_id=DOCUMENT_ID,
        provider="gpt",
        request_id=request_id,
    )
    assert output.read_bytes() == reply.encode("utf-8")
    stored = json.loads(record.read_text(encoding="utf-8"))
    assert stored["installed"] is False
    assert stored["successful_dispatch"] is False
    assert journal.read_bytes() == journal_before
    intake = record.with_name(f"{request_id}.recovery-intake.json")
    assert (
        json.loads(intake.read_text(encoding="utf-8"))["successful_dispatch"] is False
    )
    _state, document = controller._require_document(BATCH_ID, DOCUMENT_ID)
    runtime = next(
        item
        for item in document.challenge_rounds[-1].providers
        if item.provider == "gpt"
    )
    assert runtime.status.value == "SUCCEEDED"
