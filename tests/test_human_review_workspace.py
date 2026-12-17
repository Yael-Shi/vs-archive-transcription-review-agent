"""Phase 4 workspace: Hebrew cases, ledger saves, and the loopback helper."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import http.client

import pytest
from pydantic import ValidationError

from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.review.errors import ReviewUsageError
from transcription_review_agent.review.human_review_host import (
    LIVE_PILOT,
    assert_not_live,
    build_server,
)
from transcription_review_agent.review.human_review_workspace import (
    explain_case,
    ordered_cases,
    render_workspace_html,
)
from transcription_review_agent.review.human_verification import (
    HumanVerificationSession,
    human_ledger_path,
)
from transcription_review_agent.review.models import (
    ChallengeDecision,
    ComparisonFile,
    Dispute,
    DisputeCategory,
    EvidenceReference,
    PartialAgreementSpan,
    ProviderStatus,
    ReconciledDecision,
)
from transcription_review_agent.review.paths import controller_dir, document_root
from transcription_review_agent.review.runtime import (
    ChallengeRoundState,
    DocumentReviewState,
    PageAsset,
    ProviderRuntime,
    ReviewBatchState,
)

BATCH = "batch-000001"
DOCUMENT_ID = 7
CANARD_X = "ci-joints dans un Canard enchaîné à l'adresse"
CANARD_Y = "ci-jointes dans un canard enchaîné à l'adresse"
CANARD_THIRD = "ci-joints dans un canard enchaîné à l'adresse"
PAGE_BYTES = b"\xff\xd8phase4-page"


def _digest(seed: int) -> str:
    return f"{seed:064x}"


def _dispute(
    dispute_id: str,
    gpt_text: str,
    grok_text: str,
    *,
    category: DisputeCategory = DisputeCategory.WORDING,
    substantive: bool = True,
) -> Dispute:
    return Dispute(
        dispute_id=dispute_id,
        category=category,
        page_id="page_001",
        gpt_text=gpt_text,
        grok_text=grok_text,
        substantive=substantive,
    )


def _decision(
    dispute_id: str,
    gpt_text: str,
    grok_text: str,
    *,
    result_class: str | None = "UNRESOLVED",
    decision: str = "UNRESOLVED",
    selected: str | None = None,
    gpt_third: str | None = None,
    grok_third: str | None = None,
    basis: str | None = "PROVIDER_DISAGREEMENT",
    gpt_decision: str = "CANDIDATE_X",
    grok_decision: str = "CANDIDATE_Y",
    partial: list[PartialAgreementSpan] | None = None,
    gpt_assessment: str | None = None,
    grok_assessment: str | None = None,
    gpt_evidence: str = "gpt saw the line",
    grok_evidence: str = "grok saw the line",
) -> ReconciledDecision:
    ref = None
    if partial is not None or gpt_assessment is not None:
        ref = EvidenceReference(
            kind="GROUP", evidence_id="grp_test", page_id="page_001"
        )
    return ReconciledDecision(
        dispute_id=dispute_id,
        decision=decision,  # type: ignore[arg-type]
        agreed=result_class == "AUTOMATICALLY_SUPPORTED",
        result_class=result_class,  # type: ignore[arg-type]
        basis=basis,  # type: ignore[arg-type]
        selected_reading=selected,
        candidate_x_text=gpt_text,
        candidate_y_text=grok_text,
        gpt_third_reading=gpt_third,
        grok_third_reading=grok_third,
        gpt_decision=gpt_decision,  # type: ignore[arg-type]
        grok_decision=grok_decision,  # type: ignore[arg-type]
        gpt_visual_evidence=gpt_evidence,
        grok_visual_evidence=grok_evidence,
        gpt_evidence_ref=ref,
        grok_evidence_ref=ref,
        gpt_evidence_assessment=gpt_assessment,  # type: ignore[arg-type]
        grok_evidence_assessment=grok_assessment,  # type: ignore[arg-type]
        partial_agreements=partial,
    )


def _canard_partials() -> list[PartialAgreementSpan]:
    ref = EvidenceReference(kind="GROUP", evidence_id="grp_test", page_id="page_001")
    shared = dict(
        dispute_id="dsp_canard",
        gpt_decision="CANDIDATE_X",
        grok_decision="THIRD_READING",
        gpt_evidence_ref=ref,
        grok_evidence_ref=ref,
        gpt_evidence_assessment="SUPPORTS_DECISION",
        grok_evidence_assessment="SUPPORTS_DECISION",
    )
    return [
        PartialAgreementSpan(
            role="ADOPTED",
            gpt_start=0,
            gpt_end=18,
            grok_start=0,
            grok_end=18,
            gpt_text="ci-joints dans un ",
            grok_text="ci-joints dans un ",
            **shared,  # type: ignore[arg-type]
        ),
        PartialAgreementSpan(
            role="UNRESOLVED",
            gpt_start=18,
            gpt_end=24,
            grok_start=18,
            grok_end=24,
            gpt_text="Canard",
            grok_text="canard",
            **shared,  # type: ignore[arg-type]
        ),
        PartialAgreementSpan(
            role="ADOPTED",
            gpt_start=24,
            gpt_end=len(CANARD_X),
            grok_start=24,
            grok_end=len(CANARD_THIRD),
            gpt_text=CANARD_X[24:],
            grok_text=CANARD_THIRD[24:],
            **shared,  # type: ignore[arg-type]
        ),
    ]


def _write_review(
    root: Path,
    disputes: list[Dispute],
    decisions: list[ReconciledDecision],
    *,
    contract: str | None = "EVIDENCE_BOUND_V1",
) -> Path:
    reviews = root / "reviews"
    comparison = ComparisonFile(
        schema_version="review-comparison-v1",
        batch_id=BATCH,
        document_id=DOCUMENT_ID,
        source_bundle_sha256=_digest(1),
        gpt_output_sha256=_digest(2),
        grok_output_sha256=_digest(3),
        page_originals=[],
        disputes=disputes,
        unresolved_text_page_ids=[],
    )
    payload = (comparison.model_dump_json() + "\n").encode("utf-8")
    comparison_path = (
        document_root(reviews, BATCH, DOCUMENT_ID) / "comparison" / "comparison.json"
    )
    comparison_path.parent.mkdir(parents=True)
    image = document_root(reviews, BATCH, DOCUMENT_ID) / "input" / "page_001.jpg"
    image.parent.mkdir(parents=True)
    image.write_bytes(PAGE_BYTES)
    comparison_path.write_bytes(payload)
    document = DocumentReviewState(
        document_id=DOCUMENT_ID,
        language="fr",
        source_bundle_sha256=_digest(1),
        archive_transcription_sha256=_digest(4),
        pages=[
            PageAsset(
                page_id="page_001",
                reading_order=1,
                sha256=sha256_bytes(PAGE_BYTES),
                width=12,
                height=9,
                mime_type="image/jpeg",
                original_filename="page_001.jpg",
            )
        ],
        first_pass=[],
        research=[],
        challenge_rounds=[
            ChallengeRoundState(
                round_index=1,
                providers=[],
                reconciled=True,
                challenge_contract=contract,  # type: ignore[arg-type]
            )
        ],
        comparison_sha256=sha256_bytes(payload),
        substantive_dispute_ids=[
            item.dispute_id for item in disputes if item.substantive
        ],
        reconciled_decisions=decisions,
        estimated_work_units=1,
    )
    state = ReviewBatchState(batch_id=BATCH, documents=[document])
    state_path = controller_dir(reviews, BATCH) / "state.json"
    state_path.parent.mkdir(parents=True)
    state_path.write_text(state.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return reviews


def _fixture(root: Path, *, contract: str | None = "EVIDENCE_BOUND_V1") -> Path:
    disputes = [
        _dispute("dsp_canard", CANARD_X, CANARD_Y),
        _dispute(
            "dsp_names",
            'Dans [biffé : cette] ce courrier il y a une lettre à "Charley"',
            'Dans [cette] ce courrier il y a une lettre à "Charles"',
        ),
        _dispute("dsp_sister", "sœur", "soeur"),
        _dispute("dsp_empty", "", "à"),
        _dispute("dsp_optional", "(Mony), lis-la", "(Mouy), lis-la"),
        _dispute("dsp_technical", "ב״ה", 'ב"ה'),
        _dispute("dsp_unchallenged", "kept", "dropped"),
        _dispute(
            "dsp_punct",
            "mot.",
            "mot",
            category=DisputeCategory.PUNCTUATION,
            substantive=False,
        ),
    ]
    decisions = [
        _decision(
            "dsp_canard",
            CANARD_X,
            CANARD_Y,
            grok_third=CANARD_THIRD,
            grok_decision="THIRD_READING",
            partial=_canard_partials(),
            gpt_assessment="SUPPORTS_DECISION",
            grok_assessment="SUPPORTS_DECISION",
            gpt_evidence="Canard is capitalized <script>",
        ),
        _decision(
            "dsp_names",
            'Dans [biffé : cette] ce courrier il y a une lettre à "Charley"',
            'Dans [cette] ce courrier il y a une lettre à "Charles"',
            gpt_third='Dans [biffé : cette] ce courrier il y a une lettre à "Charles"',
            grok_third='Dans [biffé : cette] ce courrier il y a une lettre à "Charly"',
            gpt_decision="THIRD_READING",
            grok_decision="THIRD_READING",
            basis="THIRD_READING_MISMATCH",
        ),
        _decision("dsp_sister", "sœur", "soeur"),
        _decision("dsp_empty", "", "à", basis="PROVIDER_UNRESOLVED"),
        _decision(
            "dsp_optional",
            "(Mony), lis-la",
            "(Mouy), lis-la",
            result_class="AUTOMATICALLY_SUPPORTED",
            decision="CANDIDATE_Y",
            selected="(Mouy), lis-la",
            basis="DUAL_MODEL_VISUAL_SUPPORT",
        ),
        _decision("dsp_technical", "ב״ה", 'ב"ה'),
    ]
    return _write_review(root, disputes, decisions, contract=contract)


def _html(root: Path, *, contract: str | None = "EVIDENCE_BOUND_V1") -> str:
    reviews = _fixture(root, contract=contract)
    session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    from transcription_review_agent.review.human_review_workspace import sealed_pages

    return render_workspace_html(
        session,
        token="token-1",
        pages=sealed_pages(reviews, BATCH, DOCUMENT_ID),
        preview_label="תצוגת בדיקה",
    )


def test_queue_orders_required_before_optional_and_hides_technical_decision(
    tmp_path: Path,
) -> None:
    page = _html(tmp_path)
    markup, script = page.split("<script>", 1)
    order = [
        markup.index(f'id="case-{item}"')
        for item in (
            "dsp_canard",
            "dsp_names",
            "dsp_sister",
            "dsp_empty",
            "dsp_optional",
            "dsp_technical",
        )
    ]
    assert order == sorted(order)
    assert markup.index('data-requirement="required"') < markup.index(
        'data-requirement="optional"'
    )
    assert markup.index('data-requirement="optional"') < markup.index(
        'data-requirement="technical_equivalence"'
    )
    technical = markup.split('id="case-dsp_technical"', 1)[1].split("</article>", 1)[0]
    assert "שמירת ההחלטה" not in technical
    assert "שקילות טכנית אינה מבקשת החלטה" in technical
    assert 'id="show-technical"' in markup
    assert "נשארו מחלוקות מהותיות שלא נכנסו לאתגור" not in markup
    assert 'id="case-dsp_unchallenged"' in markup
    assert 'data-challenge-evidence="incomplete"' in markup
    assert "עדות האתגור אינה שלמה" in markup
    assert "fitPage" in script
    assert 'id="mode-draw"' not in markup
    assert 'class="box"' not in markup
    assert "data-nx=" not in markup
    assert "אין מיקום מקור מאושר" in markup


def test_complete_alternatives_survive_the_partial_preview(tmp_path: Path) -> None:
    page = _html(tmp_path)
    canard = page.split('id="case-dsp_canard"', 1)[1].split("<article", 1)[0]
    assert "ci-joints dans un [Canard / canard]" in canard
    assert "ci-jointes" in canard
    assert 'value="candidate_y"' in canard
    assert 'value="third:grok"' in canard
    assert 'value="candidate_x"' in canard
    assert "בחירת הקריאה של GPT" in canard
    assert "בחירת קריאה נוספת שהציע Grok" in canard
    assert "<script>" not in canard
    assert "&lt;script&gt;" in canard
    names = page.split('id="case-dsp_names"', 1)[1].split("<article", 1)[0]
    assert 'value="third:gpt"' in names
    assert 'value="third:grok"' in names
    assert "Charly" in names
    assert "biffé" in names
    empty = page.split('id="case-dsp_empty"', 1)[1].split("<article", 1)[0]
    assert "היעדר טקסט אינו הימנעות" in empty
    assert 'value="candidate_x"' in empty
    assert "אין כאן טקסט. זו חלופה שנרשמה" in empty
    assert 'value="__empty__"' in empty
    assert 'value="__abstain__"' in empty
    assert "sœur" in page and "soeur" in page
    assert "alpha\nbeta" not in page
    sister = page.split('id="case-dsp_sister"', 1)[1]
    assert "unicode-bidi: plaintext" in page
    assert '<pre class="reading">sœur</pre>' in sister
    assert "החוזה ההיסטורי" in canard
    assert "העדפה זהירה" not in page
    assert "AUTOMATICALLY_SUPPORTED" in page
    assert "התמלול אומת" not in page


def test_line_breaks_and_v2_tentative_wording(tmp_path: Path) -> None:
    reviews = _write_review(
        tmp_path,
        [_dispute("dsp_lines", "alpha\nbeta", "alpha\nbet")],
        [
            _decision(
                "dsp_lines",
                "alpha\nbeta",
                "alpha\nbet",
                gpt_assessment="TENTATIVE_SUPPORT",
                grok_assessment="SUPPORTS_DECISION",
            )
        ],
        contract="EVIDENCE_BOUND_V2",
    )
    session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    case = session.evidence.cases[0]
    decision = next(iter(session.evidence.cases))
    text = explain_case(case, _decision("dsp_lines", "alpha\nbeta", "alpha\nbet"))
    assert "העדפה זהירה" in text
    assert "נפתרה" in text
    assert "תמיכה מספיקה" not in text
    from transcription_review_agent.review.human_review_workspace import sealed_pages

    page = render_workspace_html(
        session,
        token="token-2",
        pages=sealed_pages(reviews, BATCH, DOCUMENT_ID),
        preview_label="בדיקה",
    )
    assert '<pre class="reading">alpha\nbeta</pre>' in page
    assert "העדפה זהירה" in page
    assert decision.challenge_contract == "EVIDENCE_BOUND_V2"


def test_ordered_cases_follow_the_ledger(tmp_path: Path) -> None:
    reviews = _fixture(tmp_path)
    session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    requirements = [item.case.requirement for item in ordered_cases(session)]
    assert requirements == [
        "required",
        "required",
        "required",
        "required",
        "required",
        "optional",
        "technical_equivalence",
    ]


def _post(server, payload: dict[str, object], **headers: str) -> tuple[int, dict]:
    host, port = server.server_address[:2]
    origin = f"http://127.0.0.1:{port}"
    request_headers = {
        "Origin": origin,
        "Content-Type": "application/json",
        "X-Review-Token": server.binding.token,
    }
    request_headers.update(headers)
    body = json.dumps(payload).encode("utf-8")
    connection = http.client.HTTPConnection(host, port, timeout=5)
    connection.request("POST", "/decisions", body=body, headers=request_headers)
    response = connection.getresponse()
    data = json.loads(response.read().decode("utf-8"))
    connection.close()
    return response.status, data


def _get(server, path: str, headers: dict[str, str] | None = None) -> tuple[int, bytes]:
    host, port = server.server_address[:2]
    connection = http.client.HTTPConnection(host, port, timeout=5)
    connection.request("GET", path, headers={} if headers is None else headers)
    response = connection.getresponse()
    data = response.read()
    status = response.status
    connection.close()
    return status, data


def _payload(
    session: HumanVerificationSession, dispute_id: str, **overrides: object
) -> dict:
    case = next(
        item for item in session.evidence.cases if item.dispute_id == dispute_id
    )
    payload: dict[str, object] = {
        "submission_id": "diagnostic-1",
        "dispute_id": dispute_id,
        "action": "select_alternative",
        "alternative_id": "candidate_x",
        "human_text": None,
        "empty_reading": False,
        "revision_of": None,
        "expected_comparison_sha256": case.comparison_sha256,
        "expected_reconciliation_sha256": case.reconciliation_sha256,
        "expected_source_bundle_sha256": case.source_bundle_sha256,
        "expected_challenge_round_index": case.challenge_round_index,
        "expected_challenge_contract": case.challenge_contract,
    }
    payload.update(overrides)
    return payload


def _server(reviews: Path):
    server = build_server(reviews, BATCH, DOCUMENT_ID, port=0, preview_label="בדיקה")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def _stop(server) -> None:
    server.shutdown()
    server.server_close()


def test_saves_revisions_and_resume_through_the_helper(tmp_path: Path) -> None:
    reviews = _fixture(tmp_path)
    comparison = (
        document_root(reviews, BATCH, DOCUMENT_ID) / "comparison" / "comparison.json"
    ).read_bytes()
    state = (controller_dir(reviews, BATCH) / "state.json").read_bytes()
    server = _server(reviews)
    try:
        assert server.server_address[0] == "127.0.0.1"
        status, page = _get(server, "/")
        assert status == 200
        assert "שמירת ההחלטה" in page.decode("utf-8")
        assert not human_ledger_path(reviews, BATCH, DOCUMENT_ID).exists()
        session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
        before = session.progress().required_reviewed
        status, saved = _post(
            server, _payload(session, "dsp_canard", submission_id="diagnostic-select")
        )
        assert status == 200 and saved["ok"] is True
        assert saved["effective"]["alternative_id"] == "candidate_x"
        assert saved["progress"]["required_reviewed"] == before + 1
        journal = human_ledger_path(reviews, BATCH, DOCUMENT_ID)
        first = journal.read_text(encoding="utf-8")
        status, again = _post(
            server, _payload(session, "dsp_canard", submission_id="diagnostic-select")
        )
        assert status == 200 and again["unchanged"] is True
        assert journal.read_text(encoding="utf-8") == first
        status, conflict = _post(
            server,
            _payload(
                session,
                "dsp_canard",
                submission_id="diagnostic-stale",
                alternative_id="candidate_y",
                revision_of=None,
            ),
        )
        assert status == 409 and conflict["error"] == "conflict"
        assert journal.read_text(encoding="utf-8") == first
        status, revised = _post(
            server,
            _payload(
                session,
                "dsp_canard",
                submission_id="diagnostic-revise",
                action="abstain",
                alternative_id=None,
                revision_of=1,
            ),
        )
        assert status == 200
        assert revised["effective"]["action"] == "abstain"
        assert revised["effective"]["selected_text"] is None
        assert len(revised["history"]) == 2
        assert "candidate_x" in journal.read_text(encoding="utf-8")
        status, empty = _post(
            server,
            _payload(
                session,
                "dsp_empty",
                submission_id="diagnostic-empty",
                action="supply_reading",
                alternative_id=None,
                empty_reading=True,
            ),
        )
        assert status == 200 and empty["effective"]["empty_reading"] is True
        status, blank = _post(
            server,
            _payload(
                session,
                "dsp_sister",
                submission_id="diagnostic-blank",
                action="supply_reading",
                alternative_id=None,
                human_text="",
            ),
        )
        assert status == 400 and blank["ok"] is False
        progress_after_blank = empty["progress"]["required_reviewed"]
        assert HumanVerificationSession.open(
            reviews, BATCH, DOCUMENT_ID
        ).progress().required_reviewed == (progress_after_blank)
        status, optional = _post(
            server,
            _payload(
                session,
                "dsp_optional",
                submission_id="diagnostic-optional",
                alternative_id="candidate_x",
            ),
        )
        assert status == 200
        assert optional["progress"]["required_reviewed"] == progress_after_blank
        assert optional["progress"]["optional_with_decision"] == 1
        status, technical = _post(
            server,
            _payload(
                session,
                "dsp_technical",
                submission_id="diagnostic-technical",
                alternative_id="candidate_x",
            ),
        )
        assert status == 400
        lines = [
            line
            for line in journal.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(lines) == 4
        assert all("dsp_technical" not in line for line in lines)
    finally:
        _stop(server)
    resumed = build_server(reviews, BATCH, DOCUMENT_ID, port=0)
    thread = threading.Thread(target=resumed.serve_forever, daemon=True)
    thread.start()
    try:
        status, body = _get(resumed, "/state")
        assert status == 200
        progress = json.loads(body.decode("utf-8"))["progress"]
        assert progress["required_reviewed"] == 2
        assert progress["required_unreviewed"] == 3
        assert progress["optional_with_decision"] == 1
        assert progress["required_inspection_complete"] is False
        page = _get(resumed, "/")[1].decode("utf-8")
        assert "נשמרה בדיקה ללא הכרעה" in page
    finally:
        _stop(resumed)
    assert (
        comparison
        == (
            document_root(reviews, BATCH, DOCUMENT_ID)
            / "comparison"
            / "comparison.json"
        ).read_bytes()
    )
    assert state == (controller_dir(reviews, BATCH) / "state.json").read_bytes()


def test_corrupt_journal_is_visible_and_not_treated_as_empty(tmp_path: Path) -> None:
    reviews = _fixture(tmp_path)
    server = _server(reviews)
    try:
        session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
        status, _saved = _post(
            server, _payload(session, "dsp_sister", submission_id="diagnostic-keep")
        )
        assert status == 200
        journal = human_ledger_path(reviews, BATCH, DOCUMENT_ID)
        journal.write_bytes(journal.read_bytes() + b'{"broken":')
        status, page = _get(server, "/")
        assert status == 409
        text = page.decode("utf-8")
        assert "לא ניתן לפתוח את יומן ההחלטות" in text
        assert "שמירת ההחלטה" not in text
        status, denied = _post(
            server, _payload(session, "dsp_empty", submission_id="diagnostic-after")
        )
        assert status == 409 and denied["error"] == "integrity"
        assert b'{"broken":' in journal.read_bytes()
    finally:
        _stop(server)


def test_helper_rejects_unsafe_requests(tmp_path: Path) -> None:
    reviews = _fixture(tmp_path)
    server = _server(reviews)
    try:
        host, port = server.server_address[:2]
        status, image = _get(server, "/page_001.jpg")
        assert status == 200 and image == PAGE_BYTES
        assert _get(server, "/../state.json")[0] == 404
        assert _get(server, "/%2e%2e/state.json")[0] == 404
        assert _get(server, "/input/page_001.jpg")[0] == 404
        connection = http.client.HTTPConnection(host, port, timeout=5)
        connection.request("PUT", "/decisions", body=b"{}")
        assert connection.getresponse().status == 405
        connection.close()
        connection = http.client.HTTPConnection(host, port, timeout=5)
        connection.request("GET", "/finalize")
        assert connection.getresponse().status == 404
        connection.close()
        session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
        payload = _payload(session, "dsp_sister", submission_id="diagnostic-origin")
        status, _body = _post(server, payload, Origin="http://evil.example")
        assert status == 403
        status, _body = _post(server, payload, **{"X-Review-Token": "nope"})
        assert status == 403
        status, _body = _post(server, {"action": "abstain"})
        assert status == 400
        assert not human_ledger_path(reviews, BATCH, DOCUMENT_ID).exists()
        connection = http.client.HTTPConnection(host, port, timeout=5)
        connection.request(
            "POST",
            "/decisions",
            body=b"{",
            headers={
                "Origin": f"http://127.0.0.1:{port}",
                "Content-Type": "application/json",
                "X-Review-Token": server.binding.token,
            },
        )
        assert connection.getresponse().status == 400
        connection.close()
    finally:
        _stop(server)
    with pytest.raises(ReviewUsageError, match="loopback"):
        build_server(reviews, BATCH, DOCUMENT_ID, host="0.0.0.0", port=0)
    with pytest.raises(ReviewUsageError, match="live document 482"):
        assert_not_live(LIVE_PILOT / "reviews")


def test_explanation_does_not_treat_v1_support_as_v2(tmp_path: Path) -> None:
    reviews = _fixture(tmp_path)
    session = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    case = next(
        item.case for item in session.cases() if item.case.dispute_id == "dsp_canard"
    )
    decision = _decision(
        "dsp_canard",
        CANARD_X,
        CANARD_Y,
        grok_third=CANARD_THIRD,
        grok_decision="THIRD_READING",
        gpt_assessment="SUPPORTS_DECISION",
        grok_assessment="SUPPORTS_DECISION",
        partial=_canard_partials(),
    )
    text = explain_case(case, decision)
    assert "החוזה ההיסטורי" in text
    assert "תמיכה מספיקה" not in text
    assert case.challenge_contract == "EVIDENCE_BOUND_V1"
    with pytest.raises(ValidationError):
        _decision(
            "dsp_bad",
            "a",
            "b",
            partial=_canard_partials(),
            gpt_assessment="SUPPORTS_DECISION",
            grok_assessment="INSUFFICIENT",
        )


def _form_attribute(page: str, dispute_id: str, name: str) -> str | None:
    form = page.split(f'data-dispute-id="{dispute_id}"', 1)[1].split(">", 1)[0]
    token = f'{name}="'
    if token not in form:
        return None
    return form.split(token, 1)[1].split('"', 1)[0]


def _browser_submission(
    page: str,
    dispute_id: str,
    choice: str,
    *,
    submission_id: str,
    revision_of: int | None = None,
    human_text: str | None = None,
) -> dict[str, object]:
    """The JSON the workspace script posts from the rendered form."""

    round_text = _form_attribute(page, dispute_id, "data-round")
    contract = _form_attribute(page, dispute_id, "data-contract")
    body: dict[str, object] = {
        "submission_id": submission_id,
        "dispute_id": dispute_id,
        "action": "select_alternative",
        "alternative_id": None,
        "human_text": None,
        "empty_reading": False,
        "revision_of": revision_of,
        "expected_comparison_sha256": _form_attribute(
            page, dispute_id, "data-comparison"
        ),
        "expected_reconciliation_sha256": _form_attribute(
            page, dispute_id, "data-reconciliation"
        )
        or None,
        "expected_source_bundle_sha256": _form_attribute(
            page, dispute_id, "data-source"
        ),
        "expected_challenge_round_index": None
        if round_text is None
        else int(round_text),
        "expected_challenge_contract": contract or None,
    }
    if choice == "__abstain__":
        body["action"] = "abstain"
    elif choice == "__empty__":
        body["action"] = "supply_reading"
        body["empty_reading"] = True
    elif choice == "__supply__":
        body["action"] = "supply_reading"
        body["human_text"] = human_text
    else:
        body["alternative_id"] = choice
    return body


def test_unreconciled_workspace_saves_every_human_action(tmp_path: Path) -> None:
    blank = _dispute("dsp_blank", "alpha", "")
    both = _dispute("dsp_both", "left", "right")
    reviews = _write_review(tmp_path, [blank, both], [])
    state_path = controller_dir(reviews, BATCH) / "state.json"
    state = ReviewBatchState.model_validate_json(state_path.read_text(encoding="utf-8"))
    document = state.documents[0]
    document.challenge_rounds = [
        ChallengeRoundState(
            round_index=1,
            providers=[
                ProviderRuntime(
                    provider="gpt",
                    status=ProviderStatus.SUCCEEDED,
                    attempt=1,
                    challenge_decisions=[
                        ChallengeDecision(
                            dispute_id="dsp_blank",
                            decision="CANDIDATE_X",
                            visual_evidence="The first letter is open.",
                        )
                    ],
                ),
                ProviderRuntime(
                    provider="grok",
                    status=ProviderStatus.FAILED,
                    attempt=1,
                ),
            ],
            reconciled=False,
            selected_dispute_ids=["dsp_blank"],
            challenge_contract="EVIDENCE_BOUND_V2",
        )
    ]
    document.reconciled_decisions = []
    state_path.write_text(state.model_dump_json(indent=2) + "\n", encoding="utf-8")
    server = _server(reviews)
    try:
        status, raw = _get(server, "/")
        assert status == 200
        page = raw.decode("utf-8")
        assert 'data-reconciliation="None"' not in page
        assert _form_attribute(page, "dsp_blank", "data-reconciliation") is None
        assert _form_attribute(page, "dsp_both", "data-reconciliation") is None
        steps = [
            ("select-provider", "candidate_x", None),
            ("select-empty-provider", "candidate_y", None),
            ("intentional-empty", "__empty__", None),
            ("supply", "__supply__", "קריאה שנמסרה"),
            ("abstain", "__abstain__", None),
        ]
        revision: int | None = None
        for submission_id, choice, text in steps:
            status, saved = _post(
                server,
                _browser_submission(
                    page,
                    "dsp_blank",
                    choice,
                    submission_id=submission_id,
                    revision_of=revision,
                    human_text=text,
                ),
            )
            assert status == 200 and saved["ok"] is True, saved
            revision = saved["effective"]["sequence"]
        assert saved["effective"]["action"] == "abstain"
        assert saved["effective"]["selected_text"] is None
        assert saved["effective"]["human_text"] is None
        status, other = _post(
            server,
            _browser_submission(
                page, "dsp_both", "candidate_y", submission_id="select-both"
            ),
        )
        assert status == 200 and other["effective"]["selected_text"] == "right"
    finally:
        _stop(server)
    reopened = HumanVerificationSession.open(reviews, BATCH, DOCUMENT_ID)
    blank_decision = reopened.effective_decisions()["dsp_blank"]
    assert blank_decision.action == "abstain"
    assert blank_decision.review_state == "reviewed_unresolved"
    assert blank_decision.selected_text is None
    both_decision = reopened.effective_decisions()["dsp_both"]
    assert both_decision.action == "select_alternative"
    assert both_decision.selected_text == "right"
    history = reopened.history("dsp_blank")
    assert [item.action for item in history] == [
        "select_alternative",
        "select_alternative",
        "supply_reading",
        "supply_reading",
        "abstain",
    ]
    assert history[1].selected_text == ""
    assert history[2].empty_reading is True
    assert history[3].human_text == "קריאה שנמסרה"
    assert all(item.reconciliation_sha256 is None for item in history)
    assert all(
        item.reconciliation_sha256 is None for item in reopened.history("dsp_both")
    )
