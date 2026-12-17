"""Automatic indexed-band localization after reconciliation.

One Codex request is prepared for each adjudicable ordinary case. The
indexed image and manifest are reused when the source page is unchanged.
A valid stored proposal is not requested again. This module does not
choose a reading, close a challenge, or finalize a document.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from transcription_review_agent.bundling.hashing import sha256_bytes, sha256_text
from transcription_review_agent.bundling.publish import canonical_json
from transcription_review_agent.review.desktop_dispatch import (
    DesktopSender,
    DispatchRecord,
    DispatchTask,
    dispatch_task,
    open_attempt_without_reply,
    transport_request_id,
)
from transcription_review_agent.review.errors import ReviewIntegrityError
from transcription_review_agent.review.indexed_band_localization import (
    EXPERIMENT_BAND_CONFIG,
    METHOD_VERSION,
    EXPERIMENT_STAGE,
    BandManifest,
    IndexedBandMaterials,
    build_experimental_record,
    build_indexed_band_materials,
    interpret_indexed_band_response,
    prepare_indexed_band_task,
    request_sha256,
)
from transcription_review_agent.review.models import FORBIDDEN_INPUTS, WorkRequest
from transcription_review_agent.review.pending_localization import (
    PendingLocalizationInput,
    build_pending_localization_inputs,
    load_pending_sidecar,
    proposal_path,
    store_pending_proposal,
)
from transcription_review_agent.review.pending_localization import (
    _refuse_protected as refuse_protected_output,
)
from transcription_review_agent.review.paths import document_root

_PROVIDER: Literal["gpt"] = "gpt"
_ATTEMPT = 1
_TERMINAL = frozenset({"reused", "proposed", "ambiguous", "not_found"})
_HALT = frozenset(
    {
        "blocked",
        "integrity_blocked",
        "quarantined",
        "operator_stopped",
        "uncertain",
        "not_sent",
    }
)


@dataclass(frozen=True, slots=True)
class LocalizationCaseResult:
    """One case after this pass. A missing proposal stays a human-review case."""

    dispute_id: str
    page_id: str
    outcome: str
    reason: str


@dataclass(frozen=True, slots=True)
class AutomaticLocalization:
    """The localization pass. ``halted`` means a later provider send did not run."""

    state: str
    halted: bool
    eligible_count: int
    request_count: int
    cases: tuple[LocalizationCaseResult, ...]
    records: tuple[DispatchRecord, ...]

    @property
    def notes(self) -> dict[str, str]:
        return {
            "localization_state": self.state,
            "localization_eligible": str(self.eligible_count),
            "localization_requests": str(self.request_count),
        }


def run_automatic_localization(
    *,
    reviews_dir: Path,
    batch_id: str,
    document_id: int,
    preservation_dir: Path,
    sender: DesktopSender,
    mount_root: Path | None = None,
    archive_text: str = "",
) -> AutomaticLocalization:
    """Localize eligible cases through the existing desktop dispatch boundary."""

    refuse_protected_output(reviews_dir)
    root = document_root(reviews_dir, batch_id, document_id)
    refuse_protected_output(root)
    inputs = build_pending_localization_inputs(reviews_dir, batch_id, document_id)
    inputs.sort(key=lambda item: (item.page_id, item.dispute_id))
    if not inputs:
        report = AutomaticLocalization("not_required", False, 0, 0, (), ())
        _write_status(root, report)
        return report
    sidecar_path = proposal_path(root)
    stored = _stored_records(sidecar_path)
    materials_by_sha: dict[str, IndexedBandMaterials] = {}
    cases: list[LocalizationCaseResult] = []
    records: list[DispatchRecord] = []
    request_count = 0
    stop = False
    for item in inputs:
        if stop:
            cases.append(
                LocalizationCaseResult(
                    item.dispute_id,
                    item.page_id,
                    "not_sent",
                    "an earlier localization request stopped dispatch",
                )
            )
            continue
        outcome = _one_case(
            item,
            root=root,
            sidecar_path=sidecar_path,
            stored=stored,
            materials_by_sha=materials_by_sha,
            preservation_dir=preservation_dir,
            sender=sender,
            mount_root=mount_root,
            archive_text=archive_text,
        )
        cases.append(outcome.case)
        if outcome.record is not None:
            records.append(outcome.record)
        request_count += outcome.sent
        if outcome.case.outcome in _HALT:
            stop = True
    report = AutomaticLocalization(
        _state(cases),
        any(item.outcome in _HALT for item in cases),
        len(inputs),
        request_count,
        tuple(cases),
        tuple(records),
    )
    _write_status(root, report)
    return report


@dataclass(frozen=True, slots=True)
class _One:
    case: LocalizationCaseResult
    record: DispatchRecord | None
    sent: int


def _one_case(
    item: PendingLocalizationInput,
    *,
    root: Path,
    sidecar_path: Path,
    stored: dict[str, object],
    materials_by_sha: dict[str, IndexedBandMaterials],
    preservation_dir: Path,
    sender: DesktopSender,
    mount_root: Path | None,
    archive_text: str,
) -> _One:
    source = Path(item.image_path)
    data = source.read_bytes()
    if sha256_bytes(data) != item.page_image_sha256:
        raise ReviewIntegrityError("source page changed before localization")
    if not data.startswith(b"\xff\xd8"):
        return _One(
            LocalizationCaseResult(
                item.dispute_id,
                item.page_id,
                "unavailable_not_jpeg",
                "indexed-band localization reads the original JPEG",
            ),
            None,
            0,
        )
    before = sha256_bytes(source.read_bytes())
    materials = _materials(root, data, materials_by_sha)
    if sha256_bytes(source.read_bytes()) != before:
        raise ReviewIntegrityError("indexed-band preparation changed the source image")
    task_dir = root / "localization" / "tasks" / item.dispute_id / f"a{_ATTEMPT}"
    windows_source, windows_derived = _planned_windows_paths(
        item, materials, task_dir, mount_root
    )
    prompt = _prepare_prompt(
        item,
        materials,
        task_dir,
        windows_source=windows_source,
        windows_derived=windows_derived,
    )
    current = _current_proposal(stored.get(item.dispute_id), item, materials, prompt)
    if current == "current":
        return _One(
            LocalizationCaseResult(
                item.dispute_id, item.page_id, "reused", "valid proposal reused"
            ),
            None,
            0,
        )
    if current == "stale":
        return _One(
            LocalizationCaseResult(
                item.dispute_id,
                item.page_id,
                "stale",
                "stored proposal does not match the current evidence",
            ),
            None,
            0,
        )
    request = _work_request(item, task_dir)
    task = DispatchTask(
        request=request,
        task_dir=task_dir,
        windows_task_dir=_task_window(windows_source, task_dir),
        output_path=task_dir / "output" / "band_reply.json",
        packet_dir=task_dir,
        windows_packet_dir=_task_window(windows_source, task_dir),
        evidence_sha256=(item.page_image_sha256, materials.derived_sha256),
        forbidden_texts=(archive_text,) if archive_text else (),
    )
    if open_attempt_without_reply(preservation_dir, task):
        return _One(
            LocalizationCaseResult(
                item.dispute_id,
                item.page_id,
                "uncertain",
                "attempt_preserved_without_reply",
            ),
            DispatchRecord(
                provider=_PROVIDER,
                stage="localization",
                round_index=0,
                task_id=request.task_id,
                request_id=transport_request_id(request.task_id),
                outcome="uncertain",
                reason="attempt_preserved_without_reply",
                raw_sha256=None,
                raw_path=None,
                installed_path=None,
            ),
            0,
        )
    attempt_path = (
        preservation_dir
        / "dispatch"
        / "localization"
        / _PROVIDER
        / f"{task.request_id}.attempt.json"
    )
    existed = os.path.lexists(attempt_path)
    seen: dict[str, str] = {}

    def validate(raw: bytes, work: WorkRequest) -> str | None:
        if work.task_id != request.task_id:
            return "localization reply is for a different task"
        result = interpret_indexed_band_response(item, materials, raw.decode("utf-8"))
        if not result.accepted:
            return result.reason
        record = build_experimental_record(
            item,
            materials,
            prompt,
            result,
            tool="codex-desktop",
            model_id="codex-desktop-unverified",
            synthetic=False,
        )
        store_pending_proposal(sidecar_path, record)
        stored[item.dispute_id] = record
        seen["status"] = result.provider_status
        return None

    record = dispatch_task(
        sender,
        task,
        preservation_dir=preservation_dir,
        validate=validate,
    )
    sent = 0
    if not existed and record.outcome in {
        "installed",
        "invalid_reply",
        "uncertain",
        "quarantined",
    }:
        sent = 1
    if record.outcome == "installed":
        status = seen.get("status", "")
        outcome = {
            "PROPOSED": "proposed",
            "AMBIGUOUS": "ambiguous",
            "NOT_FOUND": "not_found",
        }.get(status, "invalid")
        reason = status or "installed reply was not a band proposal"
    elif record.outcome == "invalid_reply":
        outcome = "invalid"
        reason = record.reason or "invalid band reply"
    else:
        outcome = record.outcome
        reason = record.reason or record.outcome
    return _One(
        LocalizationCaseResult(item.dispute_id, item.page_id, outcome, reason),
        record,
        sent,
    )


def _work_request(item: PendingLocalizationInput, task_dir: Path) -> WorkRequest:
    del task_dir
    task_id = (
        f"{item.batch_id}:{item.document_id}:{EXPERIMENT_STAGE}:"
        f"{item.dispute_id}:a{_ATTEMPT}"
    )
    return WorkRequest(
        provider=_PROVIDER,
        provider_interface="GPT_WORK",
        task_id=task_id,
        job_id=f"job:{task_id}",
        batch_id=item.batch_id,
        document_id=item.document_id,
        stage="localization",
        round_index=0,
        attempt=_ATTEMPT,
        source_bundle_sha256=item.source_bundle_sha256,
        output_relative_path=(
            f"localization/tasks/{item.dispute_id}/a{_ATTEMPT}/output/band_reply.json"
        ),
        page_ids=[item.page_id],
        forbidden_inputs=list(FORBIDDEN_INPUTS),
    )


def _prepare_prompt(
    item: PendingLocalizationInput,
    materials: IndexedBandMaterials,
    task_dir: Path,
    *,
    windows_source: str,
    windows_derived: str,
) -> str:
    task_id = (
        f"{item.batch_id}:{item.document_id}:{EXPERIMENT_STAGE}:"
        f"{item.dispute_id}:a{_ATTEMPT}"
    )
    correlation = transport_request_id(task_id)
    prompt_path = task_dir / "prompt.txt"
    if task_dir.exists() and any(task_dir.iterdir()):
        if not prompt_path.is_file():
            raise ReviewIntegrityError("localization task directory has no prompt")
        prompt = prompt_path.read_text(encoding="utf-8")
        manifest = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
        if (
            manifest.get("source_sha256") != item.page_image_sha256
            or manifest.get("manifest_sha256") != materials.manifest_sha256
            or manifest.get("request_sha256") != request_sha256(item, materials, prompt)
            or correlation not in prompt
        ):
            raise ReviewIntegrityError(
                "existing localization task does not match the current evidence"
            )
        return prompt
    plan = prepare_indexed_band_task(
        item,
        task_dir,
        materials,
        attempt=_ATTEMPT,
        windows_source_path=windows_source,
        windows_derived_path=windows_derived,
        transport_request_id=correlation,
    )
    if plan.message != prompt_path.read_text(encoding="utf-8"):
        raise ReviewIntegrityError("prepared localization prompt was not stored")
    return plan.message


def _materials(
    root: Path,
    image: bytes,
    cache: dict[str, IndexedBandMaterials],
) -> IndexedBandMaterials:
    digest = sha256_bytes(image)
    cached = cache.get(digest)
    if cached is not None:
        return cached
    directory = root / "localization" / "indexed" / digest
    manifest_path = directory / "band_manifest.json"
    png_path = directory / "indexed_bands.png"
    if manifest_path.is_file() and png_path.is_file():
        try:
            manifest = BandManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except ValueError as exc:
            raise ReviewIntegrityError("stored band manifest is not readable") from exc
        derived = png_path.read_bytes()
        if (
            manifest.source_image_sha256 == digest
            and sha256_bytes(derived) == manifest.derived_visual.sha256
            and sha256_text(canonical_json(manifest))
            == sha256_text(manifest_path.read_text(encoding="utf-8"))
        ):
            materials = IndexedBandMaterials(
                manifest=manifest,
                manifest_sha256=sha256_text(canonical_json(manifest)),
                derived_png=derived,
                derived_sha256=sha256_bytes(derived),
            )
            cache[digest] = materials
            return materials
    materials = build_indexed_band_materials(image, EXPERIMENT_BAND_CONFIG)
    directory.mkdir(parents=True, exist_ok=True)
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_png = png_path.with_suffix(".png.tmp")
    temporary_manifest.write_text(canonical_json(materials.manifest), encoding="utf-8")
    temporary_png.write_bytes(materials.derived_png)
    os.replace(temporary_manifest, manifest_path)
    os.replace(temporary_png, png_path)
    cache[digest] = materials
    return materials


def _stored_records(path: Path) -> dict[str, object]:
    if not path.is_file():
        return {}
    sidecar = load_pending_sidecar(path)
    found: dict[str, object] = {}
    for record in sidecar.records:
        if record.dispute_id in found:
            raise ReviewIntegrityError("localization proposals repeat a dispute")
        found[record.dispute_id] = record
    return found


def _current_proposal(
    stored: object,
    item: PendingLocalizationInput,
    materials: IndexedBandMaterials,
    prompt: str,
) -> str:
    if stored is None:
        return "absent"
    from transcription_review_agent.review.pending_localization import (
        PendingProposalRecord,
    )

    if not isinstance(stored, PendingProposalRecord):
        return "stale"
    expected = request_sha256(item, materials, prompt)
    proposal = stored.proposal
    if (
        stored.comparison_sha256 == item.comparison_sha256
        and stored.reconciliation_sha256 == item.reconciliation_sha256
        and stored.source_bundle_sha256 == item.source_bundle_sha256
        and stored.request_sha256 == expected
        and stored.prompt_sha256 == sha256_text(prompt)
        and stored.occurrence_uncertain == item.occurrence_uncertain
        and proposal.page_image_sha256 == item.page_image_sha256
        and proposal.page_width == item.page_width
        and proposal.page_height == item.page_height
        and proposal.dispute_id == item.dispute_id
        and proposal.provenance.method_version == METHOD_VERSION
        and proposal.provenance.request_sha256 == expected
        and proposal.location_authority == "MODEL_PROPOSED"
        and proposal.human_verification_status == "NOT_VERIFIED"
    ):
        return "current"
    return "stale"


def _planned_windows_paths(
    item: PendingLocalizationInput,
    materials: IndexedBandMaterials,
    task_dir: Path,
    mount_root: Path | None,
) -> tuple[str, str]:
    """Windows paths of the copies preparation will write. Both or neither."""

    source = _windows_file(task_dir / "input" / Path(item.image_path).name, mount_root)
    derived = _windows_file(
        task_dir / "input" / materials.manifest.derived_visual.filename,
        mount_root,
    )
    if source and derived:
        return source, derived
    return "", ""


def _task_window(windows_source: str, task_dir: Path) -> str:
    if windows_source:
        parent, _name = windows_source.rsplit("\\", 1)
        return parent
    return str(task_dir)


def _windows_file(path: Path, mount_root: Path | None) -> str:
    mount = Path("/mnt") if mount_root is None else Path(mount_root)
    try:
        relative = path.resolve().relative_to(mount.resolve())
    except (OSError, ValueError):
        return ""
    if not relative.parts:
        return ""
    letter = relative.parts[0]
    if len(letter) != 1 or not letter.isalpha():
        return ""
    tail = "".join(f"\\{part}" for part in relative.parts[1:])
    return f"{letter.upper()}:{tail}"


def _state(cases: list[LocalizationCaseResult]) -> str:
    outcomes = {item.outcome for item in cases}
    if not cases:
        return "not_required"
    if "stale" in outcomes:
        return "stale"
    if outcomes & _HALT:
        return "halted"
    if outcomes <= _TERMINAL:
        return "complete"
    if outcomes == {"unavailable_not_jpeg"}:
        return "unavailable_not_jpeg"
    return "partial"


def _write_status(root: Path, report: AutomaticLocalization) -> None:
    path = root / "localization" / "automatic_status.json"
    refuse_protected_output(path)
    body = {
        "schema_version": "automatic-indexed-band-localization-v1",
        "state": report.state,
        "eligible_count": report.eligible_count,
        "request_count": report.request_count,
        "cases": [
            {
                "dispute_id": item.dispute_id,
                "page_id": item.page_id,
                "outcome": item.outcome,
                "reason": item.reason,
            }
            for item in report.cases
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)
