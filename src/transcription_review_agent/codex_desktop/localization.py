"""Codex Desktop localization task. Preparing this does not send a turn.

``send_message_to_thread`` carries ``hostId``, ``prompt``, and ``threadId``.
It does not attach image bytes. The task directory holds a copy of the viewer
image, and the prompt names that file, its SHA-256, and its pixel size.
Coordinates in the reply are validated against that file. This module does
not resize the image. A live trial still has to show that the Desktop thread
read that file rather than another bitmap.

The task stage is ``localization``. It is not ``first_pass`` and not
``challenge``. Accepting a reply writes only the pending proposal sidecar.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from transcription_review_agent.bundling.hashing import sha256_bytes, sha256_text
from transcription_review_agent.codex_desktop.models import CodexRequest
from transcription_review_agent.review.errors import (
    ReviewIntegrityError,
    ReviewPathError,
    ReviewUsageError,
)
from transcription_review_agent.review.pending_localization import (
    PendingLocalizationInput,
    PendingProposalRecord,
    bind_record,
    build_pending_localization_inputs,
    interpret_pending_output,
    output_schema_text,
    render_pending_prompt,
    store_pending_proposal,
)
from transcription_review_agent.review.pending_localization import (
    _refuse_protected as refuse_protected_output,
)

LOCALIZATION_STAGE = "localization"
_TASK_SCHEMA = "codex-desktop-localization-task-v1"


@dataclass(frozen=True, slots=True)
class LocalizationTaskPlan:
    """One prepared dispute. ``prepared`` is not an executed provider attempt."""

    stage: str
    task_id: str
    job_id: str
    dispute_id: str
    attempt: int
    task_dir: Path
    image_path: Path
    image_sha256: str
    page_width: int
    page_height: int
    message: str
    request_sha256: str
    prompt_sha256: str
    comparison_sha256: str
    executed: bool = False


def localization_task_id(item: PendingLocalizationInput, attempt: int) -> str:
    """An id that cannot be mistaken for a completed first pass or Challenge."""

    if attempt < 1:
        raise ReviewUsageError("localization attempt starts at 1")
    return (
        f"{item.batch_id}:{item.document_id}:localization:{item.dispute_id}:a{attempt}"
    )


def prepare_localization_task(
    item: PendingLocalizationInput,
    task_dir: Path,
    *,
    attempt: int = 1,
    windows_image_path: str = "",
) -> LocalizationTaskPlan:
    """Copy the viewer image and write the prompt. Nothing is sent."""

    refuse_protected_output(task_dir)
    if task_dir.exists() and any(task_dir.iterdir()):
        raise ReviewIntegrityError(
            "refusing to overwrite an existing localization task directory"
        )
    source = Path(item.image_path)
    data = source.read_bytes()
    if sha256_bytes(data) != item.page_image_sha256:
        raise ReviewIntegrityError("localization image changed before preparation")
    task_dir.mkdir(parents=True)
    image_path = task_dir / "input" / source.name
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(data)
    if sha256_bytes(image_path.read_bytes()) != item.page_image_sha256:
        raise ReviewIntegrityError("copied localization image does not match")
    prompt = _desktop_prompt(
        item, image_path.name, windows_image_path=windows_image_path
    )
    schema_path = task_dir / "model_output_schema.json"
    schema_path.write_text(output_schema_text(), encoding="utf-8")
    prompt_path = task_dir / "prompt.txt"
    prompt_path.write_text(prompt, encoding="utf-8")
    task_id = localization_task_id(item, attempt)
    manifest = {
        "schema_version": _TASK_SCHEMA,
        "stage": LOCALIZATION_STAGE,
        "task_id": task_id,
        "job_id": f"job:{task_id}",
        "dispute_id": item.dispute_id,
        "attempt": attempt,
        "executed": False,
        "image_filename": image_path.name,
        "windows_image_path": windows_image_path,
        "image_sha256": item.page_image_sha256,
        "page_width": item.page_width,
        "page_height": item.page_height,
        "comparison_sha256": item.comparison_sha256,
        "request_sha256": _request_sha(item, prompt),
        "prompt_sha256": sha256_text(prompt),
        "retries": 0,
    }
    (task_dir / "task.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return LocalizationTaskPlan(
        stage=LOCALIZATION_STAGE,
        task_id=task_id,
        job_id=f"job:{task_id}",
        dispute_id=item.dispute_id,
        attempt=attempt,
        task_dir=task_dir,
        image_path=image_path,
        image_sha256=item.page_image_sha256,
        page_width=item.page_width,
        page_height=item.page_height,
        message=prompt,
        request_sha256=str(manifest["request_sha256"]),
        prompt_sha256=str(manifest["prompt_sha256"]),
        comparison_sha256=item.comparison_sha256,
        executed=False,
    )


def localization_desktop_request(
    plan: LocalizationTaskPlan,
    *,
    thread_id: str,
    transport_request_id: str,
) -> CodexRequest:
    """Build the send object. This function does not call the Desktop pipe."""

    if plan.stage != LOCALIZATION_STAGE or plan.executed:
        raise ReviewUsageError("localization request requires a prepared task")
    if not thread_id.strip() or not transport_request_id.strip():
        raise ReviewUsageError("thread id and transport request id are required")
    _verify_plan_files(plan)
    message = plan.message
    if transport_request_id not in message:
        message = message.rstrip() + f"\ntransport_request_id: {transport_request_id}\n"
    if "first_pass" in plan.task_id or ":challenge:" in plan.task_id:
        raise ReviewIntegrityError("localization task id collides with a review stage")
    return CodexRequest(
        thread_id=thread_id,
        request_id=transport_request_id,
        message=message,
        image_sha256=(plan.image_sha256,),
    )


def accept_localization_reply(
    item: PendingLocalizationInput,
    plan: LocalizationTaskPlan,
    raw: bytes,
    destination: Path,
    *,
    model_id: str = "codex-desktop-unverified",
    synthetic: bool = False,
) -> PendingProposalRecord:
    """Validate a reply and store it. Completed review stages are not opened."""

    if (
        plan.dispute_id != item.dispute_id
        or plan.image_sha256 != item.page_image_sha256
    ):
        raise ReviewIntegrityError("localization reply is for a different dispute")
    refuse_protected_output(destination)
    text = raw.decode("utf-8")
    proposal = interpret_pending_output(
        item, text, tool="codex-desktop", model_id=model_id
    )
    record = bind_record(item, proposal, synthetic=synthetic)
    if record.request_sha256 != _request_sha(item, render_pending_prompt(item)):
        raise ReviewIntegrityError(
            "localization reply does not match the prepared prompt"
        )
    store_pending_proposal(destination, record)
    receipt = {
        "schema_version": _TASK_SCHEMA,
        "stage": LOCALIZATION_STAGE,
        "task_id": plan.task_id,
        "dispute_id": item.dispute_id,
        "status": proposal.status,
        "synthetic_fixture": synthetic,
        "raw_sha256": sha256_bytes(raw),
        "opened_first_pass": False,
        "opened_challenge": False,
    }
    receipt_path = plan.task_dir / "acceptance.json"
    if receipt_path.exists():
        raise ReviewIntegrityError(
            "refusing to overwrite a localization acceptance receipt"
        )
    receipt_path.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return record


def select_input(
    reviews_dir: Path, batch_id: str, document_id: int, dispute_id: str
) -> PendingLocalizationInput:
    """Read one prepared input. This does not dispatch a provider."""

    found = [
        item
        for item in build_pending_localization_inputs(
            reviews_dir, batch_id, document_id
        )
        if item.dispute_id == dispute_id
    ]
    if len(found) != 1:
        raise ReviewUsageError(f"{dispute_id} is not one adjudicable localization case")
    return found[0]


def format_trial_command(
    *,
    reviews_dir: Path,
    batch_id: str,
    document_id: int,
    dispute_id: str,
    output_dir: Path,
    thread_id: str,
) -> str:
    """The later live command. Calling this function does not run it."""

    return "\n".join(
        [
            "# Not executed in Phase 4.1A-B. Requires a later explicit authorization.",
            "# Codex Desktop send_message_to_thread does not attach pixels.",
            "# Confirm the thread workspace can read the copied viewer image.",
            "cd /home/yshif/vs-archive/vs-archive-transcription-review-agent",
            ".venv/bin/python - << 'PY'",
            "from pathlib import Path",
            "from transcription_review_agent.codex_desktop.localization import (",
            "    localization_desktop_request, prepare_localization_task, select_input,",
            ")",
            "item = select_input(",
            f"    Path({str(reviews_dir)!r}), {batch_id!r}, {document_id}, {dispute_id!r},",
            ")",
            "plan = prepare_localization_task(",
            f"    item, Path({str(output_dir)!r}) / 'task'",
            ")",
            "request = localization_desktop_request(",
            "    plan, thread_id=" + repr(thread_id) + ",",
            "    transport_request_id=plan.task_id,",
            ")",
            "print(plan.task_id)",
            "print(plan.image_sha256)",
            "print(request.request_id)",
            "print('prepared_only')",
            "# The authorized live step, not part of this command, is",
            "# CodexDesktopClient.send(request) followed by accept_localization_reply.",
            "PY",
        ]
    )


def _desktop_prompt(
    item: PendingLocalizationInput, filename: str, *, windows_image_path: str = ""
) -> str:
    body = render_pending_prompt(item).rstrip()
    lines = [
        body,
        "desktop_delivery: reply_with_one_json_object",
        "Do not write any file. The final answer is that one JSON object and no other text.",
        "Do not open a first-pass task or a challenge task.",
        f"stage: {LOCALIZATION_STAGE}",
        f"source_image_filename: {filename}",
        "Use only that file. Its SHA-256 and pixel size are in the request above.",
        "Coordinates are pixels of that file from its top-left. Do not rescale them.",
    ]
    if windows_image_path.strip():
        lines.extend(
            [
                f"windows_image_path: {windows_image_path.strip()}",
                "Read that image by its absolute Windows path. "
                "Do not open any other document, task, or directory.",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def _request_sha(item: PendingLocalizationInput, prompt: str) -> str:
    from transcription_review_agent.review.pending_localization import (
        pending_request_sha256,
    )

    # The stored request hash covers the historical prompt plus context, which
    # is the stable contract. The Desktop delivery lines are transport text.
    del prompt
    return pending_request_sha256(item, render_pending_prompt(item))


def _verify_plan_files(plan: LocalizationTaskPlan) -> None:
    manifest_path = plan.task_dir / "task.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReviewIntegrityError("localization task manifest is missing") from exc
    if (
        manifest.get("stage") != LOCALIZATION_STAGE
        or manifest.get("executed") is not False
    ):
        raise ReviewIntegrityError("localization task manifest is not a prepared task")
    data = plan.image_path.read_bytes()
    if sha256_bytes(data) != plan.image_sha256:
        raise ReviewIntegrityError("localization image bytes changed after preparation")
    if manifest.get("image_sha256") != plan.image_sha256:
        raise ReviewPathError("localization manifest names a different image")
