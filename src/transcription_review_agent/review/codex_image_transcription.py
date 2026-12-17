"""Guarded Codex CLI execution for one staged original page.

This module does not launch Codex by itself. A caller supplies the executable,
and tests replace the bounded process runner. The staged ``output_schema.json``
is the existing first-pass prose contract, not a JSON Schema. Codex
``--output-schema`` is documented to constrain the final message to a JSON
Schema, so that prose file is not passed to the flag. The raw ``-o`` message
is preserved and checked with ``review-provider-output-v1``.

``-s read-only`` is the sandbox mode already used by the localization runner.
Current Codex documentation describes it as reads without writes, and the
Linux sandbox README describes ``--ro-bind / /``. Those statements were not
observed by running Codex. The working directory is the staged Codex directory,
whose parent contains only that directory. That does not hide the Grok stage
from a same-user process that already knows its absolute path.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.bundling.publish import canonical_json
from transcription_review_agent.config import FORBIDDEN_WRITE_ROOTS
from transcription_review_agent.review.errors import (
    ReviewIntegrityError,
    ReviewOutputRejected,
    ReviewPathError,
    ReviewPolicyError,
)
from transcription_review_agent.review.first_pass_contract import first_pass_schema_text
from transcription_review_agent.review.representation import (
    RepresentationConsistencyError,
    require_consistent_representation,
)
from transcription_review_agent.review.models import (
    PROVIDER_OUTPUT_SCHEMA_VERSION,
    FirstPassOutput,
    WorkRequest,
)
from transcription_review_agent.review.original_image_stage import (
    OriginalImageStage,
    codex_staged_image,
)
from transcription_review_agent.review.provider_output_contract import (
    identity_from_request,
    render_output_example,
    template_placeholder_problem,
)
from transcription_review_agent.review.reproducible_localization import (
    CodexCliRunner,
    LocalizationRunError,
)

_JSON_SCHEMA_TYPES: Final = frozenset(
    {"object", "array", "string", "number", "integer", "boolean", "null"}
)
_ATTEMPT_SCHEMA: Final = "codex-image-transcription-attempt-v1"
AttemptStatus = Literal[
    "reserved",
    "uncertain",
    "failed",
    "invalid_output",
    "validated",
]


class CodexAttemptRecord(BaseModel):
    """Local reservation. This is not a review ledger entry."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["codex-image-transcription-attempt-v1"] = _ATTEMPT_SCHEMA
    task_id: str
    job_id: str
    attempt: int
    provider: Literal["gpt"]
    provider_interface: Literal["GPT_WORK"]
    image_path: str
    image_sha256: str
    prompt_sha256: str
    working_directory: str
    codex_home: str
    status: AttemptStatus
    raw_output_path: str | None = None
    raw_output_sha256: str | None = None


@dataclass(frozen=True, slots=True)
class CodexImageTranscription:
    """A validated first-pass file and the untouched model bytes."""

    task_id: str
    job_id: str
    attempt: int
    working_directory: Path
    image_path: Path
    image_sha256: str
    raw_output_path: Path
    raw_output_sha256: str
    output: FirstPassOutput
    model_id: str


def is_json_schema_document(payload: object) -> bool:
    """Whether a JSON value is a JSON Schema document rather than prose."""

    if not isinstance(payload, dict):
        return False
    if "$schema" in payload or "$ref" in payload:
        return True
    type_name = payload.get("type")
    if isinstance(type_name, str):
        return type_name in _JSON_SCHEMA_TYPES
    if isinstance(type_name, list):
        return any(item in _JSON_SCHEMA_TYPES for item in type_name)
    return False


def prepare_image_codex_home(path: Path) -> Path:
    """Create a private Codex home with no global instruction file.

    The directory is mode ``0700``. An existing credential file is rejected
    and is not read, copied, or rewritten. This does not change the process
    environment.
    """

    resolved = path.expanduser().resolve()
    tmp = Path("/tmp").resolve()
    if resolved == tmp or tmp not in resolved.parents:
        raise ReviewPathError("dedicated Codex home must stay under /tmp")
    if resolved.is_symlink():
        raise ReviewPathError("dedicated Codex home must not be a symlink")
    if resolved.exists() and not resolved.is_dir():
        raise ReviewPathError("dedicated Codex home is not a directory")
    if not resolved.exists():
        resolved.mkdir(mode=0o700)
    elif _home_has_named(resolved, "auth.json"):
        raise ReviewPolicyError(
            "dedicated Codex home must not contain an authentication file"
        )
    os.chmod(resolved, 0o700)
    for name in ("AGENTS.md", "AGENTS.override.md"):
        if _home_has_named(resolved, name):
            raise ReviewIntegrityError(
                "dedicated Codex home contains a global instruction file"
            )
    return resolved


def execute_codex_image_transcription(
    stage: OriginalImageStage,
    *,
    executable: Path,
    capture_dir: Path,
    codex_home: Path,
    timeout_seconds: int,
) -> CodexImageTranscription:
    """Reserve one GPT attempt, run Codex once, and validate the raw message.

    A reserved, failed, invalid, or uncertain attempt is not started again.
    The Grok stage is not read or passed on the command line. Nothing is
    written into a review ledger.
    """

    if timeout_seconds < 1:
        raise ReviewPolicyError("codex timeout must be at least one second")
    layout = stage.codex_execution
    if layout is None or stage.gpt.execution_mechanism != "codex_cli":
        raise ReviewPolicyError(
            "codex image transcription requires execution_mechanism codex_cli"
        )
    cwd = layout.working_directory.expanduser().resolve()
    image = codex_staged_image(stage).expanduser().resolve()
    if image != layout.image_path.expanduser().resolve():
        raise ReviewIntegrityError("codex image path does not match the stage")
    if cwd not in image.parents:
        raise ReviewPathError("codex image is outside its working directory")
    _refuse_grok_visibility(cwd, stage.grok.directory)
    request, staged_prompt, image_bytes = _approved_package(stage, cwd, image)
    prompt = _submitted_prompt(staged_prompt, request)
    home = prepare_image_codex_home(codex_home)
    if home == cwd or cwd in home.parents or home in cwd.parents:
        raise ReviewPathError("dedicated Codex home overlaps the working directory")
    _refuse_instruction_files(cwd)
    capture = _capture_dir(capture_dir, cwd, stage)
    attempt_dir = capture / sha256_bytes(request.task_id.encode("utf-8"))
    _refuse_existing_attempt(attempt_dir)
    _mkdir_private(attempt_dir)
    reservation = attempt_dir / "reservation.json"
    last_message = attempt_dir / "last.txt"
    record = CodexAttemptRecord(
        task_id=request.task_id,
        job_id=request.job_id,
        attempt=request.attempt,
        provider="gpt",
        provider_interface="GPT_WORK",
        image_path=str(image),
        image_sha256=stage.gpt.sha256,
        prompt_sha256=sha256_bytes(prompt.encode("utf-8")),
        working_directory=str(cwd),
        codex_home=str(home),
        status="reserved",
    )
    try:
        _write_exclusive(reservation, canonical_json(record).encode("utf-8"))
    except FileExistsError as exc:
        raise ReviewPolicyError("refusing to rerun a reserved Codex attempt") from exc
    runner = CodexCliRunner(
        executable=executable,
        output_dir=attempt_dir,
        timeout_seconds=timeout_seconds,
    )
    try:
        response = runner.run_staged_image(
            image=image,
            prompt=prompt,
            cwd=cwd,
            last_message=last_message,
            schema_path=None,
            codex_home=home,
        )
    except LocalizationRunError as exc:
        status: AttemptStatus = (
            "failed" if str(exc).startswith("codex exec failed") else "uncertain"
        )
        _mark(reservation, status, last_message)
        raise
    except Exception:
        _mark(reservation, "uncertain", last_message)
        raise
    _reject_command_leak(
        attempt_dir / "last.argv.txt",
        attempt_dir / "last.stdin",
        stage.grok.directory,
    )
    raw = last_message.read_bytes()
    if sha256_bytes(image_bytes) != stage.gpt.sha256:
        _mark(reservation, "uncertain", last_message)
        raise ReviewIntegrityError("staged original changed during Codex execution")
    try:
        model = validate_first_pass_output(raw, request)
    except ReviewOutputRejected:
        _mark(reservation, "invalid_output", last_message)
        raise
    _mark(reservation, "validated", last_message)
    return CodexImageTranscription(
        task_id=request.task_id,
        job_id=request.job_id,
        attempt=request.attempt,
        working_directory=cwd,
        image_path=image,
        image_sha256=stage.gpt.sha256,
        raw_output_path=last_message,
        raw_output_sha256=sha256_bytes(raw),
        output=model,
        model_id=response.model_id,
    )


def _refuse_instruction_files(cwd: Path) -> None:
    current = cwd
    while True:
        for name in ("AGENTS.md", "AGENTS.override.md"):
            path = current / name
            if path.exists():
                raise ReviewPolicyError(
                    "an instruction file is visible from the Codex working directory"
                )
        if current.parent == current:
            return
        current = current.parent


def _home_has_named(root: Path, name: str) -> bool:
    if (root / name).exists():
        return True
    for child in root.iterdir():
        if child.name == name or (
            child.is_dir() and not child.is_symlink() and (child / name).exists()
        ):
            return True
    return False


def _submitted_prompt(staged_prompt: str, request: WorkRequest) -> str:
    """Staged instructions plus the identity the model must copy.

    The contract files stay in the working directory. Their names are an
    explicit read instruction, and the identity values are also in this text
    so delivery does not depend on Codex opening a filename by itself.
    """

    pages = "".join(
        f"page_id: {page_id}\nreading_order: {index}\n"
        for index, page_id in enumerate(request.page_ids, start=1)
    )
    return (
        f"{staged_prompt}"
        "Read these files in this working directory before answering:\n"
        "work_request.json\n"
        "output_schema.json\n"
        "output_example.json\n"
        "Do not read any other file for transcription text.\n"
        "Use these exact identity values in the output:\n"
        f"task_id: {request.task_id}\n"
        f"job_id: {request.job_id}\n"
        f"attempt: {request.attempt}\n"
        f"provider_interface={request.provider_interface}\n"
        f"schema_version: {PROVIDER_OUTPUT_SCHEMA_VERSION}\n"
        f"stage: {request.stage}\n"
        f"batch_id: {request.batch_id}\n"
        f"document_id: {request.document_id}\n"
        f"source_bundle_sha256: {request.source_bundle_sha256}\n"
        f"{pages}"
        "Preserve uncertain handwriting as an unreadable span or an "
        "alternative reading.\n"
        "Do not invent letters, words, or punctuation that are not visible.\n"
        "The output contract follows.\n"
        f"{first_pass_schema_text()}"
    )


def validate_first_pass_output(raw: bytes, request: WorkRequest) -> FirstPassOutput:
    """Check raw model bytes against the existing first-pass contract.

    The bytes are not rewritten. Missing identity is not filled in, and
    transcribed text is not trimmed or replaced.
    """

    if request.provider != "gpt" or request.provider_interface != "GPT_WORK":
        raise ReviewOutputRejected(
            "invalid_label", "codex transcription accepts only the GPT work request"
        )
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ReviewOutputRejected("schema", "provider output is not JSON") from exc
    if not isinstance(payload, dict):
        raise ReviewOutputRejected("schema", "provider output is not an object")
    try:
        model = FirstPassOutput.model_validate(payload)
    except ValidationError as exc:
        missing = [
            ".".join(str(part) for part in error["loc"])
            for error in exc.errors()
            if error.get("type") == "missing"
        ]
        detail = (
            "missing mandatory fields: " + ", ".join(missing)
            if missing
            else "provider output does not match the schema"
        )
        raise ReviewOutputRejected("schema", detail) from exc
    identity = identity_from_request(request)
    for key, value in identity.items():
        if getattr(model, key) != value:
            raise ReviewOutputRejected(
                "mismatched", "provider output does not match the published task"
            )
    expected_pages = [
        (page_id, index) for index, page_id in enumerate(request.page_ids, start=1)
    ]
    actual_pages = [(page.page_id, page.reading_order) for page in model.pages]
    if actual_pages != expected_pages:
        raise ReviewOutputRejected(
            "mismatched", "pages do not match the sealed reading order"
        )
    placeholder = template_placeholder_problem(payload)
    if placeholder is not None:
        raise ReviewOutputRejected("schema", placeholder)
    try:
        require_consistent_representation(model)
    except RepresentationConsistencyError as exc:
        raise ReviewOutputRejected("schema", str(exc)) from exc
    return model


def _approved_package(
    stage: OriginalImageStage, cwd: Path, image: Path
) -> tuple[WorkRequest, str, bytes]:
    names = {path.name for path in cwd.iterdir()}
    expected = {
        image.name,
        "prompt.txt",
        "work_request.json",
        "output_schema.json",
        "output_example.json",
    }
    if names != expected or any(path.is_symlink() for path in cwd.iterdir()):
        raise ReviewIntegrityError(
            "codex working directory does not contain the instruction package"
        )
    schema_path = cwd / "output_schema.json"
    schema_bytes = schema_path.read_bytes()
    if schema_bytes != first_pass_schema_text().encode("utf-8"):
        raise ReviewIntegrityError(
            "staged output schema does not match the first-pass contract"
        )
    try:
        schema_payload = json.loads(schema_bytes)
    except json.JSONDecodeError as exc:
        raise ReviewIntegrityError(
            "staged output schema does not match the first-pass contract"
        ) from exc
    if is_json_schema_document(schema_payload):
        raise ReviewIntegrityError(
            "refusing to pass the descriptive first-pass schema to --output-schema"
        )
    request_bytes = (cwd / "work_request.json").read_bytes()
    try:
        request = WorkRequest.model_validate_json(request_bytes)
    except ValidationError as exc:
        raise ReviewIntegrityError("staged work request is not readable") from exc
    if request_bytes != canonical_json(request).encode("utf-8"):
        raise ReviewIntegrityError("staged work request does not match its bytes")
    if (
        request.provider != "gpt"
        or request.stage != "first_pass"
        or request.provider_interface != "GPT_WORK"
        or request.batch_id != stage.batch_id
        or request.document_id != stage.document_id
        or request.source_bundle_sha256 != stage.source_bundle_sha256
        or request.page_ids != [stage.page_id]
    ):
        raise ReviewIntegrityError("staged work request does not match the sealed page")
    example = (cwd / "output_example.json").read_bytes()
    if example != render_output_example(request):
        raise ReviewIntegrityError(
            "staged output example does not match the work request"
        )
    prompt_bytes = (cwd / "prompt.txt").read_bytes()
    if prompt_bytes != stage.gpt.prompt_path.read_bytes():
        raise ReviewIntegrityError("codex prompt does not match the staged prompt")
    prompt = prompt_bytes.decode("utf-8")
    required = (
        request.provider_interface,
        request.task_id,
        request.job_id,
        request.batch_id,
        str(request.document_id),
        str(request.attempt),
        request.source_bundle_sha256,
        stage.page_id,
        stage.gpt.sha256,
        "review-provider-output-v1",
    )
    package = prompt + "\n" + request_bytes.decode("utf-8")
    if any(item not in package for item in required):
        raise ReviewIntegrityError(
            "codex instruction package is missing first-pass identity"
        )
    image_bytes = image.read_bytes()
    if (
        len(image_bytes) != stage.gpt.byte_size
        or sha256_bytes(image_bytes) != stage.gpt.sha256
        or sha256_bytes(image_bytes) != stage.source_sha256
    ):
        raise ReviewIntegrityError("codex image does not match the staged original")
    if f"image_sha256: {stage.gpt.sha256}" not in prompt:
        raise ReviewIntegrityError("codex prompt does not name the staged image hash")
    return request, prompt, image_bytes


def _refuse_grok_visibility(cwd: Path, grok_directory: Path) -> None:
    grok = grok_directory.expanduser().resolve()
    if cwd == grok or grok in cwd.parents or cwd in grok.parents:
        raise ReviewPathError(
            "codex working directory contains the other provider stage"
        )
    if cwd.parent == grok.parent:
        raise ReviewPathError(
            "codex working directory contains the other provider stage"
        )
    for path in cwd.rglob("*"):
        if path.is_symlink():
            raise ReviewIntegrityError("codex working directory contains a symlink")
        resolved = path.resolve()
        if resolved == grok or grok in resolved.parents:
            raise ReviewPathError(
                "codex working directory contains the other provider stage"
            )


def _reject_command_leak(
    argv_path: Path, stdin_path: Path, grok_directory: Path
) -> None:
    text = argv_path.read_text(encoding="utf-8") + stdin_path.read_text(
        encoding="utf-8"
    )
    grok = str(grok_directory.expanduser().resolve())
    if grok in text or "--output-schema" in text or "--search" in text:
        raise ReviewIntegrityError(
            "codex command includes a forbidden schema, search, or provider path"
        )


def _capture_dir(capture_dir: Path, cwd: Path, stage: OriginalImageStage) -> Path:
    resolved = capture_dir.expanduser().resolve()
    tmp = Path("/tmp").resolve()
    if resolved != tmp and tmp not in resolved.parents:
        raise ReviewPathError("codex transcription capture must stay under /tmp")
    blocked = (
        cwd,
        stage.stage_root.expanduser().resolve(),
        stage.grok.directory.expanduser().resolve(),
    )
    for root in (*FORBIDDEN_WRITE_ROOTS, *blocked):
        forbidden = root.expanduser().resolve()
        if (
            resolved == forbidden
            or forbidden in resolved.parents
            or resolved in forbidden.parents
        ):
            raise ReviewPathError(
                "codex transcription capture overlaps a stage or protected tree"
            )
    return resolved


def _refuse_existing_attempt(attempt_dir: Path) -> None:
    if not attempt_dir.exists():
        return
    reservation = attempt_dir / "reservation.json"
    if reservation.is_file():
        raise ReviewPolicyError("refusing to rerun a reserved Codex attempt")
    raise ReviewIntegrityError("interrupted Codex attempt reservation is present")


def _mark(reservation: Path, status: AttemptStatus, raw: Path) -> None:
    payload = CodexAttemptRecord.model_validate_json(reservation.read_bytes())
    raw_path = payload.raw_output_path
    raw_hash = payload.raw_output_sha256
    if raw.is_file():
        data = raw.read_bytes()
        raw_path = str(raw)
        raw_hash = sha256_bytes(data)
    updated = payload.model_copy(
        update={
            "status": status,
            "raw_output_path": raw_path,
            "raw_output_sha256": raw_hash,
        }
    )
    _replace_private(reservation, canonical_json(updated).encode("utf-8"))


def _mkdir_private(path: Path) -> None:
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(path, 0o700)


def _write_exclusive(path: Path, payload: bytes) -> None:
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    fd = os.open(path, flags, 0o600)
    try:
        os.fchmod(fd, 0o600)
        _write_all(fd, payload)
    finally:
        os.close(fd)


def _replace_private(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    fd = os.open(temporary, flags, 0o600)
    try:
        os.fchmod(fd, 0o600)
        _write_all(fd, payload)
    finally:
        os.close(fd)
    os.replace(temporary, path)
    os.chmod(path, 0o600)


def _write_all(fd: int, payload: bytes) -> None:
    view = memoryview(payload)
    while view:
        written = os.write(fd, view)
        if written <= 0:
            raise ReviewIntegrityError("incomplete Codex attempt record")
        view = view[written:]
