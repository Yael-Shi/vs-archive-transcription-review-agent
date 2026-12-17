"""Provision one Codex thread and one Grok bot for one desktop role.

The first pass has one pair per document. Each challenge round has its own
pair. Ready resources for that role are reused on resume. Uncertain creation
outcomes never create again and never proceed to dispatch. The Codex
bootstrap thread remains only the create_thread source.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from transcription_review_agent.codex_desktop.thread_create import (
    CodexThreadCreator,
    ThreadCreationRequest,
    bootstrap_prompt,
    creation_request_id as codex_creation_request_id,
)
from transcription_review_agent.desktop_orchestration.resources import (
    DocumentResourceStore,
    DocumentResources,
    ProviderResource,
    resources_path,
)
from transcription_review_agent.grok_desktop.create_bot import (
    BotCreationRequest,
    GrokBotCreator,
    document_bot_name,
)
from transcription_review_agent.grok_desktop.registry import (
    DuplicateResourceError,
    ResourceKind,
    ResourceRegistry,
)
from transcription_review_agent.review.errors import (
    ReviewPathError,
    ReviewPolicyError,
    ReviewUsageError,
)
from transcription_review_agent.review.paths import document_root

ProvisionOutcome = Literal["ready", "blocked", "uncertain", "error"]


@dataclass(frozen=True, slots=True)
class ProvisionReport:
    resources: DocumentResources
    outcome: ProvisionOutcome
    reason: str = ""
    created: tuple[str, ...] = ()

    def to_public_dict(self) -> dict[str, object]:
        return {
            "outcome": self.outcome,
            "reason": self.reason,
            "created": list(self.created),
            "resources": self.resources.to_json(),
        }


@dataclass(frozen=True, slots=True)
class ProvisioningAdapters:
    """Optional live creators. Tests inject fakes; absent means skip that side."""

    codex: CodexThreadCreator | None = None
    grok: GrokBotCreator | None = None
    ownership_registry: ResourceRegistry | None = None


def provision_document_resources(
    *,
    batch_id: str,
    document_id: int,
    store_root: Path,
    providers: tuple[str, ...] | list[str],
    adapters: ProvisioningAdapters,
    codex_title: str | None = None,
    codex_source_thread_id: str = "",
    grok_bot_name: str | None = None,
    stage: str = "first_pass",
    round_index: int = 0,
    attempt: int = 1,
) -> ProvisionReport:
    """Ensure each requested provider has a ready resource for this role.

    Does not open a review ledger entry and does not send a transcription task.
    ``stage="challenge"`` writes a round-specific file and leaves the
    first-pass file untouched.
    """

    if not providers:
        raise ReviewUsageError("at least one provider is required")
    unknown = sorted({item for item in providers if item not in {"gpt", "grok"}})
    if unknown:
        raise ReviewUsageError(f"unknown providers: {', '.join(unknown)}")
    if stage not in {"first_pass", "challenge"}:
        raise ReviewUsageError("desktop resources cover first_pass and challenge")
    if stage == "challenge" and round_index < 1:
        raise ReviewUsageError("challenge resource round is invalid")
    if stage == "first_pass" and round_index != 0:
        raise ReviewUsageError("first-pass resources are not round-scoped")
    if attempt < 1:
        raise ReviewUsageError("resource attempt is invalid")
    if attempt > 1 and (stage != "first_pass" or set(providers) != {"grok"}):
        raise ReviewUsageError("a later attempt provisions only a grok bot")

    store = DocumentResourceStore(
        resources_path(
            store_root,
            batch_id,
            document_id,
            stage=stage,
            round_index=round_index,
            attempt=attempt,
        )
    )
    current = store.load() or DocumentResources(
        batch_id=batch_id,
        document_id=document_id,
        codex=ProviderResource(status="absent"),
        grok=ProviderResource(status="absent"),
    )
    if current.batch_id != batch_id or current.document_id != document_id:
        raise ReviewPolicyError("resource store belongs to another document")

    created: list[str] = []
    codex = current.codex
    grok = current.grok

    if "gpt" in providers:
        codex, made = _ensure_codex(
            current=codex,
            batch_id=batch_id,
            document_id=document_id,
            creator=adapters.codex,
            title=codex_title,
            source_thread_id=codex_source_thread_id,
            registry=adapters.ownership_registry,
            stage=stage,
            round_index=round_index,
        )
        if made:
            created.append("gpt")
        current = DocumentResources(
            batch_id=batch_id,
            document_id=document_id,
            codex=codex,
            grok=grok,
        )
        store.save(current)
        if codex.status != "ready":
            return ProvisionReport(
                resources=current,
                outcome=_map(codex.status),
                reason=codex.reason or "codex resource not ready",
                created=tuple(created),
            )

    if "grok" in providers:
        grok, made = _ensure_grok(
            current=grok,
            batch_id=batch_id,
            document_id=document_id,
            creator=adapters.grok,
            bot_name=grok_bot_name,
            stage=stage,
            round_index=round_index,
            attempt=attempt,
        )
        if made:
            created.append("grok")
        current = DocumentResources(
            batch_id=batch_id,
            document_id=document_id,
            codex=codex,
            grok=grok,
        )
        store.save(current)
        if grok.status != "ready":
            return ProvisionReport(
                resources=current,
                outcome=_map(grok.status),
                reason=grok.reason or "grok resource not ready",
                created=tuple(created),
            )

    return ProvisionReport(
        resources=current,
        outcome="ready",
        reason="ready",
        created=tuple(created),
    )


def _ensure_codex(
    *,
    current: ProviderResource,
    batch_id: str,
    document_id: int,
    creator: CodexThreadCreator | None,
    title: str | None,
    source_thread_id: str,
    registry: ResourceRegistry | None,
    stage: str,
    round_index: int,
) -> tuple[ProviderResource, bool]:
    if current.status == "ready" and current.provider_id:
        return current, False
    if current.status in {"uncertain", "blocked"}:
        return current, False
    if creator is None:
        return (
            ProviderResource(
                status="error",
                reason="codex thread creator is not configured",
            ),
            False,
        )
    request_id = current.request_id or _codex_request_id(
        batch_id, document_id, stage, round_index
    )
    thread_title = title or _codex_title(batch_id, document_id, stage, round_index)
    role = "" if stage == "first_pass" else f"challenge round {round_index}"
    result = creator.create(
        ThreadCreationRequest(
            request_id=request_id,
            title=thread_title,
            prompt=bootstrap_prompt(
                request_id=request_id,
                batch_id=batch_id,
                document_id=document_id,
                role=role,
            ),
            source_thread_id=source_thread_id,
        )
    )
    resource = ProviderResource(
        status=_creation_status(result.status),
        request_id=result.request_id,
        provider_id=result.thread_id,
        display_name=thread_title,
        host_id=result.host_id,
        ownership_evidence=result.ownership_evidence,
        reason=result.reason,
    )
    if resource.status == "ready" and registry is not None:
        _record_codex_ownership(
            registry,
            batch_id=batch_id,
            document_id=document_id,
            thread_id=resource.provider_id,
            evidence=resource.ownership_evidence or f"create_thread {request_id}",
            stage=stage,
            round_index=round_index,
        )
    return resource, resource.status == "ready" and not result.replayed


def _record_codex_ownership(
    registry: ResourceRegistry,
    *,
    batch_id: str,
    document_id: int,
    thread_id: str,
    evidence: str,
    stage: str,
    round_index: int,
) -> None:
    local_id = _codex_local_id(batch_id, document_id, stage, round_index)
    try:
        registry.register_owned(
            local_id=local_id,
            provider="codex",
            kind=ResourceKind.CODEX_THREAD,
            provider_id=thread_id,
            ownership_evidence=evidence,
            source_document_id=str(document_id),
        )
    except DuplicateResourceError:
        existing = registry.get(local_id)
        if (
            existing.kind is not ResourceKind.CODEX_THREAD
            or existing.provider_id != thread_id
            or existing.source_document_id != str(document_id)
        ):
            raise


def _ensure_grok(
    *,
    current: ProviderResource,
    batch_id: str,
    document_id: int,
    creator: GrokBotCreator | None,
    bot_name: str | None,
    stage: str,
    round_index: int,
    attempt: int,
) -> tuple[ProviderResource, bool]:
    if current.status == "ready" and current.provider_id:
        return current, False
    followup = creator is not None and creator.retry_authorized
    if current.status in {"uncertain", "blocked"} and not followup:
        return current, False
    if creator is None:
        return (
            ProviderResource(
                status="error",
                reason="grok bot creator is not configured",
            ),
            False,
        )
    request_id = current.request_id or _grok_request_id(
        batch_id, document_id, stage, round_index, attempt
    )
    name = bot_name or _grok_name(batch_id, document_id, stage, round_index, attempt)
    result = creator.create(
        BotCreationRequest(
            request_id=request_id,
            bot_name=name,
            source_document_id=str(document_id),
            local_id=_grok_local_id(batch_id, document_id, stage, round_index, attempt),
        )
    )
    resource = ProviderResource(
        status=_creation_status(result.status),
        request_id=result.request_id,
        provider_id=result.agent_id,
        display_name=result.bot_name or name,
        ownership_evidence=result.ownership_evidence,
        reason=result.reason,
    )
    return resource, resource.status == "ready" and not result.replayed


def _role_suffix(stage: str, round_index: int) -> str:
    if stage == "first_pass":
        return ""
    return f"-challenge-r{round_index:02d}"


def _codex_request_id(
    batch_id: str, document_id: int, stage: str, round_index: int
) -> str:
    if stage == "first_pass":
        return codex_creation_request_id(batch_id, document_id)
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in batch_id)
    return f"create.{safe}.{document_id}.challenge.r{round_index:02d}"


def _grok_request_id(
    batch_id: str,
    document_id: int,
    stage: str,
    round_index: int,
    attempt: int = 1,
) -> str:
    suffix = _role_suffix(stage, round_index) + _attempt_suffix(attempt)
    return f"create-grok-{batch_id}-{document_id}{suffix}"


def _codex_local_id(
    batch_id: str, document_id: int, stage: str, round_index: int
) -> str:
    return f"codex-thread-{batch_id}-{document_id}{_role_suffix(stage, round_index)}"


def _grok_local_id(
    batch_id: str,
    document_id: int,
    stage: str,
    round_index: int,
    attempt: int = 1,
) -> str:
    return (
        f"grok-bot-{batch_id}-{document_id}"
        f"{_role_suffix(stage, round_index)}{_attempt_suffix(attempt)}"
    )


def _codex_title(batch_id: str, document_id: int, stage: str, round_index: int) -> str:
    title = f"VS Archive {batch_id} document {document_id}"
    if stage == "first_pass":
        return title
    return f"{title} challenge r{round_index:02d}"


def _attempt_suffix(attempt: int) -> str:
    if attempt < 1:
        raise ReviewUsageError("resource attempt is invalid")
    if attempt == 1:
        return ""
    return f"-a{attempt:02d}"


def _grok_name(
    batch_id: str,
    document_id: int,
    stage: str,
    round_index: int,
    attempt: int = 1,
) -> str:
    if stage == "first_pass":
        base = document_bot_name(batch_id, document_id)
    else:
        base = f"VS Archive {batch_id} doc {document_id} challenge r{round_index:02d}"
    if attempt == 1:
        return base[:72]
    suffix = f" a{attempt:02d}"
    return f"{base[: 72 - len(suffix)]}{suffix}"


def published_first_pass_attempt(
    reviews_dir: Path, batch_id: str, document_id: int, provider: str
) -> int:
    """Attempt on the published first-pass task. Missing work is attempt 1."""

    try:
        root = document_root(reviews_dir, batch_id, document_id)
    except ReviewPathError:
        return 1
    path = root / "first_pass" / "tasks" / provider / "work_request.json"
    if not path.is_file():
        return 1
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ReviewPolicyError("published first-pass attempt is invalid")
    attempt = payload.get("attempt", 1)
    if not isinstance(attempt, int) or isinstance(attempt, bool) or attempt < 1:
        raise ReviewPolicyError("published first-pass attempt is invalid")
    return attempt


def provision_later_grok_attempt(
    *,
    batch_id: str,
    document_id: int,
    store_root: Path,
    attempt: int,
    adapters: ProvisioningAdapters,
    grok_bot_name: str | None = None,
) -> tuple[ProviderResource, ProvisionReport]:
    """Provision one fresh Grok bot for a later first-pass attempt.

    The original ready bot stays in the first-pass resource file. A second
    call reuses the later bot and does not create another.
    """

    if attempt < 2:
        raise ReviewUsageError("a later grok bot is only for a later attempt")
    original_path = resources_path(store_root, batch_id, document_id)
    original = DocumentResourceStore(original_path).load()
    if (
        original is None
        or original.grok.status != "ready"
        or not original.grok.provider_id
        or not original.grok.display_name
    ):
        raise ReviewPolicyError("the original grok bot is not ready")
    before = original_path.read_bytes()
    report = provision_document_resources(
        batch_id=batch_id,
        document_id=document_id,
        store_root=store_root,
        providers=("grok",),
        adapters=adapters,
        grok_bot_name=grok_bot_name,
        attempt=attempt,
    )
    if original_path.read_bytes() != before:
        raise ReviewPolicyError("the original grok bot record changed")
    if (
        report.outcome == "ready"
        and report.resources.grok.provider_id == original.grok.provider_id
    ):
        raise ReviewPolicyError("later grok attempt reused the occupied bot")
    return original.grok, report


def _creation_status(
    status: str,
) -> Literal["ready", "uncertain", "error", "blocked"]:
    if status == "ready":
        return "ready"
    if status == "blocked":
        return "blocked"
    if status == "error":
        return "error"
    return "uncertain"


def _map(status: str) -> ProvisionOutcome:
    if status == "ready":
        return "ready"
    if status == "blocked":
        return "blocked"
    if status == "error":
        return "error"
    return "uncertain"
