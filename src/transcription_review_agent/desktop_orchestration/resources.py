"""Durable Desktop resource binding.

One Codex thread and one Grok bot are recorded for a document's first pass.
A challenge round records its own pair in a separate file. Ready records are
reused when that same role is resumed. Uncertain records block dispatch.
An error is retried only when the creation journal has marked that attempt
as not submitted and the operator authorizes one new attempt.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

SCHEMA = "desktop-document-resources-v1"
ProviderStatus = Literal["absent", "ready", "uncertain", "error", "blocked"]


@dataclass(frozen=True, slots=True)
class ProviderResource:
    status: ProviderStatus
    request_id: str = ""
    provider_id: str = ""
    display_name: str = ""
    host_id: str = ""
    ownership_evidence: str = ""
    reason: str = ""

    def to_json(self) -> dict[str, object]:
        return {
            "status": self.status,
            "request_id": self.request_id,
            "provider_id": self.provider_id,
            "display_name": self.display_name,
            "host_id": self.host_id,
            "ownership_evidence": self.ownership_evidence,
            "reason": self.reason,
        }

    @classmethod
    def from_json(cls, payload: object) -> ProviderResource:
        if payload is None:
            return cls(status="absent")
        if not isinstance(payload, dict):
            raise ValueError("provider resource is invalid")
        status = payload.get("status", "absent")
        if status not in {"absent", "ready", "uncertain", "error", "blocked"}:
            raise ValueError("provider resource status is invalid")
        return cls(
            status=status,  # type: ignore[arg-type]
            request_id=str(payload.get("request_id") or ""),
            provider_id=str(payload.get("provider_id") or ""),
            display_name=str(payload.get("display_name") or ""),
            host_id=str(payload.get("host_id") or ""),
            ownership_evidence=str(payload.get("ownership_evidence") or ""),
            reason=str(payload.get("reason") or ""),
        )


@dataclass(frozen=True, slots=True)
class DocumentResources:
    batch_id: str
    document_id: int
    codex: ProviderResource
    grok: ProviderResource

    def to_json(self) -> dict[str, object]:
        return {
            "schema_version": SCHEMA,
            "batch_id": self.batch_id,
            "document_id": self.document_id,
            "codex": self.codex.to_json(),
            "grok": self.grok.to_json(),
        }

    @classmethod
    def from_json(cls, payload: dict[str, object]) -> DocumentResources:
        if payload.get("schema_version") != SCHEMA:
            raise ValueError("document resources schema is invalid")
        document_id = payload.get("document_id")
        if not isinstance(document_id, int):
            raise ValueError("document_id is invalid")
        return cls(
            batch_id=str(payload["batch_id"]),
            document_id=document_id,
            codex=ProviderResource.from_json(payload.get("codex")),
            grok=ProviderResource.from_json(payload.get("grok")),
        )


class DocumentResourceStore:
    """One resources file per document. First write of a field wins on resume."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> DocumentResources | None:
        if not self.path.is_file():
            return None
        if self.path.is_symlink():
            raise ValueError("document resources path must be a regular file")
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("document resources is not an object")
        return DocumentResources.from_json(payload)

    def save(self, resources: DocumentResources) -> None:
        existing = self.load()
        if existing is not None:
            if (
                existing.batch_id != resources.batch_id
                or existing.document_id != resources.document_id
            ):
                raise ValueError("document resources identity mismatch")
            # Ready identities never change under the same document file.
            for label, before, after in (
                ("codex", existing.codex, resources.codex),
                ("grok", existing.grok, resources.grok),
            ):
                if before.status == "ready" and after.status == "ready":
                    if before.provider_id != after.provider_id:
                        raise ValueError(f"{label} provider id changed")
                    if before.request_id and before.request_id != after.request_id:
                        raise ValueError(f"{label} creation request id changed")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        temporary.write_text(
            json.dumps(resources.to_json(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.path)


def resources_path(
    root: Path,
    batch_id: str,
    document_id: int,
    *,
    stage: str = "first_pass",
    round_index: int = 0,
    attempt: int = 1,
) -> Path:
    """Path of one role's resource file.

    The first-pass path stays ``{batch}.document-{id}.resources.json``. A
    challenge round uses a sibling file and does not rewrite the first pass.
    A later Grok first-pass attempt uses its own sibling and leaves the
    original bot record in place.
    """

    if attempt < 1:
        raise ValueError("resource attempt is invalid")
    if stage == "first_pass":
        if round_index != 0:
            raise ValueError("first-pass resources are not round-scoped")
        suffix = "" if attempt == 1 else f".grok-a{attempt:02d}"
    elif stage == "challenge":
        if attempt != 1:
            raise ValueError("challenge resources are not attempt-scoped")
        if round_index < 1:
            raise ValueError("challenge resource round is invalid")
        suffix = f".challenge-r{round_index:02d}"
    else:
        raise ValueError("desktop resources cover first_pass and challenge")
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "-" for ch in batch_id)
    return root / f"{safe}.document-{document_id}{suffix}.resources.json"
