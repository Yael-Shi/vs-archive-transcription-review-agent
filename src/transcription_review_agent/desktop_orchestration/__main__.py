"""One command: advance a sealed document through both desktop providers.

``python -m transcription_review_agent.desktop_orchestration run ...``
provisions one Codex thread and one private Grok bot per document for the
first pass, and a separate pair for each challenge round, when those
resources are not already bound. It then registers first-pass tasks, sends
each missing task once, accepts valid replies, compares, publishes and sends
challenges, reconciles, and writes the pending human-review page. It stops
there. It has no closure, finalize, or publish option.

Importing this module launches nothing. A run that would contact Desktop
refuses unless ``DESKTOP_DISPATCH_CONFIRM=1`` is set. Automatic resource
creation also needs ``DESKTOP_RESOURCE_CONFIRM=1``. Selecting Grok also needs
``GROK_ISO_CONFIRM=1`` and ``GROK_IMAGE_SUBMIT=1``. A proven pre-submission
Grok failure is retried only when ``GROK_CREATION_RETRY_CONFIRM=1``.
Historical reservations are reconciled only by ``reconcile-grok-creation``,
which never starts a provider session.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from transcription_review_agent.codex_desktop.client import CodexDesktopClient
from transcription_review_agent.codex_desktop.journal import (
    AttemptJournal,
    JournalError,
)
from transcription_review_agent.codex_desktop.pipe import PowershellCodexTransport
from transcription_review_agent.codex_desktop.thread_create import (
    CodexThreadCreator,
    ThreadCreationJournal,
)
from transcription_review_agent.desktop_orchestration.provisioning import (
    ProvisioningAdapters,
    provision_document_resources,
    provision_later_grok_attempt,
    published_first_pass_attempt,
)
from transcription_review_agent.desktop_orchestration.resources import (
    DocumentResourceStore,
    DocumentResources,
    ProviderResource,
    resources_path,
)
from transcription_review_agent.desktop_orchestration.senders import (
    CodexDesktopSender,
    GrokDesktopSender,
)
from transcription_review_agent.errors import BundleVerificationError
from transcription_review_agent.grok_desktop.adapter import DesktopPaths, live_adapter
from transcription_review_agent.grok_desktop.create_bot import (
    BotCreationJournal,
    BotCreationRequest,
    GrokBotCreator,
)
from transcription_review_agent.grok_desktop.profile import ProfileError
from transcription_review_agent.grok_desktop.registry import ResourceRegistry
from transcription_review_agent.review.controller import ReviewController
from transcription_review_agent.review.desktop_dispatch import DesktopSender
from transcription_review_agent.review.desktop_e2e import preflight_desktop_document
from transcription_review_agent.review.document_run import (
    advance_document,
    run_payload,
)
from transcription_review_agent.review.errors import ReviewError, ReviewPolicyError

_DEFAULT_PROFILE = r"C:\Users\User\AppData\Local\Grok Bot Isolated Pilot"
_DEFAULT_EXE = r"C:\Users\User\AppData\Local\Programs\Grok Bot\Grok Bot.exe"
_DEFAULT_LIVE = r"C:\Users\User\.grokbot\settings.json"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="desktop-orchestration")
    commands = parser.add_subparsers(dest="operation", required=True)
    run = commands.add_parser("run")
    _add_run_arguments(run)
    reconcile = commands.add_parser("reconcile-grok-creation")
    _add_reconcile_arguments(reconcile)
    stop = commands.add_parser("emergency-stop")
    stop.add_argument("--run-dir", required=True, type=Path)
    stop.add_argument("--grok-log", type=Path)
    resume = commands.add_parser("supervised-resume")
    resume.add_argument("--run-dir", required=True, type=Path)
    resume.add_argument("--run-id", required=True)
    resume.add_argument("--confirm", action="store_true")
    for name in ("quarantine-inspect", "quarantine-accept", "quarantine-reject"):
        command = commands.add_parser(name)
        command.add_argument("--preservation-dir", required=True, type=Path)
        command.add_argument("--task-dir", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        if name != "quarantine-inspect":
            command.add_argument("--confirm", action="store_true")
    return parser


def _add_run_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--batches-dir", required=True, type=Path)
    parser.add_argument("--reviews-dir", required=True, type=Path)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--document-id", required=True, type=int)
    parser.add_argument("--queue-root", required=True)
    parser.add_argument("--preservation-dir", required=True, type=Path)
    parser.add_argument("--packet-dir", required=True, type=Path)
    parser.add_argument("--mount-root", type=Path)
    parser.add_argument(
        "--providers",
        nargs="+",
        choices=("gpt", "grok"),
        default=["gpt", "grok"],
    )
    parser.add_argument(
        "--resource-dir",
        type=Path,
        help="directory for per-document resource bindings and creation journals",
    )
    parser.add_argument("--codex-thread-id")
    parser.add_argument(
        "--codex-bootstrap-thread-id",
        help="existing Codex conversation used only as the create_thread source",
    )
    parser.add_argument("--codex-journal", type=Path)
    parser.add_argument("--codex-workspace")
    parser.add_argument("--codex-timeout-s", type=float, default=600.0)
    parser.add_argument("--grok-agent-id")
    parser.add_argument("--grok-bot-name")
    parser.add_argument("--grok-registry", type=Path)
    parser.add_argument("--grok-diagnostics", type=Path)
    parser.add_argument("--grok-log", type=Path)
    parser.add_argument("--grok-profile", type=Path, default=Path(_DEFAULT_PROFILE))
    parser.add_argument("--grok-exe", type=Path, default=Path(_DEFAULT_EXE))
    parser.add_argument("--grok-live-settings", type=Path, default=Path(_DEFAULT_LIVE))
    parser.add_argument("--grok-timeout-s", type=float, default=300.0)
    parser.add_argument(
        "--supervised-run",
        help="authorize this process for one supervised run id; omitted runs stay blocked",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="directory for the supervised authorization and emergency stop; defaults to --preservation-dir",
    )


def _add_reconcile_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--journal", required=True, type=Path)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--document-id", required=True, type=int)
    parser.add_argument("--request-id", required=True)
    parser.add_argument("--bot-name", required=True)
    parser.add_argument(
        "--stage", choices=("first_pass", "challenge"), default="challenge"
    )
    parser.add_argument("--round-index", type=int, default=1)
    parser.add_argument("--rationale", required=True)
    parser.add_argument("--confirm-presubmission", action="store_true")


def _needs_provision(args: argparse.Namespace) -> bool:
    if "gpt" in args.providers and not args.codex_thread_id:
        return True
    if "grok" in args.providers and (not args.grok_agent_id or not args.grok_bot_name):
        return True
    return False


def _refusal(args: argparse.Namespace, env: dict[str, str]) -> str | None:
    if env.get("DESKTOP_DISPATCH_CONFIRM") != "1":
        return "live dispatch not confirmed"
    if "grok" in args.providers:
        if env.get("GROK_ISO_CONFIRM") != "1":
            return "grok launch not confirmed"
        if env.get("GROK_IMAGE_SUBMIT") != "1":
            return "grok image submit not authorized"
    if _needs_provision(args):
        if env.get("DESKTOP_RESOURCE_CONFIRM") != "1":
            return "desktop resource creation not confirmed"
        if args.resource_dir is None:
            return "automatic provisioning needs --resource-dir"
        if "gpt" in args.providers and not args.codex_thread_id:
            if args.codex_journal is None:
                return "codex needs an attempt journal"
            if not (args.codex_bootstrap_thread_id or "").strip():
                return "codex needs a bootstrap thread id"
        if "grok" in args.providers and (
            args.grok_registry is None
            or args.grok_diagnostics is None
            or args.grok_log is None
        ):
            return "grok needs registry, diagnostics, and log"
        return None
    if "grok" in args.providers:
        needed = (
            args.grok_agent_id,
            args.grok_bot_name,
            args.grok_registry,
            args.grok_diagnostics,
            args.grok_log,
        )
        if any(item is None for item in needed):
            return "grok needs agent id, bot name, registry, diagnostics, and log"
    if "gpt" in args.providers and (
        not args.codex_thread_id or args.codex_journal is None
    ):
        return "codex needs a thread id and an attempt journal"
    return None


def _ready(resource: ProviderResource) -> bool:
    return resource.status == "ready" and bool(resource.provider_id)


def _bind_recorded_resources(args: argparse.Namespace) -> None:
    """Align operator ids with the recorded thread and bot before any create.

    A supplied id or bot name that disagrees with a ready record fails here.
    A missing Grok display name is taken from that record. Nothing is created.
    """

    if args.resource_dir is None:
        return
    path = resources_path(args.resource_dir, args.batch_id, args.document_id)
    store = DocumentResourceStore(path)
    current = store.load()
    if current is not None and (
        current.batch_id != args.batch_id or current.document_id != args.document_id
    ):
        raise ReviewPolicyError("resource store belongs to another document")
    codex = current.codex if current is not None else ProviderResource(status="absent")
    grok = current.grok if current is not None else ProviderResource(status="absent")
    changed = False
    if "gpt" in args.providers:
        codex, updated = _bind_codex(args, codex)
        changed = changed or updated
    if "grok" in args.providers:
        grok, updated = _bind_grok(args, grok)
        changed = changed or updated
    if changed:
        store.save(
            DocumentResources(
                batch_id=args.batch_id,
                document_id=args.document_id,
                codex=codex,
                grok=grok,
            )
        )


def _bind_codex(
    args: argparse.Namespace, codex: ProviderResource
) -> tuple[ProviderResource, bool]:
    supplied = args.codex_thread_id or ""
    if _ready(codex):
        if supplied and supplied != codex.provider_id:
            raise ReviewError(
                "codex thread id conflicts with the recorded document resource"
            )
        if not supplied:
            args.codex_thread_id = codex.provider_id
        return codex, False
    if supplied and codex.status in {"uncertain", "blocked"}:
        raise ReviewError("codex resource is unresolved; refusing to bind a thread id")
    if not supplied:
        return codex, False
    return (
        ProviderResource(
            status="ready",
            provider_id=supplied,
            request_id="manual",
            ownership_evidence="operator-supplied thread id",
        ),
        True,
    )


def _bind_grok(
    args: argparse.Namespace, grok: ProviderResource
) -> tuple[ProviderResource, bool]:
    supplied_id = args.grok_agent_id or ""
    supplied_name = args.grok_bot_name or ""
    if _ready(grok):
        if supplied_id and supplied_id != grok.provider_id:
            raise ReviewError(
                "grok agent id conflicts with the recorded document resource"
            )
        if supplied_name and grok.display_name and supplied_name != grok.display_name:
            raise ReviewError(
                "grok bot name conflicts with the recorded document resource"
            )
        if not supplied_id:
            args.grok_agent_id = grok.provider_id
        if not supplied_name:
            if not grok.display_name:
                raise ReviewError(
                    "grok bot name is missing and the recorded resource has none"
                )
            args.grok_bot_name = grok.display_name
        return grok, False
    if (supplied_id or supplied_name) and grok.status in {"uncertain", "blocked"}:
        raise ReviewError("grok resource is unresolved; refusing to bind another bot")
    if supplied_id and not supplied_name:
        raise ReviewError(
            "grok bot name is missing and no recorded resource supplies it"
        )
    if not supplied_id:
        return grok, False
    return (
        ProviderResource(
            status="ready",
            provider_id=supplied_id,
            display_name=supplied_name,
            request_id="manual",
            ownership_evidence="operator-supplied bot id",
        ),
        True,
    )


def _provision_later_grok(args: argparse.Namespace) -> dict[str, object] | None:
    """Bind a fresh Grok bot when the published first pass is past attempt 1.

    The original bot stays recorded and is named as occupied so an unsent
    prior-turn refusal can be reserved again for the new bot only.
    """

    if "grok" not in args.providers or args.resource_dir is None:
        return None
    attempt = published_first_pass_attempt(
        args.reviews_dir, args.batch_id, args.document_id, "grok"
    )
    if attempt < 2:
        return None
    sibling = resources_path(
        args.resource_dir, args.batch_id, args.document_id, attempt=attempt
    )
    current = DocumentResourceStore(sibling).load()
    ready = (
        current is not None
        and current.grok.status == "ready"
        and bool(current.grok.provider_id)
    )
    if not ready:
        if os.environ.get("DESKTOP_RESOURCE_CONFIRM") != "1":
            raise ReviewError("desktop resource creation not confirmed")
        if (
            args.grok_registry is None
            or args.grok_diagnostics is None
            or args.grok_log is None
        ):
            raise ReviewError("grok needs registry, diagnostics, and log")
    _original, report = provision_later_grok_attempt(
        batch_id=args.batch_id,
        document_id=args.document_id,
        store_root=args.resource_dir,
        attempt=attempt,
        adapters=_provision_adapters(args, codex=False, grok=not ready),
    )
    if report.outcome != "ready":
        raise ReviewError(f"resource provisioning {report.outcome}: {report.reason}")
    args.grok_occupied_agent_id = _original.provider_id
    args.grok_occupied_bot_name = _original.display_name
    args.grok_agent_id = report.resources.grok.provider_id
    args.grok_bot_name = report.resources.grok.display_name
    return report.to_public_dict()


def provision_if_needed(args: argparse.Namespace) -> dict[str, object]:
    """Create or reuse document resources before any transcription send."""

    _bind_recorded_resources(args)
    later = _provision_later_grok(args)
    if not _needs_provision(args):
        if later is not None:
            return later
        return {"outcome": "ready", "reason": "manual_resources", "created": []}
    assert args.resource_dir is not None
    report = provision_document_resources(
        batch_id=args.batch_id,
        document_id=args.document_id,
        store_root=args.resource_dir,
        providers=tuple(args.providers),
        adapters=_provision_adapters(
            args,
            codex="gpt" in args.providers and not args.codex_thread_id,
            grok="grok" in args.providers
            and (not args.grok_agent_id or not args.grok_bot_name),
        ),
        grok_bot_name=args.grok_bot_name,
        codex_source_thread_id=args.codex_bootstrap_thread_id or "",
    )
    if report.outcome != "ready":
        raise ReviewError(f"resource provisioning {report.outcome}: {report.reason}")
    # Fill args so senders bind to the provisioned identities.
    if "gpt" in args.providers and not args.codex_thread_id:
        args.codex_thread_id = report.resources.codex.provider_id
    if "grok" in args.providers and not args.grok_agent_id:
        args.grok_agent_id = report.resources.grok.provider_id
        args.grok_bot_name = report.resources.grok.display_name
    return report.to_public_dict()


def build_senders(
    args: argparse.Namespace,
    *,
    codex_thread_id: str | None = None,
    grok_agent_id: str | None = None,
    grok_bot_name: str | None = None,
    occupied_agent_id: str | None = None,
    occupied_bot_name: str | None = None,
) -> dict[str, DesktopSender]:
    """Construct the live senders. No application is contacted until a send."""

    thread_id = args.codex_thread_id if codex_thread_id is None else codex_thread_id
    agent_id = args.grok_agent_id if grok_agent_id is None else grok_agent_id
    bot_name = args.grok_bot_name if grok_bot_name is None else grok_bot_name
    if occupied_agent_id is None:
        occupied_agent_id = getattr(args, "grok_occupied_agent_id", "") or ""
    if occupied_bot_name is None:
        occupied_bot_name = getattr(args, "grok_occupied_bot_name", "") or ""
    senders: dict[str, DesktopSender] = {}
    if "gpt" in args.providers:
        senders["gpt"] = CodexDesktopSender(
            CodexDesktopClient(
                PowershellCodexTransport(),
                AttemptJournal(args.codex_journal),
                completion_timeout_s=args.codex_timeout_s,
            ),
            thread_id=thread_id,
            workspace=args.codex_workspace,
        )
    if "grok" in args.providers:
        senders["grok"] = GrokDesktopSender(
            live_adapter(
                DesktopPaths(
                    profile_dir=args.grok_profile,
                    exe_path=args.grok_exe,
                    live_settings=args.grok_live_settings,
                    registry_path=args.grok_registry,
                    diagnostics_dir=args.grok_diagnostics,
                    log_path=args.grok_log,
                ),
                poll_timeout=args.grok_timeout_s,
            ),
            agent_id=agent_id,
            bot_name=bot_name,
            occupied_agent_id=occupied_agent_id,
            occupied_bot_name=occupied_bot_name,
        )
    return senders


def _provision_adapters(
    args: argparse.Namespace, *, codex: bool, grok: bool
) -> ProvisioningAdapters:
    ownership = ResourceRegistry(args.grok_registry) if args.grok_registry else None
    codex_creator = None
    grok_creator = None
    if codex:
        codex_creator = CodexThreadCreator(
            PowershellCodexTransport(),
            ThreadCreationJournal(args.resource_dir / "codex-thread-creation.json"),
        )
    if grok:
        from transcription_review_agent.grok_desktop.transport import (
            PowershellCdpSession,
            host_command,
        )

        paths = DesktopPaths(
            profile_dir=args.grok_profile,
            exe_path=args.grok_exe,
            live_settings=args.grok_live_settings,
            registry_path=args.grok_registry,
            diagnostics_dir=args.grok_diagnostics,
            log_path=args.grok_log,
        )

        def open_session() -> PowershellCdpSession:
            return PowershellCdpSession(
                host_command(
                    profile_dir=paths.profile_dir,
                    exe_path=paths.exe_path,
                    live_settings=paths.live_settings,
                    log_path=paths.log_path,
                )
            )

        grok_creator = GrokBotCreator(
            open_session=open_session,
            journal=BotCreationJournal(args.resource_dir / "grok-bot-creation.json"),
            registry=ResourceRegistry(args.grok_registry),
            retry_authorized=os.environ.get("GROK_CREATION_RETRY_CONFIRM") == "1",
        )
    return ProvisioningAdapters(
        codex=codex_creator,
        grok=grok_creator,
        ownership_registry=ownership,
    )


def challenge_senders_for(
    args: argparse.Namespace, round_index: int
) -> dict[str, DesktopSender]:
    """Bind challenge senders to this round's recorded resources.

    Creates the round's conversations only when that record is not already
    ready. The first-pass resource file is not opened.
    """

    if args.resource_dir is None:
        raise ReviewError("challenge resources need --resource-dir")
    path = resources_path(
        args.resource_dir,
        args.batch_id,
        args.document_id,
        stage="challenge",
        round_index=round_index,
    )
    current = DocumentResourceStore(path).load()
    codex = current.codex if current is not None else ProviderResource(status="absent")
    grok = current.grok if current is not None else ProviderResource(status="absent")
    codex_needed = "gpt" in args.providers and not _ready(codex)
    grok_needed = "grok" in args.providers and not _ready(grok)
    if codex_needed or grok_needed:
        if os.environ.get("DESKTOP_RESOURCE_CONFIRM") != "1":
            raise ReviewError("desktop resource creation not confirmed")
        if codex_needed:
            if args.codex_journal is None:
                raise ReviewError("codex needs an attempt journal")
            if not (args.codex_bootstrap_thread_id or "").strip():
                raise ReviewError("codex needs a bootstrap thread id")
        if grok_needed and (
            args.grok_registry is None
            or args.grok_diagnostics is None
            or args.grok_log is None
        ):
            raise ReviewError("grok needs registry, diagnostics, and log")
    report = provision_document_resources(
        batch_id=args.batch_id,
        document_id=args.document_id,
        store_root=args.resource_dir,
        providers=tuple(args.providers),
        adapters=_provision_adapters(args, codex=codex_needed, grok=grok_needed),
        codex_source_thread_id=args.codex_bootstrap_thread_id or "",
        stage="challenge",
        round_index=round_index,
    )
    if report.outcome != "ready":
        raise ReviewError(f"resource provisioning {report.outcome}: {report.reason}")
    return build_senders(
        args,
        codex_thread_id=report.resources.codex.provider_id,
        grok_agent_id=report.resources.grok.provider_id,
        grok_bot_name=report.resources.grok.display_name,
        occupied_agent_id="",
        occupied_bot_name="",
    )


def _reconcile_grok_creation(args: argparse.Namespace) -> int:
    """Record one pre-submission decision. Do not start a provider."""

    from transcription_review_agent.desktop_orchestration.provisioning import (
        _grok_request_id,
    )

    if not args.confirm_presubmission:
        print("pre-submission reconciliation was not confirmed", file=sys.stderr)
        return 2
    if args.stage == "first_pass" and args.round_index != 0:
        print("first-pass reconciliation is not round-scoped", file=sys.stderr)
        return 2
    if args.stage == "challenge" and args.round_index < 1:
        print("challenge reconciliation round is invalid", file=sys.stderr)
        return 2
    expected = _grok_request_id(
        args.batch_id, args.document_id, args.stage, args.round_index
    )
    if args.request_id != expected:
        print("creation request does not match the document", file=sys.stderr)
        return 2
    journal = BotCreationJournal(args.journal)
    before = args.journal.read_bytes() if args.journal.is_file() else None
    result = journal.reconcile_unestablished(
        BotCreationRequest(
            request_id=args.request_id,
            bot_name=args.bot_name,
            source_document_id=str(args.document_id),
        ),
        rationale=args.rationale,
    )
    after = args.journal.read_bytes() if args.journal.is_file() else None
    if result.reason != "operator_reconciled_presubmission":
        print(result.reason, file=sys.stderr)
        return 1
    print(json.dumps(result.to_public_dict(), sort_keys=True))
    if result.replayed and before != after:
        print("reconciled record was rewritten", file=sys.stderr)
        return 1
    return 0


def _load_dispatch_task(task_dir: Path, output: Path):
    from transcription_review_agent.review.desktop_dispatch import (
        DispatchTask,
        present_image_hashes,
    )
    from transcription_review_agent.review.models import WorkRequest

    request = WorkRequest.model_validate_json(
        (task_dir / "work_request.json").read_bytes()
    )
    task = DispatchTask(
        request=request,
        task_dir=task_dir,
        windows_task_dir="",
        output_path=output,
        packet_dir=task_dir,
        windows_packet_dir="",
        evidence_sha256=(),
        forbidden_texts=(),
    )
    return DispatchTask(
        request=request,
        task_dir=task_dir,
        windows_task_dir="",
        output_path=output,
        packet_dir=task_dir,
        windows_packet_dir="",
        evidence_sha256=present_image_hashes(task),
        forbidden_texts=(),
    )


def _quarantine_command(args: argparse.Namespace) -> int:
    from transcription_review_agent.review.desktop_dispatch import (
        accept_quarantined_reply,
        inspect_quarantine,
        reject_quarantined_reply,
    )
    from transcription_review_agent.review.document_run import (
        _challenge_problem,
        _first_pass_problem,
    )

    task = _load_dispatch_task(args.task_dir, args.output)
    if args.operation == "quarantine-inspect":
        print(
            json.dumps(inspect_quarantine(args.preservation_dir, task), sort_keys=True)
        )
        return 0
    validate = _first_pass_problem if task.stage == "first_pass" else _challenge_problem
    if args.operation == "quarantine-accept":
        record = accept_quarantined_reply(
            task,
            preservation_dir=args.preservation_dir,
            validate=validate,
            confirm=args.confirm,
        )
    else:
        record = reject_quarantined_reply(
            task, preservation_dir=args.preservation_dir, confirm=args.confirm
        )
    print(json.dumps(record.to_dict(), sort_keys=True))
    return 0 if record.outcome in {"installed", "quarantined"} else 1


def _emergency_stop(args: argparse.Namespace) -> int:
    from transcription_review_agent.codex_desktop.execution_boundary import (
        write_emergency_stop,
    )
    from transcription_review_agent.grok_desktop.transport import (
        TransportError,
        signal_owned_grok_stop,
    )

    write_emergency_stop(args.run_dir, "operator_stop")
    payload: dict[str, object] = {
        "paused": True,
        "codex_turn_cancelled": False,
        "retry": False,
    }
    if args.grok_log is not None:
        try:
            payload["grok_stop_evidence"] = signal_owned_grok_stop(args.grok_log)
        except TransportError as exc:
            print(str(exc), file=sys.stderr)
            print(json.dumps(payload, sort_keys=True))
            return 1
    print(json.dumps(payload, sort_keys=True))
    return 0


def _supervised_resume(args: argparse.Namespace) -> int:
    from transcription_review_agent.codex_desktop.execution_boundary import (
        DesktopContainmentBlocked,
        resume_supervised_run,
    )

    try:
        resume_supervised_run(args.run_dir, args.run_id, confirm=args.confirm)
    except DesktopContainmentBlocked as exc:
        print(exc.human_message(), file=sys.stderr)
        return 2
    print(
        json.dumps(
            {"resumed_stop": True, "dispatch_started": False, "run_id": args.run_id},
            sort_keys=True,
        )
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.operation == "reconcile-grok-creation":
        return _reconcile_grok_creation(args)
    if args.operation == "emergency-stop":
        return _emergency_stop(args)
    if args.operation == "supervised-resume":
        return _supervised_resume(args)
    if args.operation.startswith("quarantine-"):
        try:
            return _quarantine_command(args)
        except (ReviewError, ReviewPolicyError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
    refusal = _refusal(args, dict(os.environ))
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return 2
    if args.supervised_run:
        from transcription_review_agent.codex_desktop.execution_boundary import (
            DesktopContainmentBlocked,
            begin_supervised_run,
        )

        try:
            begin_supervised_run(
                args.run_dir or args.preservation_dir, args.supervised_run
            )
        except DesktopContainmentBlocked as exc:
            print(exc.human_message(), file=sys.stderr)
            return 2
    from transcription_review_agent.review.config import load_review_config

    controller = ReviewController(
        batches_dir=args.batches_dir,
        reviews_dir=args.reviews_dir,
        config=load_review_config(),
    )
    try:
        preflight_desktop_document(
            controller,
            batch_id=args.batch_id,
            document_id=args.document_id,
            queue_root=args.queue_root,
            mount_root=args.mount_root,
        )
        provision = provision_if_needed(args)
        result = advance_document(
            controller,
            batch_id=args.batch_id,
            document_id=args.document_id,
            queue_root=args.queue_root,
            preservation_dir=args.preservation_dir,
            mount_root=args.mount_root,
            packet_dir=args.packet_dir,
            senders=build_senders(args),
            challenge_senders=lambda round_index: challenge_senders_for(
                args, round_index
            ),
        )
    except (ReviewError, ProfileError, JournalError, BundleVerificationError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    payload = run_payload(result)
    payload["provision"] = provision
    print(json.dumps(payload, sort_keys=True))
    return 0 if result.stopped_at == "waiting_for_human" else 3


if __name__ == "__main__":
    raise SystemExit(main())
