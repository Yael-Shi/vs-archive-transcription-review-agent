"""Loopback helper that connects the Hebrew workspace to the decision ledger.

The process binds to 127.0.0.1, serves one chosen review, and writes only
through ``HumanVerificationSession``. It does not close a challenge, finalize
a review, call a provider, or accept a path from the browser.
"""

from __future__ import annotations

import argparse
import hmac
import json
import secrets
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import ValidationError

from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.review.errors import (
    ReviewIntegrityError,
    ReviewUsageError,
)
from transcription_review_agent.review.display_proposal_selection import (
    load_display_notes,
)
from transcription_review_agent.review.human_review_workspace import (
    SealedPage,
    load_review_proposals,
    progress_text,
    render_integrity_html,
    render_workspace_html,
    sealed_pages,
)
from transcription_review_agent.review.human_verification import (
    EffectiveHumanDecision,
    HumanDecisionSubmission,
    HumanVerificationIntegrityError,
    HumanVerificationRejected,
    HumanVerificationSession,
)
from transcription_review_agent.review.paths import contained, document_root

LIVE_PILOT = Path(
    "/mnt/c/Users/User/vs-archive-transcription-review-agent/desktop_pilot/doc482_e2e_01"
)
_MAX_BODY = 1_000_000
_INTEGRITY_HE = "יומן ההחלטות פגום או אינו תואם את הראיות. לא נשמר דבר, והיומן לא רוקן."
_CONFLICT_HE = "הטאב הזה אינו העדכני. לא נשמרה החלטה חדשה. טענו מחדש את המצב השמור."
_CLOSED_HE = "הביקורת נסגרה. לא נשמרה החלטה חדשה."
_REJECTED_HE = "ההחלטה נדחתה. לא נשמר דבר."
_EMPTY_HE = "שדה ריק אינו מחיקה ואינו הימנעות. כתבו קריאה, או סמנו במפורש שאין טקסט."
_MALFORMED_HE = "הבקשה אינה תקינה. לא נשמר דבר."
_SAVED_HE = "ההחלטה נשמרה."
_UNCHANGED_HE = "אין שינוי חדש. הרשומה הקודמת נשארה ביומן."
_FORBIDDEN_HE = "הבקשה נדחתה. לא נשמר דבר."


@dataclass(frozen=True, slots=True)
class ReviewBinding:
    """The one review this process is allowed to serve."""

    reviews_dir: Path
    batch_id: str
    document_id: int
    token: str
    preview_label: str
    pages: dict[str, SealedPage]


class ReviewServer(ThreadingHTTPServer):
    """Local server for one review binding."""

    allow_reuse_address = True
    daemon_threads = True
    binding: ReviewBinding


def assert_not_live(reviews_dir: Path) -> None:
    """Refuse the preserved document 482 pilot and any path that contains it."""

    resolved = reviews_dir.resolve()
    live = LIVE_PILOT.resolve()
    if (
        resolved == live
        or _is_relative_to(resolved, live)
        or _is_relative_to(live, resolved)
    ):
        raise ReviewUsageError(
            "the live document 482 pilot is not a Phase 4 review target"
        )


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def same_decision(
    effective: EffectiveHumanDecision | None, submission: HumanDecisionSubmission
) -> bool:
    """True when the ledger already holds this exact human action."""

    if effective is None or effective.action != submission.action:
        return False
    if submission.action == "abstain":
        return True
    if submission.action == "select_alternative":
        return effective.alternative_id == submission.alternative_id
    if submission.empty_reading:
        return effective.empty_reading
    return not effective.empty_reading and effective.human_text == submission.human_text


def build_server(
    reviews_dir: Path,
    batch_id: str,
    document_id: int,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    preview_label: str = "",
    token: str | None = None,
) -> ReviewServer:
    """Bind a loopback server. The journal is not created by binding."""

    if host not in {"127.0.0.1", "::1"}:
        raise ReviewUsageError("the review helper binds only to loopback")
    assert_not_live(reviews_dir)
    pages = {
        item.relative_path: item
        for item in sealed_pages(reviews_dir, batch_id, document_id)
    }
    HumanVerificationSession.open(reviews_dir, batch_id, document_id)
    binding = ReviewBinding(
        reviews_dir=reviews_dir,
        batch_id=batch_id,
        document_id=document_id,
        token=token or secrets.token_urlsafe(32),
        preview_label=preview_label,
        pages=pages,
    )
    server = ReviewServer((host, port), ReviewHandler)
    server.binding = binding
    return server


class ReviewHandler(BaseHTTPRequestHandler):
    """Serve the workspace and accept decision posts for the bound review."""

    server: ReviewServer
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:  # noqa: N802
        if not self._host_allowed():
            self._json(
                403, {"ok": False, "error": "forbidden", "message_he": _FORBIDDEN_HE}
            )
            return
        path = self._route()
        if path in {"/", "/index.html"}:
            self._page()
            return
        if path == "/state":
            self._state()
            return
        page = self.server.binding.pages.get(path[1:] if path is not None else "")
        if path is not None and page is not None and path == "/" + page.relative_path:
            self._image(page)
            return
        self._json(
            404, {"ok": False, "error": "not_found", "message_he": _FORBIDDEN_HE}
        )

    def do_POST(self) -> None:  # noqa: N802
        if (
            not self._host_allowed()
            or not self._origin_allowed()
            or not self._token_ok()
        ):
            self._json(
                403, {"ok": False, "error": "forbidden", "message_he": _FORBIDDEN_HE}
            )
            return
        if self._route() != "/decisions":
            self._json(
                404, {"ok": False, "error": "not_found", "message_he": _FORBIDDEN_HE}
            )
            return
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != (
            "application/json"
        ):
            self._json(
                400, {"ok": False, "error": "malformed", "message_he": _MALFORMED_HE}
            )
            return
        payload = self._json_body()
        if payload is None:
            self._json(
                400, {"ok": False, "error": "malformed", "message_he": _MALFORMED_HE}
            )
            return
        self._decide(payload)

    def do_PUT(self) -> None:  # noqa: N802
        self._unsupported()

    def do_DELETE(self) -> None:  # noqa: N802
        self._unsupported()

    def do_PATCH(self) -> None:  # noqa: N802
        self._unsupported()

    def _unsupported(self) -> None:
        self._json(405, {"ok": False, "error": "method", "message_he": _FORBIDDEN_HE})

    def _page(self) -> None:
        binding = self.server.binding
        try:
            session = self._session()
            pages = sealed_pages(
                binding.reviews_dir, binding.batch_id, binding.document_id
            )
            html = render_workspace_html(
                session,
                token=binding.token,
                pages=pages,
                preview_label=binding.preview_label,
                proposals=load_review_proposals(binding.reviews_dir, session, pages),
                display_notes=load_display_notes(
                    binding.reviews_dir, binding.batch_id, binding.document_id
                ),
            )
        except (HumanVerificationIntegrityError, ReviewIntegrityError):
            body = render_integrity_html(_INTEGRITY_HE).encode("utf-8")
            self._bytes(409, body, "text/html; charset=utf-8")
            return
        self._bytes(200, html.encode("utf-8"), "text/html; charset=utf-8")

    def _state(self) -> None:
        try:
            session = self._session()
            progress = session.progress()
            unchallenged = list(session.evidence.unchallenged_substantive_ids)
        except HumanVerificationIntegrityError:
            self._json(
                409, {"ok": False, "error": "integrity", "message_he": _INTEGRITY_HE}
            )
            return
        self._json(
            200,
            {
                "ok": True,
                "progress": progress.model_dump(mode="json"),
                "progress_text": progress_text(progress, unchallenged),
                "unchallenged_substantive_ids": unchallenged,
            },
        )

    def _image(self, page: SealedPage) -> None:
        binding = self.server.binding
        root = document_root(binding.reviews_dir, binding.batch_id, binding.document_id)
        path = contained(root, root / "input" / page.relative_path)
        try:
            data = path.read_bytes()
        except OSError:
            self._json(
                404, {"ok": False, "error": "not_found", "message_he": _FORBIDDEN_HE}
            )
            return
        if sha256_bytes(data) != page.sha256:
            self._json(
                409, {"ok": False, "error": "integrity", "message_he": _INTEGRITY_HE}
            )
            return
        kind = (
            "image/png" if page.relative_path.lower().endswith(".png") else "image/jpeg"
        )
        self._bytes(200, data, kind)

    def _decide(self, payload: dict[str, object]) -> None:
        try:
            submission = HumanDecisionSubmission.model_validate(payload)
        except ValidationError:
            self._json(
                400, {"ok": False, "error": "malformed", "message_he": _MALFORMED_HE}
            )
            return
        try:
            session = self._session()
            current = session.effective_decisions().get(submission.dispute_id)
            if same_decision(current, submission):
                self._json(
                    200, _result(session, submission.dispute_id, _UNCHANGED_HE, True)
                )
                return
            session.submit(submission)
            self._json(200, _result(session, submission.dispute_id, _SAVED_HE, False))
        except HumanVerificationIntegrityError:
            self._json(
                409, {"ok": False, "error": "integrity", "message_he": _INTEGRITY_HE}
            )
        except HumanVerificationRejected as exc:
            status, code, message = _rejection(exc)
            self._json(status, {"ok": False, "error": code, "message_he": message})

    def _session(self) -> HumanVerificationSession:
        binding = self.server.binding
        return HumanVerificationSession.open(
            binding.reviews_dir, binding.batch_id, binding.document_id
        )

    def _route(self) -> str | None:
        raw = urlsplit(self.path).path
        if raw != urlsplit(self.path).path or "\\" in raw or "%" in raw:
            return None
        if raw != "/" and (not raw.startswith("/") or ".." in raw.split("/")):
            return None
        return raw

    def _host_allowed(self) -> bool:
        host = self.headers.get("Host", "")
        port = self.server.server_address[1]
        return host in {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}

    def _origin_allowed(self) -> bool:
        port = self.server.server_address[1]
        allowed = {
            f"http://127.0.0.1:{port}",
            f"http://localhost:{port}",
            f"http://[::1]:{port}",
        }
        origin = self.headers.get("Origin")
        if origin not in allowed:
            return False
        site = self.headers.get("Sec-Fetch-Site")
        if site not in {None, "same-origin", "none"}:
            return False
        referer = self.headers.get("Referer")
        if referer is None:
            return True
        return any(
            referer == item or referer.startswith(item + "/") for item in allowed
        )

    def _token_ok(self) -> bool:
        supplied = self.headers.get("X-Review-Token", "")
        return hmac.compare_digest(supplied, self.server.binding.token)

    def _json_body(self) -> dict[str, object] | None:
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            return None
        if length < 0 or length > _MAX_BODY:
            return None
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeError, json.JSONDecodeError):
            return None
        if not isinstance(payload, dict):
            return None
        return payload

    def _json(self, status: int, payload: dict[str, object]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._bytes(status, body, "application/json; charset=utf-8")

    def _bytes(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self'; style-src 'unsafe-inline'; "
            "script-src 'unsafe-inline'; base-uri 'none'; form-action 'self'; "
            "frame-ancestors 'none'",
        )
        self.send_header("Allow", "GET, POST")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt: str, *args: object) -> None:
        return


def _result(
    session: HumanVerificationSession, dispute_id: str, message: str, unchanged: bool
) -> dict[str, object]:
    effective = session.effective_decisions().get(dispute_id)
    progress = session.progress()
    unchallenged = list(session.evidence.unchallenged_substantive_ids)
    return {
        "ok": True,
        "unchanged": unchanged,
        "message_he": message,
        "effective": None if effective is None else effective.model_dump(mode="json"),
        "progress": progress.model_dump(mode="json"),
        "progress_text": progress_text(progress, unchallenged),
        "history": [
            item.model_dump(mode="json") for item in session.history(dispute_id)
        ],
    }


def _rejection(exc: HumanVerificationRejected) -> tuple[int, str, str]:
    text = str(exc)
    if "the review is closed" in text:
        return 409, "closed", _CLOSED_HE
    if (
        "revision does not follow" in text
        or "already recorded with a different" in text
    ):
        return 409, "conflict", _CONFLICT_HE
    if "human text" in text or "empty reading" in text:
        return 400, "rejected", _EMPTY_HE
    return 400, "rejected", _REJECTED_HE


def main(argv: list[str] | None = None) -> int:
    """Serve one local review until interrupted. This does not touch the live pilot."""

    parser = argparse.ArgumentParser(
        prog="python -m transcription_review_agent.review.human_review_host"
    )
    parser.add_argument("--reviews-dir", type=Path, required=True)
    parser.add_argument("--batch-id", required=True)
    parser.add_argument("--document-id", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--preview-label", default="")
    args = parser.parse_args(argv)
    try:
        server = build_server(
            args.reviews_dir,
            args.batch_id,
            args.document_id,
            host=args.host,
            port=args.port,
            preview_label=args.preview_label,
        )
    except (ReviewUsageError, HumanVerificationIntegrityError, OSError) as exc:
        print(str(exc))
        return 1
    host, port = server.server_address[:2]
    shown = "127.0.0.1" if host in {"127.0.0.1", "::1"} else str(host)
    print(f"http://{shown}:{port}/", flush=True)
    print(f"http://localhost:{port}/", flush=True)
    journal = (
        server.binding.reviews_dir
        / f"batch_{server.binding.batch_id}"
        / "documents"
        / f"document_{server.binding.document_id}"
        / "human_verification"
        / "decisions.jsonl"
    )
    print(journal, flush=True)
    print("Stop with Ctrl+C. The journal stays on disk.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
