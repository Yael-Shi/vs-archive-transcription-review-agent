# Desktop non-interference policy

Autonomous transcription-review work must not interfere with the operator's
desktop. The operator continues to use Cursor, the browser, and other
applications while the agent runs. Closing those applications is an emergency
precaution from the December 2026 incidents. It is not the product solution.

## Enforcement

Unattended provider execution stays blocked while enforceable graphical
containment is missing. An unknown, failed, or unverified containment
state is unsafe. Without a current supervised authorization for this
process, the block happens before provider launch, thread creation,
bootstrap, and task sending.

A supervised authorization is not graphical containment and does not make
an unknown containment state safe for any other process.

The following are not containment:

- Prompt instructions, including a sentence that says not to use Computer Use.
- The Codex app-tools pipe.
- A filesystem sandbox or a thread working directory.
- A separate Codex thread, profile, project, or conversation.
- An environment variable, configuration boolean, or operator acknowledgement,
  unless the underlying capability is actually disabled and that disablement
  is verified.
- A previous successful task.
- A focus observation taken after a pipe call. Detection is not prevention,
  and the helper does not see later Computer Use actions in other windows.

Desktop transcription, Challenge, and indexed-band localization use one
gate: a current supervised authorization for this process, or enforceable
graphical containment. Historical apparatus recovery does not send a
provider task. Codex CLI localization and Codex CLI image transcription
call the containment check directly. That check is false in this
integration, and a supervised authorization does not open the CLI path.
No interactive GUI fallback is permitted. A containment failure is not
retried.

A new provider adapter requires an explicit containment assessment before it
can send. Live validation of a claimed isolation boundary is a separate
authorization. It is not implied by this policy or by a passing mock test.

Mock tests show that the application respects this gate. They do not show
that Windows input is isolated.

## Phase 7A boundary

Codex Desktop and Grok Desktop are assessed separately. A result for one
provider does not authorize the other. Unattended two-provider execution
stays blocked until both providers have an approved and validated
execution boundary. A supervised authorization is not that boundary.

The December 2026 inspection of the installed Codex Desktop 26.1120.50957
app-tools contract found no client argument that disables native Computer Use
or native browser control. Plugin flags, an app allowlist, a confirmation
policy, and an omitted tool name are not enforcement. The Windows sandbox
value `elevated` does not confine shell execution away from the desktop.
Grok's isolated profile and `localToolPermission=never` separate that profile
from the normal Grok profile. They do not keep the Grok window out of the
operator's interactive session. The adapter launches a visible Grok process
and focuses its composer.

A separate browser profile, a Windows virtual desktop used for window
organization, a headless browser, and a process sandbox are not containment
of the provider. A separate Windows logon session is a different boundary
from a second account that is not signed in, and from a virtual desktop.
That session is the smallest realistic isolation candidate. It requires
operator setup and a later authorized validation. It is not enabled by this
policy.

Changing the provider interface, account, or billing model requires explicit
operator approval. Codex CLI and an API client are not substitutes for the
Desktop path.

Containment code and containment validation are separate. Unattended
provider execution stays disabled until the operator approves a validated
boundary. Closing the operator's applications is not an acceptable permanent
solution.

A supervised run is a separate, per-process authorization. It warns that
desktop interference remains possible and requires the operator to be
present. It is not containment and it is not a permanent bypass. An
emergency stop pauses new dispatch and is kept on disk across restart.
It does not cancel an active Codex turn. Resume clears only the stop it
observed; a newer stop stays in effect. A start that observed an older
generation does not publish a usable authorization afterward, and a
resume does not remove an authorization published by a later start.
A reply from a turn that used Computer Use is preserved and quarantined
until the operator accepts or rejects it. Acceptance still uses the
ordinary reply checks, the attempt's evidence digest, and any post-send
verification already recorded, and installs only the bytes whose hash
was recorded at quarantine. Those checks finish before a new acceptance
record is written. Rejection
does not send the task again. Resuming after a stop requires an explicit
resume and a new supervised authorization. An existing dispatch attempt
is not submitted again; recovery may only read a reply the journal
already owns.
