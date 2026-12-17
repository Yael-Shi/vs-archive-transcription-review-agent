"""Hebrew review workspace for a reconciled document that is still open.

The page reuses the November verification shell: one case, the same
navigation, and the same image viewer. Decisions are not stored in the
page. A local helper posts them to ``HumanVerificationSession``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from transcription_review_agent.bundling.hashing import sha256_bytes
from transcription_review_agent.review.historical_apparatus_recovery import (
    CHALLENGE_DISTINCTION_HE,
    HISTORICAL_CASE_HE,
    INCORRECT_ASSOCIATION_HE,
    REVIEW_QUESTION_HE,
)
from transcription_review_agent.review.human_verification import (
    EffectiveHumanDecision,
    EvidenceCase,
    HumanDecisionEvent,
    HumanVerificationIntegrityError,
    HumanVerificationSession,
    ReadingAlternative,
    ReviewedCase,
    ReviewProgress,
)
from transcription_review_agent.review.human_verification_packet import (
    _SCRIPT,
    _STYLE,
    _esc,
    _inspect_buttons,
    _page_label,
    _proposal_overlay,
    _reading,
    _where_sentence,
)
from transcription_review_agent.review.pending_localization import (
    PendingProposalRecord,
    proposals_for_workspace,
)
from transcription_review_agent.review.visual_localization import (
    proposal_withheld_for_uncertain_occurrence,
)
from transcription_review_agent.review.models import ReconciledDecision
from transcription_review_agent.review.paths import (
    contained,
    controller_dir,
    document_root,
)
from transcription_review_agent.review.runtime import (
    PageAsset,
    ReviewBatchState,
    find_document,
)

_QUEUE_LABELS = {
    "required": "חובה",
    "optional": "רשות",
    "technical_equivalence": "שקילות טכנית",
}
_REQUIREMENT_ORDER = {"required": 0, "optional": 1, "technical_equivalence": 2}

_DECISION_STYLE = """
.decision { margin-top: .7rem; }
.decision fieldset { margin: 0; padding: .2rem 0 .4rem; border: 0; }
.decision legend { font-weight: 650; }
.decision label.option { display: block; margin: .35rem 0; padding: .4rem .5rem; background: #fff; border: 1px solid #e4d8c6; border-radius: 8px; }
.decision label.option.persisted { background: #f3f7ef; border-color: #6d8f45; }
.decision .hint, .decision-status, #review-progress { color: #6d6458; }
.decision textarea, .decision button.save { box-sizing: border-box; }
.decision textarea { display: block; width: 100%; max-width: 100%; min-height: 4.6rem; margin-top: .25rem; font: inherit; unicode-bidi: plaintext; text-align: start; }
.decision button.save, dialog button { font: inherit; padding: .4rem .9rem; border-radius: 999px; }
.decision button.save { border: 0; background: #2c261f; color: #fffdf8; }
.model-note { margin: .15rem 0 0; color: #6d6458; font-size: .82rem; }
dialog { border: 1px solid #e4d8c6; border-radius: 12px; padding: 1rem 1.1rem; max-width: 28rem; }
dialog menu { display: flex; flex-wrap: wrap; gap: .4rem; padding: 0; }
dialog button { border: 1px solid #d9cbb6; background: #fff; }
#review-progress { display: block; flex-basis: 100%; min-width: 0; margin: 0; white-space: normal; }
.unchallenged { margin: .6rem .9rem 0; }
.viewport { overflow-anchor: none; }
.sheet img.page { -webkit-user-drag: none; user-select: none; }
.sheet .proposal { border: 1px solid rgba(47, 95, 138, .9); background: transparent; pointer-events: auto; cursor: grab; z-index: 3; touch-action: none; }
.sheet .proposal::before { content: ""; position: absolute; inset: -12px; }
.proposal-caption { display: none; }
article.overlay-armed .proposal { background: rgba(47, 95, 138, .12); box-shadow: inset 0 0 0 2px #2f5f8a; }
article.overlay-armed .proposal:active { cursor: grabbing; }
article.overlay-hidden .proposal { visibility: hidden; pointer-events: none; }
#move-overlay[aria-pressed="true"] { background: #2f5f8a; color: #fffdf8; border-color: #2f5f8a; }
#overlay-notice { display: block; flex-basis: 100%; color: #6d4c2a; }
button:disabled { opacity: .45; }
"""

_DECISION_SCRIPT = r"""
(function () {
  var tokenNode = document.querySelector('meta[name="review-token"]');
  var token = tokenNode ? tokenNode.getAttribute("content") : "";
  var dialog = document.getElementById("unsaved-dialog");
  var pending = null;
  var saving = false;

  function formOf(article) {
    return article ? article.querySelector("form.decision") : null;
  }

  function activeArticle() {
    return document.querySelector("article.case.active");
  }

  function savedChoice(form) {
    var node = form.querySelector("script.saved-decision");
    if (!node) return {value: "", text: "", sequence: null};
    try {
      var data = JSON.parse(node.textContent || "{}");
      return {
        value: data.value || "",
        text: data.text || "",
        sequence: data.sequence || null
      };
    } catch (error) {
      return {value: "", text: "", sequence: null};
    }
  }

  function writeSaved(form, value, text, sequence) {
    var node = form.querySelector("script.saved-decision");
    if (!node) return;
    node.textContent = JSON.stringify({value: value, text: text, sequence: sequence});
  }

  function checkedValue(form) {
    var selected = form.querySelector('input[type="radio"]:checked');
    return selected ? selected.value : "";
  }

  function supplyText(form) {
    var field = form.querySelector(".human-text");
    return field ? field.value : "";
  }

  function choiceOf(form) {
    var value = checkedValue(form);
    return {value: value, text: value === "__supply__" ? supplyText(form) : ""};
  }

  function dirty(form) {
    if (!form) return false;
    var current = choiceOf(form);
    var saved = savedChoice(form);
    return current.value !== saved.value || current.text !== saved.text;
  }

  function setStatus(form, text) {
    var node = form.querySelector(".decision-status");
    if (node) node.textContent = text;
  }

  function paintPersisted(form) {
    var saved = savedChoice(form);
    form.querySelectorAll("label.option").forEach(function (label) {
      var input = label.querySelector('input[type="radio"]');
      if (!input) return;
      var sameText = input.value !== "__supply__" || supplyText(form) === saved.text;
      var persisted = input.checked && input.value === saved.value && sameText && saved.value && !dirty(form);
      label.classList.toggle("persisted", !!persisted);
    });
  }

  function describe(form) {
    if (dirty(form)) {
      setStatus(form, "יש שינוי שלא נשמר. הבחירה תישמר רק אחרי לחיצה על שמירת ההחלטה.");
      return;
    }
    if (savedChoice(form).value) {
      setStatus(form, "ההחלטה השמורה מוצגת. שינוי נוסף יישמר רק אחרי לחיצה נוספת.");
      return;
    }
    setStatus(form, "עדיין אין החלטה שמורה במקרה הזה.");
  }

  function restore(form) {
    var saved = savedChoice(form);
    form.dataset.submissionId = "";
    form.querySelectorAll('input[type="radio"]').forEach(function (input) {
      input.checked = input.value === saved.value;
    });
    var field = form.querySelector(".human-text");
    if (field) field.value = saved.text;
    paintPersisted(form);
    describe(form);
  }

  function mint() {
    var bytes = new Uint8Array(8);
    if (window.crypto && window.crypto.getRandomValues) window.crypto.getRandomValues(bytes);
    var hex = Array.prototype.map.call(bytes, function (item) {
      return item.toString(16).padStart(2, "0");
    }).join("");
    return "browser-" + Date.now().toString(36) + "-" + hex;
  }

  function payloadOf(form) {
    var saved = savedChoice(form);
    var value = checkedValue(form);
    if (!form.dataset.submissionId) form.dataset.submissionId = mint();
    var body = {
      submission_id: form.dataset.submissionId,
      dispute_id: form.getAttribute("data-dispute-id"),
      action: "select_alternative",
      alternative_id: null,
      human_text: null,
      empty_reading: false,
      revision_of: saved.sequence || null,
      expected_comparison_sha256: form.getAttribute("data-comparison"),
      expected_reconciliation_sha256: form.getAttribute("data-reconciliation") || null,
      expected_source_bundle_sha256: form.getAttribute("data-source"),
      expected_challenge_round_index: Number(form.getAttribute("data-round")),
      expected_challenge_contract: form.getAttribute("data-contract") || null
    };
    if (value === "__abstain__") body.action = "abstain";
    else if (value === "__empty__") {
      body.action = "supply_reading";
      body.empty_reading = true;
    } else if (value === "__supply__") {
      body.action = "supply_reading";
      body.human_text = supplyText(form);
    } else if (value) body.alternative_id = value;
    return body;
  }

  function applySaved(form, effective) {
    var value = "";
    var text = "";
    var sequence = effective ? effective.sequence : null;
    if (effective) {
      if (effective.action === "abstain") value = "__abstain__";
      else if (effective.action === "supply_reading" && effective.empty_reading) value = "__empty__";
      else if (effective.action === "supply_reading") {
        value = "__supply__";
        text = effective.human_text || "";
      } else if (effective.alternative_id) value = effective.alternative_id;
    }
    writeSaved(form, value, text, sequence);
    form.dataset.submissionId = "";
    restore(form);
  }

  function historyLine(event) {
    if (event.action === "abstain") return "רשומה " + event.sequence + ": נבדק, ללא הכרעה.";
    if (event.empty_reading) return "רשומה " + event.sequence + ": נקבע שאין טקסט.";
    if (event.action === "supply_reading") {
      return "רשומה " + event.sequence + ": קריאה שנכתבה: " + event.human_text;
    }
    return "רשומה " + event.sequence + ": נבחרה חלופה " + event.alternative_id + ".";
  }

  function renderHistory(article, history) {
    var list = article.querySelector("ol.history");
    if (!list) return;
    list.replaceChildren();
    history.forEach(function (event) {
      var item = document.createElement("li");
      item.textContent = historyLine(event);
      list.appendChild(item);
    });
  }

  function save(form) {
    var article = form.closest("article");
    var value = checkedValue(form);
    if (saving) return Promise.resolve(false);
    if (!value) {
      setStatus(form, "בחרו פעולה לפני השמירה. לא נשמר דבר.");
      return Promise.resolve(false);
    }
    if (value === "__supply__" && supplyText(form) === "") {
      setStatus(form, "שדה ריק אינו מחיקה ואינו הימנעות. כתבו קריאה, או בחרו במפורש שאין כאן טקסט.");
      return Promise.resolve(false);
    }
    if (!dirty(form)) {
      setStatus(form, "אין שינוי לשמירה.");
      return Promise.resolve(true);
    }
    saving = true;
    setStatus(form, "שומרים ביומן…");
    return fetch("/decisions", {
      method: "POST",
      headers: {"Content-Type": "application/json", "X-Review-Token": token},
      body: JSON.stringify(payloadOf(form)),
      credentials: "same-origin"
    }).then(function (response) {
      return response.json().then(function (body) {
        return {ok: response.ok, body: body};
      });
    }).then(function (result) {
      saving = false;
      if (!result.ok || !result.body || !result.body.ok) {
        var message = result.body && result.body.message_he
          ? result.body.message_he
          : "השמירה נכשלה. ההחלטה לא נרשמה.";
        setStatus(form, message);
        return false;
      }
      applySaved(form, result.body.effective);
      var progress = document.getElementById("review-progress");
      if (progress && result.body.progress_text) progress.textContent = result.body.progress_text;
      renderHistory(article, result.body.history || []);
      setStatus(form, result.body.message_he || "ההחלטה נשמרה.");
      return true;
    }).catch(function () {
      saving = false;
      setStatus(form, "השמירה לא הושלמה. ההחלטה לא מוצגת כשמורה. אפשר לנסות שוב.");
      return false;
    });
  }

  function continuePending() {
    var action = pending;
    pending = null;
    if (!action) return;
    if (action.type === "delta" && typeof window.vsStepCase === "function") {
      window.vsStepCase(action.delta);
    } else if (action.type === "index" && typeof window.vsShowCase === "function") {
      window.vsShowCase(action.index);
    }
  }

  window.vsBeforeStep = function (action) {
    if (saving) return false;
    if (!dirty(formOf(activeArticle()))) return true;
    pending = action;
    if (dialog && typeof dialog.showModal === "function" && !dialog.open) dialog.showModal();
    return false;
  };

  document.querySelectorAll("form.decision").forEach(function (form) {
    form.addEventListener("submit", function (event) { event.preventDefault(); });
    form.addEventListener("change", function () {
      form.dataset.submissionId = "";
      paintPersisted(form);
      describe(form);
    });
    var field = form.querySelector(".human-text");
    if (field) field.addEventListener("input", function () {
      var supply = form.querySelector('input[value="__supply__"]');
      if (supply) supply.checked = true;
      form.dataset.submissionId = "";
      paintPersisted(form);
      describe(form);
    });
    var button = form.querySelector("button.save");
    if (button) button.addEventListener("click", function () { save(form); });
    paintPersisted(form);
    describe(form);
  });

  if (dialog) {
    dialog.querySelector(".keep").addEventListener("click", function () {
      pending = null;
      dialog.close();
    });
    dialog.querySelector(".discard").addEventListener("click", function () {
      var form = formOf(activeArticle());
      if (form) restore(form);
      dialog.close();
      continuePending();
    });
    dialog.querySelector(".save-first").addEventListener("click", function () {
      var form = formOf(activeArticle());
      dialog.close();
      if (!form) {
        pending = null;
        return;
      }
      save(form).then(function (ok) {
        if (ok) continuePending();
        else pending = null;
      });
    });
  }

  function jump(requirement) {
    var articles = Array.prototype.slice.call(document.querySelectorAll("article.case"));
    var active = articles.indexOf(activeArticle());
    var indexes = [];
    articles.forEach(function (article, index) {
      if (article.getAttribute("data-requirement") === requirement) indexes.push(index);
    });
    if (!indexes.length || typeof window.vsShowCase !== "function") return;
    var found = indexes[0];
    for (var i = 0; i < indexes.length; i += 1) {
      if (indexes[i] > active) {
        found = indexes[i];
        break;
      }
    }
    if (window.vsBeforeStep({type: "index", index: found}) === false) return;
    window.vsShowCase(found);
  }

  var requiredJump = document.getElementById("jump-required");
  var optionalJump = document.getElementById("jump-optional");
  if (requiredJump) requiredJump.addEventListener("click", function () { jump("required"); });
  if (optionalJump) optionalJump.addEventListener("click", function () { jump("optional"); });

  window.addEventListener("beforeunload", function (event) {
    if (!dirty(formOf(activeArticle()))) return;
    event.preventDefault();
    event.returnValue = "";
  });
})();
"""

_OVERLAY_SCRIPT = r"""
(function () {
  var SCALE = 1000000;
  var notice = document.getElementById("overlay-notice");
  var moveButton = document.getElementById("move-overlay");
  var hideButton = document.getElementById("hide-overlay");
  var showButton = document.getElementById("show-overlay");
  var resetButton = document.getElementById("reset-overlay");
  var drag = null;
  window.vsGesture = {owner: null, pointerId: null};

  function activeArticle() {
    return document.querySelector("article.case.active");
  }

  function boxesOf(article) {
    if (!article) return [];
    return Array.prototype.slice.call(article.querySelectorAll(".proposal"));
  }

  function setNotice(text) {
    if (notice) notice.textContent = text || "";
  }

  function restoreBox(box) {
    box.style.left = box.getAttribute("data-original-left");
    box.style.top = box.getAttribute("data-original-top");
    box.setAttribute("data-nx", box.getAttribute("data-ox"));
    box.setAttribute("data-ny", box.getAttribute("data-oy"));
    box.removeAttribute("data-moved");
  }

  function restoreArticle(article) {
    article.classList.remove("overlay-armed");
    article.classList.remove("overlay-hidden");
    boxesOf(article).forEach(restoreBox);
  }

  function releaseGesture() {
    var active = drag;
    drag = null;
    window.vsGesture = {owner: null, pointerId: null};
    if (!active) return;
    try { active.box.releasePointerCapture(active.pointer); } catch (error) { /* already released */ }
  }

  window.vsResetOverlay = function () {
    releaseGesture();
    document.querySelectorAll("article.case").forEach(restoreArticle);
    if (moveButton) moveButton.setAttribute("aria-pressed", "false");
    setNotice("");
  };

  function moved(article) {
    return boxesOf(article).some(function (box) {
      return box.getAttribute("data-moved") === "1";
    });
  }

  function describe(article) {
    if (!article || !boxesOf(article).length) {
      setNotice("");
      return;
    }
    if (article.classList.contains("overlay-hidden")) {
      setNotice("המסגרת מוסתרת זמנית. המיקום השמור לא השתנה.");
      return;
    }
    if (article.classList.contains("overlay-armed")) {
      var text = "מצב הזזת מסגרת פעיל — גררי את המסגרת. התמונה תישאר במקומה.";
      if (moved(article)) text += " ההזזה זמנית והמיקום השמור לא השתנה.";
      setNotice(text);
      return;
    }
    if (moved(article)) {
      setNotice("המסגרת הוזזה זמנית על המסך. המיקום השמור לא השתנה ואינו מאושר.");
      return;
    }
    setNotice("המסגרת היא הצעת מיקום. היא אינה אישור של הקריאה או של המיקום.");
  }

  window.vsAfterShow = function () {
    var article = activeArticle();
    var enabled = boxesOf(article).length > 0;
    [moveButton, hideButton, showButton, resetButton].forEach(function (button) {
      if (button) button.disabled = !enabled;
    });
    describe(article);
  };

  function proposalFrom(event) {
    var target = event.target;
    if (!target || !target.closest) return null;
    var box = target.closest(".proposal");
    if (!box) return null;
    var article = box.closest("article");
    if (!article || article.classList.contains("overlay-hidden")) return null;
    return {box: box, article: article};
  }

  document.addEventListener("pointerdown", function (event) {
    if (event.button !== 0 || drag) return;
    var hit = proposalFrom(event);
    if (!hit) return;
    event.preventDefault();
    event.stopPropagation();
    hit.article.classList.add("overlay-armed");
    if (moveButton) moveButton.setAttribute("aria-pressed", "true");
    drag = {
      x: event.clientX,
      y: event.clientY,
      pointer: event.pointerId,
      box: hit.box,
      article: hit.article,
      originLeft: parseFloat(hit.box.style.left),
      originTop: parseFloat(hit.box.style.top)
    };
    window.vsGesture = {owner: "overlay", pointerId: event.pointerId};
    try { hit.box.setPointerCapture(event.pointerId); } catch (error) { /* movement still follows this element */ }
    describe(hit.article);
  }, true);

  document.addEventListener("pointermove", function (event) {
    if (!drag || event.pointerId !== drag.pointer) return;
    event.preventDefault();
    event.stopPropagation();
    var box = drag.box;
    var sheet = drag.article.querySelector(".sheet");
    var rect = sheet.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    var left = drag.originLeft + ((event.clientX - drag.x) / rect.width) * 100;
    var top = drag.originTop + ((event.clientY - drag.y) / rect.height) * 100;
    box.style.left = left + "%";
    box.style.top = top + "%";
    box.setAttribute("data-nx", String(Math.round(left / 100 * SCALE)));
    box.setAttribute("data-ny", String(Math.round(top / 100 * SCALE)));
    box.setAttribute("data-moved", "1");
    describe(drag.article);
  }, true);

  function endDrag(event) {
    if (!drag || event.pointerId !== drag.pointer) return;
    event.preventDefault();
    event.stopPropagation();
    var box = drag.box;
    releaseGesture();
    try { box.releasePointerCapture(event.pointerId); } catch (error) { /* already released */ }
  }
  document.addEventListener("pointerup", endDrag, true);
  document.addEventListener("pointercancel", endDrag, true);

  if (moveButton) moveButton.addEventListener("click", function () {
    var article = activeArticle();
    if (!boxesOf(article).length) return;
    var armed = article.classList.toggle("overlay-armed");
    moveButton.setAttribute("aria-pressed", armed ? "true" : "false");
    describe(article);
  });
  if (hideButton) hideButton.addEventListener("click", function () {
    var article = activeArticle();
    if (!article) return;
    releaseGesture();
    article.classList.add("overlay-hidden");
    describe(article);
  });
  if (showButton) showButton.addEventListener("click", function () {
    var article = activeArticle();
    if (!article) return;
    article.classList.remove("overlay-hidden");
    describe(article);
  });
  if (resetButton) resetButton.addEventListener("click", function () {
    var article = activeArticle();
    if (!article) return;
    releaseGesture();
    boxesOf(article).forEach(restoreBox);
    article.classList.remove("overlay-hidden");
    describe(article);
  });

  window.vsAfterShow();
})();
"""


@dataclass(frozen=True, slots=True)
class SealedPage:
    """One original page the workspace is allowed to show."""

    page_id: str
    relative_path: str
    sha256: str
    width: int
    height: int


def queue_label(requirement: str) -> str:
    return _QUEUE_LABELS.get(requirement, requirement)


def progress_text(progress: ReviewProgress, unchallenged: list[str]) -> str:
    """Hebrew progress from the ledger. Completion is not transcription approval."""

    parts: list[str] = []
    if unchallenged:
        listed = ", ".join(unchallenged)
        parts.append(
            "נשארו מחלוקות מהותיות שלא נכנסו לאתגור: "
            f"{listed}. הן לא מוצגות כאן כאילו נפתרו."
        )
    parts.append(
        f"חובה: {progress.required_reviewed} מתוך {progress.required_count} נבדקו, "
        f"{progress.required_unreviewed} עדיין לא נבדקו. "
        f"{progress.required_with_reading} עם קריאה אנושית, "
        f"{progress.required_abstentions} נבדקו בלי הכרעה."
    )
    parts.append(
        f"רשות: {progress.optional_with_decision} מתוך {progress.optional_count} "
        "עם החלטה אנושית. מקרי הרשות אינם חוסמים את בדיקת החובה."
    )
    parts.append(
        f"שקילות טכנית: {progress.technical_equivalence_count}. אין להן החלטה אנושית."
    )
    if progress.unresolved_historical_dependencies:
        parts.append(
            "תלות היסטורית שלא נפתרה: "
            f"{progress.unresolved_historical_dependencies}. "
            "המחלוקת ההיסטורית נשארת פתוחה. אין להכריע בה במסך הזה, והיא אינה סגורה."
        )
    if progress.required_inspection_complete:
        parts.append("בדיקת החובה הושלמה. זה אינו אישור של התמלול ואין כאן סגירה.")
    return " ".join(parts)


def alternative_caption(alternative: ReadingAlternative) -> str:
    """Hebrew control label. The alternative id stays on the input, not the text."""

    role = alternative.provenance.role
    providers = list(alternative.provenance.providers)
    if role == "third_gpt":
        label = "בחירת קריאה נוספת שהציע GPT"
    elif role == "third_grok":
        label = "בחירת קריאה נוספת שהציע Grok"
    elif providers == ["gpt"]:
        label = "בחירת הקריאה של GPT"
    elif providers == ["grok"]:
        label = "בחירת הקריאה של Grok"
    elif providers == ["gpt", "grok"]:
        label = "בחירת הקריאה המשותפת של GPT ושל Grok"
    elif role == "candidate_x":
        label = "בחירת מועמד שנרשם, X"
    elif role == "candidate_y":
        label = "בחירת מועמד שנרשם, Y"
    else:
        label = "בחירת קריאה שנרשמה"
    if alternative.text == "":
        return label + ": אין כאן טקסט"
    return label


def diplomatic_preview(decision: ReconciledDecision) -> str | None:
    """Join stored partial spans. This preview does not remove an alternative."""

    spans = decision.partial_agreements or []
    if not spans:
        return None
    parts: list[str] = []
    for span in spans:
        if span.role == "ADOPTED":
            parts.append(span.gpt_text)
        else:
            parts.append(f"[{span.gpt_text} / {span.grok_text}]")
    return "".join(parts)


def _quote(text: str, limit: int = 180) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


def _shown(text: str) -> str:
    if text == "":
        return "היעדר טקסט"
    return f"«{_quote(text)}»"


def contract_sentence(case: EvidenceCase) -> str:
    """Keep historical V1 assessments distinct from the later V2 contract."""

    if case.challenge_contract != "EVIDENCE_BOUND_V2":
        return (
            "האתגור נרשם לפי החוזה ההיסטורי. "
            "ההערכה שנשמרה אינה החוזה המאוחר, ואין להסיק ממנה תמיכה לפי הכללים החדשים."
        )
    assessments = (case.gpt_evidence_assessment, case.grok_evidence_assessment)
    if "TENTATIVE_SUPPORT" in assessments:
        return "נרשמה העדפה זהירה לפי החוזה המאוחר. זו המלצה, לא קריאה שנפתרה."
    if assessments == ("SUPPORTS_DECISION", "SUPPORTS_DECISION"):
        return "שני המודלים רשמו תמיכה מספיקה לפי החוזה המאוחר. זו אינה החלטה אנושית."
    return "לפי החוזה המאוחר, לא נרשמה תמיכה מספיקה ליישוב אוטומטי."


def explain_case(
    case: EvidenceCase,
    decision: ReconciledDecision | None,
    proposal: PendingProposalRecord | None = None,
) -> str:
    """Deterministic Hebrew description. It does not invent a visual finding."""

    if case.presentation == "apparatus_recovery":
        return " ".join(
            [
                REVIEW_QUESTION_HE,
                INCORRECT_ASSOCIATION_HE,
                CHALLENGE_DISTINCTION_HE,
                _location_explanation(case, proposal),
            ]
        )
    if case.presentation == "historical_defective_occurrence":
        return " ".join([HISTORICAL_CASE_HE, _location_explanation(case, proposal)])
    sentences: list[str] = []
    gpt = case.gpt_text
    grok = case.grok_text
    if gpt == "" or grok == "":
        absent = "GPT" if gpt == "" else "Grok"
        present_name = "Grok" if gpt == "" else "GPT"
        present = grok if gpt == "" else gpt
        sentences.append(
            f"{absent} לא כלל טקסט במקום הזה. {present_name} קרא: {_shown(present)}. "
            "אחת החלופות היא היעדר טקסט, והיא ניתנת לבחירה. היעדר טקסט אינו הימנעות."
        )
    elif gpt == grok:
        sentences.append(f"שתי הקריאות המקוריות מציגות אותו טקסט: {_shown(gpt)}.")
    else:
        sentences.append(f"GPT קרא: {_shown(gpt)}. Grok קרא: {_shown(grok)}.")
    thirds = [
        item
        for item in case.alternatives
        if item.provenance.role in {"third_gpt", "third_grok"}
    ]
    if thirds:
        pieces = []
        for item in thirds:
            who = "GPT" if item.provenance.role == "third_gpt" else "Grok"
            pieces.append(f"{who} הציע {_shown(item.text)}")
        joined = pieces[0] if len(pieces) == 1 else " ו-".join(pieces)
        sentences.append(f"במהלך האתגור {joined}.")
    if case.requirement == "technical_equivalence":
        sentences.append(
            "ההבדל הוא בייצוג פיסוק שאושר כשקיל. "
            f"הקריאה האחידה היא {_shown(case.canonical_reading or '')}. "
            "אין צורך בהחלטה אנושית."
        )
    elif case.requirement == "optional":
        sentences.append(
            "הסוכנים בחרו קריאה. זו בחירה של המודלים, לא אימות אנושי. "
            "אפשר לבדוק אותה ולשנות אותה."
        )
    else:
        sentences.append("הסוכנים לא יישבו את המחלוקת. נדרשת בדיקה אנושית.")
    if case.challenge_evidence_status != "reconciled":
        sentences.append(_CHALLENGE_EVIDENCE_HE[case.challenge_evidence_status])
    if decision is not None and decision.partial_agreements:
        sentences.append("התצוגה החלקית אינה מחליפה את החלופות המלאות.")
    sentences.append(contract_sentence(case))
    sentences.append(_location_explanation(case, proposal))
    return " ".join(sentences)


_CHALLENGE_EVIDENCE_HE = {
    "partial": "התקבלה עדות מאתגר אחד. אין יישוב, ואין קבלה אוטומטית.",
    "failed": "האתגור נכשל. אין יישוב.",
    "terminated": "האתגור הופסק על ידי המפעיל. אין דחייה מאושרת של הספק ואין יישוב.",
    "not_selected": "המחלוקת לא נבחרה לאתגור.",
    "unavailable": "אין עדות אתגור.",
    "incomplete": "עדות האתגור אינה שלמה. אין יישוב.",
}


def _location_explanation(
    case: EvidenceCase, proposal: PendingProposalRecord | None
) -> str:
    if case.requirement == "technical_equivalence":
        return "שקילות פיסוק אינה דורשת איתור חזותי."
    if proposal is None:
        return (
            "עדיין לא בוצע איתור. אין מיקום מקור מאושר. "
            "מוצג העמוד המלא, בלי מסגרת מומצאת."
        )
    if proposal.synthetic_fixture:
        prefix = "המלבן הזה הוא נתון בדיקה, לא ממצא של מודל. "
    else:
        prefix = ""
    visual = proposal.proposal
    if visual.status == "ERROR":
        if proposal_withheld_for_uncertain_occurrence(visual):
            return (
                prefix + "לא ניתן היה לזהות בוודאות לאיזה מופע בטקסט מתייחסת המחלוקת, "
                "ולכן לא מוצג מיקום משוער."
            )
        return prefix + "בקשת המיקום נכשלה. אין תיבה. זו תקלה טכנית, לא היעדר כתב."
    sentence = _where_sentence(visual, None)
    if visual.status == "NOT_FOUND":
        return prefix + "האיתור הושלם בלי אזור. " + sentence
    return prefix + sentence


def ordered_cases(session: HumanVerificationSession) -> list[ReviewedCase]:
    """Required cases, then optional cases, then technical equivalences."""

    ranked = list(enumerate(session.cases()))

    def _order(item: tuple[int, ReviewedCase]) -> tuple[int, int]:
        case = item[1].case
        if case.presentation == "apparatus_recovery":
            group = 0
        elif case.presentation == "historical_defective_occurrence":
            group = 3
        else:
            group = _REQUIREMENT_ORDER[case.requirement]
        return (group, item[0])

    ranked.sort(key=_order)
    return [item for _index, item in ranked]


def sealed_pages(
    reviews_dir: Path, batch_id: str, document_id: int
) -> list[SealedPage]:
    """Original page files whose bytes match the checkpoint. No crop is added."""

    state_path = controller_dir(reviews_dir, batch_id) / "state.json"
    try:
        state = ReviewBatchState.model_validate_json(
            state_path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise HumanVerificationIntegrityError(
            "review checkpoint is not readable"
        ) from exc
    document = find_document(state, document_id)
    root = document_root(reviews_dir, batch_id, document_id)
    pages: list[SealedPage] = []
    seen: set[str] = set()
    for page in document.pages:
        name = _safe_page_name(page)
        if name in seen:
            raise HumanVerificationIntegrityError(
                "sealed pages collide in the workspace"
            )
        seen.add(name)
        path = contained(root, root / "input" / name)
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise HumanVerificationIntegrityError(
                f"sealed page image {page.page_id} is missing"
            ) from exc
        if sha256_bytes(data) != page.sha256:
            raise HumanVerificationIntegrityError(
                f"sealed page {page.page_id} does not match the review record"
            )
        pages.append(
            SealedPage(
                page_id=page.page_id,
                relative_path=name,
                sha256=page.sha256,
                width=page.width,
                height=page.height,
            )
        )
    return pages


def _safe_page_name(page: PageAsset) -> str:
    name = page.original_filename
    if (
        not name
        or name in {".", ".."}
        or "/" in name
        or "\\" in name
        or name.startswith(".")
    ):
        raise HumanVerificationIntegrityError(
            f"sealed page {page.page_id} has no usable image name"
        )
    return name


def _stored_decisions(
    session: HumanVerificationSession,
) -> dict[str, ReconciledDecision]:
    evidence = session.evidence
    comparison_path = (
        document_root(session.reviews_dir, evidence.batch_id, evidence.document_id)
        / "comparison"
        / "comparison.json"
    )
    try:
        comparison_bytes = comparison_path.read_bytes()
    except OSError as exc:
        raise HumanVerificationIntegrityError(
            "comparison artifact is not readable"
        ) from exc
    if sha256_bytes(comparison_bytes) != evidence.comparison_sha256:
        raise HumanVerificationIntegrityError(
            "comparison file does not match the recorded comparison"
        )
    state_path = controller_dir(session.reviews_dir, evidence.batch_id) / "state.json"
    try:
        state = ReviewBatchState.model_validate_json(
            state_path.read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise HumanVerificationIntegrityError(
            "review checkpoint is not readable"
        ) from exc
    document = find_document(state, evidence.document_id)
    return {item.dispute_id: item for item in document.reconciled_decisions}


def load_review_proposals(
    reviews_dir: Path, session: HumanVerificationSession, pages: list[SealedPage]
) -> dict[str, PendingProposalRecord]:
    """Read a sidecar when one exists. A missing file is not a failed localization."""

    evidence = session.evidence
    path = (
        document_root(reviews_dir, evidence.batch_id, evidence.document_id)
        / "localization"
        / "pending_visual_proposals.json"
    )
    if not path.is_file():
        return {}
    found: dict[str, PendingProposalRecord] = {}
    cases = [item.case for item in session.cases()]
    for page in pages:
        page_cases = [case for case in cases if case.page_id == page.page_id]
        found.update(
            proposals_for_workspace(
                path,
                page_cases,
                page_sha256=page.sha256,
                page_width=page.width,
                page_height=page.height,
                comparison_sha256=evidence.comparison_sha256,
            )
        )
    return found


def render_workspace_html(
    session: HumanVerificationSession,
    *,
    token: str,
    pages: list[SealedPage],
    preview_label: str,
    proposals: dict[str, PendingProposalRecord] | None = None,
    display_notes: dict[str, str] | None = None,
) -> str:
    """One Hebrew case at a time. Every inserted value is escaped."""

    decisions = _stored_decisions(session)
    cases = ordered_cases(session)
    located = {} if proposals is None else proposals
    notes = {} if display_notes is None else display_notes
    if not cases:
        raise HumanVerificationIntegrityError("human review queue is empty")
    by_page = {item.page_id: item for item in pages}
    progress = session.progress()
    unchallenged = list(session.evidence.unchallenged_substantive_ids)
    effective = session.effective_decisions()
    document_id = session.evidence.document_id
    articles: list[str] = []
    for rank, item in enumerate(cases, start=1):
        decision = decisions.get(item.case.dispute_id)
        if (
            decision is None
            and item.case.presentation != "apparatus_recovery"
            and item.case.challenge_evidence_status == "reconciled"
        ):
            raise HumanVerificationIntegrityError(
                f"{item.case.dispute_id} is missing its stored dispute"
            )
        articles.append(
            _case_article(
                rank=rank,
                document_id=document_id,
                reviewed=item,
                decision=decision,
                page=by_page.get(item.case.page_id),
                effective=effective.get(item.case.dispute_id),
                history=session.history(item.case.dispute_id),
                active=rank == 1,
                proposal=located.get(item.case.dispute_id),
                display_note=notes.get(item.case.dispute_id, ""),
            )
        )
    notice = preview_label.strip() or (
        "סביבת בדיקה מקומית. אין כאן סגירה ואין כאן אישור של התמלול."
    )
    lines = [
        "<!DOCTYPE html>",
        '<html lang="he" dir="rtl">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="referrer" content="same-origin">',
        f'<meta name="review-token" content="{_esc(token)}">',
        "<title>בדיקת תמלול</title>",
        "<style>",
        _STYLE,
        _DECISION_STYLE,
        "</style>",
        "</head>",
        "<body>",
        "<nav>",
        '<button type="button" id="prev">הקודם</button>',
        '<div class="progress">',
        '<span id="position">1 מתוך 1</span>',
        '<span id="case-meta"></span>',
        '<span id="view-status"></span>',
        "</div>",
        '<button type="button" id="next">הבא</button>',
        '<div class="view-controls">',
        '<button type="button" id="fit-page">עמוד מלא</button>',
        '<button type="button" id="focus-region">מיקוד על המחלוקת</button>',
        '<button type="button" id="zoom-out">התרחקות</button>',
        '<button type="button" id="zoom-in">התקרבות</button>',
        '<button type="button" id="move-overlay" disabled>הזזת מסגרת</button>',
        '<button type="button" id="hide-overlay" disabled>הסתרת מסגרת</button>',
        '<button type="button" id="show-overlay" disabled>הצגת מסגרת</button>',
        '<button type="button" id="reset-overlay" disabled>החזרה למקום השמור</button>',
        '<button type="button" id="jump-required">חובה</button>',
        '<button type="button" id="jump-optional">רשות</button>',
        '<label><input id="show-technical" type="checkbox"> עיון בשקילות טכנית</label>',
        "</div>",
        f'<p id="review-progress">{_esc(progress_text(progress, unchallenged))}</p>',
        '<p id="overlay-notice"></p>',
        "</nav>",
        "<main>",
        f'<p class="banner unchallenged">{_esc(notice)}</p>',
    ]
    if unchallenged:
        lines.append(
            '<p class="banner unchallenged">נשארו מחלוקות מהותיות שלא נכנסו לאתגור. '
            "הן אינן חלק מהתור הזה.</p>"
        )
    lines.extend(articles)
    lines.extend(
        [
            "</main>",
            '<dialog id="unsaved-dialog">',
            "<p>יש במקרה הזה שינוי שלא נשמר.</p>",
            "<menu>",
            '<button type="button" class="save-first">שמירת ההחלטה</button>',
            '<button type="button" class="discard">ביטול השינוי</button>',
            '<button type="button" class="keep">להישאר במקרה</button>',
            "</menu>",
            "</dialog>",
            '<details class="packet-notes">',
            "<summary>הערות</summary>",
            "<ul>",
            "<li>השמירה נרשמת רק ביומן ההחלטות, ורק אחרי לחיצה על שמירת ההחלטה.</li>",
            "<li>בדיקה שהושלמה אינה אישור של התמלול ואינה סוגרת את האתגור.</li>",
            "<li>אין קואורדינטה מאושרת במקרים האלה. מסגרת כחולה היא הצעת מיקום, לא אישור.</li>",
            "<li>שמירת ההחלטה אינה מאשרת מיקום ואינה משנה את קובץ האיתור.</li>",
            "<li>הזזת המסגרת היא תצוגה זמנית בלבד. היא אינה מתקנת את המיקום השמור ואינה מאשרת אותו.</li>",
            "</ul>",
            "</details>",
            "<script>",
            _SCRIPT,
            "</script>",
            "<script>",
            _DECISION_SCRIPT,
            "</script>",
            "<script>",
            _OVERLAY_SCRIPT,
            "</script>",
            "</body>",
            "</html>",
            "",
        ]
    )
    return "\n".join(lines)


def render_integrity_html(message: str) -> str:
    """Visible failure. A corrupt journal is not an empty review."""

    return "\n".join(
        [
            "<!DOCTYPE html>",
            '<html lang="he" dir="rtl">',
            "<head><meta charset='utf-8'><title>בדיקת תמלול</title></head>",
            "<body>",
            "<h1>לא ניתן לפתוח את יומן ההחלטות</h1>",
            f"<p>{_esc(message)}</p>",
            "<p>לא נשמר דבר, והיומן לא רוקן. טענו מחדש אחרי בדיקת הקובץ.</p>",
            "</body></html>",
            "",
        ]
    )


def _case_article(
    *,
    rank: int,
    document_id: int,
    reviewed: ReviewedCase,
    decision: ReconciledDecision | None,
    page: SealedPage | None,
    effective: EffectiveHumanDecision | None,
    history: list[HumanDecisionEvent],
    active: bool,
    proposal: PendingProposalRecord | None = None,
    display_note: str = "",
) -> str:
    case = reviewed.case
    if case.presentation == "historical_defective_occurrence":
        label = "עדות היסטורית"
        requirement_attr = "historical_evidence"
    elif case.presentation == "apparatus_recovery":
        label = "חובה"
        requirement_attr = "required"
    else:
        label = queue_label(case.requirement)
        requirement_attr = case.requirement
    status = _location_status(case, proposal)
    withheld = ""
    if proposal is not None and proposal_withheld_for_uncertain_occurrence(
        proposal.proposal
    ):
        withheld = 'data-withheld-reason="occurrence_identity" '
    auto_focus = (
        proposal is not None
        and case.adjudicable
        and proposal.proposal.status == "PROPOSED"
        and len(proposal.proposal.boxes) == 1
    )
    page_label = _page_label(case.page_id)
    active_class = "case active" if active else "case"
    return "\n".join(
        [
            f'<article class="{active_class}" id="case-{_esc(case.dispute_id)}" '
            f'data-requirement="{_esc(requirement_attr)}" '
            f'data-queue-label="{_esc(label)}" '
            f'data-document="{document_id}" '
            f'data-page-id="{_esc(case.page_id)}" '
            f'data-page-label="{_esc(page_label)}" '
            f'data-pilot="0" '
            f'data-location-status="{status}" '
            f"{withheld}"
            f'data-auto-focus="{1 if auto_focus else 0}" '
            f'data-challenge-evidence="{_esc(case.challenge_evidence_status)}" '
            f'data-category="{_esc(case.category)}">',
            '<div class="layout">',
            '<div class="read">',
            f'<p class="kicker">{_esc(label)} · מסמך {document_id} · '
            f"עמוד {_esc(page_label)} · מקרה {rank}</p>",
            "<h2>מה בודקים?</h2>",
            '<section class="disagreement">'
            f"<p>{_esc(explain_case(case, decision, proposal))}</p></section>",
            _display_note_html(display_note),
            _proposal_jumps(proposal),
            _preview_html(decision),
            '<div class="readings">',
            "<div><h3>GPT</h3>",
            _source_reading(case.gpt_text),
            "</div>",
            "<div><h3>Grok</h3>",
            _source_reading(case.grok_text),
            "</div>",
            "</div>",
            _model_choice_html(case),
            _effective_html(effective),
            _decision_controls(case, effective),
            _technical_html(case, decision, history),
            "</div>",
            _image_html(page, document_id, page_label, proposal),
            "</div>",
            "</article>",
        ]
    )


def _source_reading(text: str) -> str:
    if text == "":
        return '<p class="empty">אין כאן טקסט. זו הקריאה שנרשמה, לא שדה ריק.</p>'
    return _reading(text)


def _display_note_html(note: str) -> str:
    if not note.strip():
        return ""
    return f'<p class="banner">{_esc(note)}</p>'


def _preview_html(decision: ReconciledDecision | None) -> str:
    if decision is None:
        return ""
    preview = diplomatic_preview(decision)
    if preview is None:
        return ""
    return (
        "<h3>תצוגה חלקית</h3>"
        '<p class="hint">זו אינה רשימת החלופות. החלופות המלאות מופיעות לבחירה.</p>'
        + _reading(preview)
    )


def _model_choice_html(case: EvidenceCase) -> str:
    if case.requirement == "technical_equivalence":
        return (
            "<h3>קריאה אחידה</h3>"
            + _reading(case.canonical_reading or "")
            + '<p class="hint">זו תוצאה של שקילות פיסוק, לא החלטה אנושית.</p>'
        )
    if not case.model_selected_reading:
        return ""
    return (
        "<h3>הקריאה שהמודלים בחרו</h3>"
        + _reading(case.model_selected_reading)
        + '<p class="hint">זו אינה החלטה אנושית.</p>'
    )


def _effective_html(effective: EffectiveHumanDecision | None) -> str:
    if effective is None:
        return '<p class="hint">אין החלטה אנושית שמורה.</p>'
    if effective.action == "abstain":
        return (
            '<p class="banner">נשמרה בדיקה ללא הכרעה. '
            "התוכן לא הוכרע, ואין כאן קריאה אנושית.</p>"
        )
    if effective.empty_reading or (
        effective.action == "select_alternative" and effective.selected_text == ""
    ):
        return '<p class="banner">נשמרה קריאה אנושית: אין כאן טקסט.</p>'
    text = (
        effective.selected_text
        if effective.action == "select_alternative"
        else effective.human_text
    )
    return "<h3>הקריאה האנושית השמורה</h3>" + _reading(text or "")


def _decision_controls(
    case: EvidenceCase, effective: EffectiveHumanDecision | None
) -> str:
    if case.presentation == "historical_defective_occurrence":
        return (
            '<p class="hint">אין כאן טופס הכרעה. המחלוקת ההיסטורית נשארת לא פתורה, '
            "והשאלה המטעה אינה נושא הבדיקה.</p>"
        )
    if not case.adjudicable:
        return (
            '<p class="hint">שקילות טכנית אינה מבקשת החלטה אנושית. '
            "לא נרשמה כאן החלטה.</p>"
        )
    saved_value, saved_text, sequence = _saved_choice(effective)
    saved = _json_for_html(
        {"value": saved_value, "text": saved_text, "sequence": sequence}
    )
    contract = case.challenge_contract or ""
    reconciliation = (
        ""
        if case.reconciliation_sha256 is None
        else f' data-reconciliation="{_esc(case.reconciliation_sha256)}"'
    )
    options = [
        _alternative_option(case, item, saved_value) for item in case.alternatives
    ]
    options.append(
        _radio(
            case.dispute_id,
            "__supply__",
            "קריאה אחרת",
            checked=saved_value == "__supply__",
            extra=(
                '<textarea class="human-text" autocomplete="off">'
                f"{_esc(saved_text) if saved_value == '__supply__' else ''}</textarea>"
            ),
        )
    )
    options.append(
        _radio(
            case.dispute_id,
            "__empty__",
            "אין כאן טקסט",
            checked=saved_value == "__empty__",
            extra='<p class="hint">זו קביעה אנושית שהמקום ריק. היא אינה הימנעות.</p>',
        )
    )
    options.append(
        _radio(
            case.dispute_id,
            "__abstain__",
            "בדקתי, אך לא הצלחתי להכריע",
            checked=saved_value == "__abstain__",
            extra=(
                '<p class="hint">הבדיקה נרשמת. התוכן נשאר לא מוכרע. '
                "בחירת המודל אינה נשמרת כהחלטה אנושית.</p>"
            ),
        )
    )
    return "\n".join(
        [
            f'<form class="decision" data-dispute-id="{_esc(case.dispute_id)}" '
            f'data-comparison="{_esc(case.comparison_sha256)}" '
            f"{reconciliation}"
            f'data-source="{_esc(case.source_bundle_sha256)}" '
            f'data-round="{case.challenge_round_index}" '
            f'data-contract="{_esc(contract)}">',
            f'<script type="application/json" class="saved-decision">{saved}</script>',
            "<fieldset>",
            "<legend>החלטה</legend>",
            *options,
            "</fieldset>",
            '<button type="button" class="save">שמירת ההחלטה</button>',
            '<p class="decision-status"></p>',
            "</form>",
        ]
    )


def _alternative_option(
    case: EvidenceCase, alternative: ReadingAlternative, saved_value: str
) -> str:
    note = ""
    if (
        case.presentation == "apparatus_recovery"
        and alternative.provenance.role == "original_grok"
    ):
        note = (
            '<p class="hint">הסימן ^ מציין סימון תיעודי של הוספה אפשרית. '
            "הוא אינו מוכיח שההוספה כתובה בדף.</p>"
        )
    elif (
        case.presentation == "apparatus_recovery"
        and alternative.provenance.role == "original_gpt"
    ):
        note = (
            '<p class="hint">זו הקריאה הדיפלומטית בלי סימון הוספה. '
            "גם היא כוללת את המילה à.</p>"
        )
    elif alternative.alternative_id in case.model_selected_alternative_ids:
        note = '<p class="model-note">המודלים בחרו קריאה זו. זו אינה החלטה אנושית.</p>'
    body = (
        '<p class="empty">אין כאן טקסט. זו חלופה שנרשמה, לא שדה ריק ולא הימנעות.</p>'
        if alternative.text == ""
        else _reading(alternative.text)
    )
    return _radio(
        case.dispute_id,
        alternative.alternative_id,
        alternative_caption(alternative),
        checked=saved_value == alternative.alternative_id,
        extra=body + note,
    )


def _radio(
    dispute_id: str, value: str, label: str, *, checked: bool, extra: str
) -> str:
    mark = " checked" if checked else ""
    return (
        f'<label class="option"><input type="radio" name="choice-{_esc(dispute_id)}" '
        f'value="{_esc(value)}"{mark}> {_esc(label)}{extra}</label>'
    )


def _saved_choice(
    effective: EffectiveHumanDecision | None,
) -> tuple[str, str, int | None]:
    if effective is None:
        return "", "", None
    if effective.action == "abstain":
        return "__abstain__", "", effective.sequence
    if effective.empty_reading:
        return "__empty__", "", effective.sequence
    if effective.action == "supply_reading":
        return "__supply__", effective.human_text or "", effective.sequence
    return effective.alternative_id or "", "", effective.sequence


def _technical_html(
    case: EvidenceCase,
    decision: ReconciledDecision | None,
    history: list[HumanDecisionEvent],
) -> str:
    if case.presentation == "apparatus_recovery":
        rows = [
            ("מזהה נושא השחזור", case.dispute_id),
            ("תלות היסטורית שלא נפתרה", case.historical_dependency_id),
            ("SHA-256 של ההשוואה ההיסטורית", case.comparison_sha256),
            (
                "SHA-256 של נושא השחזור",
                case.reconciliation_sha256
                if case.reconciliation_sha256 is not None
                else "לא נרשם",
            ),
        ]
        body = [
            f"<p>{_esc(CHALLENGE_DISTINCTION_HE)}</p>",
            "<dl>",
            *[_row(label, value) for label, value in rows if value],
            "</dl>",
            "<h3>היסטוריית החלטות</h3>",
            _history_html(history),
        ]
        return (
            '<details class="technical"><summary>פרטים טכניים</summary>'
            + "\n".join(body)
            + "</details>"
        )
    rows = [
        ("מזהה מחלוקת", case.dispute_id),
        ("חוזה אתגור", case.challenge_contract or "לא נרשם"),
        ("סיווג היסטורי", case.historical_result_class or "לא נרשם"),
        ("בסיס היסטורי", case.historical_basis or "לא נרשם"),
        ("החלטת אתגור", case.historical_decision or "לא נרשם"),
        ("הערכת GPT", case.gpt_evidence_assessment or "לא נרשמה"),
        ("הערכת Grok", case.grok_evidence_assessment or "לא נרשמה"),
        ("SHA-256 של ההשוואה", case.comparison_sha256),
        (
            "SHA-256 של היישוב",
            case.reconciliation_sha256
            if case.reconciliation_sha256 is not None
            else "לא נרשם",
        ),
        ("מצב עדות האתגור", case.challenge_evidence_status),
    ]
    for item in case.provider_challenge_evidence:
        rows.append((f"עדות שהתקבלה מ-{item.provider}", item.visual_evidence))
    body = ["<dl>", *[_row(label, value) for label, value in rows], "</dl>"]
    if case.presentation == "historical_defective_occurrence":
        body.insert(0, f"<p>{_esc(HISTORICAL_CASE_HE)}</p>")
    gpt_evidence = "" if decision is None else decision.gpt_visual_evidence or ""
    grok_evidence = "" if decision is None else decision.grok_visual_evidence or ""
    body.append("<h3>הסבר של GPT</h3>")
    body.append(_reading(gpt_evidence))
    body.append("<h3>הסבר של Grok</h3>")
    body.append(_reading(grok_evidence))
    body.append("<h3>היסטוריית החלטות</h3>")
    body.append(_history_html(history))
    return (
        '<details class="technical"><summary>פרטים טכניים</summary>'
        + "\n".join(body)
        + "</details>"
    )


def _history_html(events: list[HumanDecisionEvent]) -> str:
    items: list[str] = []
    for event in events:
        if event.action == "abstain":
            text = f"רשומה {event.sequence}: נבדק, ללא הכרעה."
        elif event.empty_reading:
            text = f"רשומה {event.sequence}: נקבע שאין טקסט."
        elif event.action == "supply_reading":
            text = f"רשומה {event.sequence}: קריאה שנכתבה: {event.human_text}"
        else:
            text = f"רשומה {event.sequence}: נבחרה חלופה {event.alternative_id}."
        items.append(f"<li>{_esc(text)}</li>")
    return '<ol class="history">' + "".join(items) + "</ol>"


def _row(label: str, value: str) -> str:
    return f"<dt>{_esc(label)}</dt><dd>{_esc(value)}</dd>"


def _location_status(case: EvidenceCase, proposal: PendingProposalRecord | None) -> str:
    if not case.adjudicable:
        return "not_applicable"
    if proposal is None:
        return "MISSING"
    return proposal.proposal.status


def _proposal_jumps(proposal: PendingProposalRecord | None) -> str:
    if proposal is None or proposal.proposal.status != "AMBIGUOUS":
        return ""
    buttons = _inspect_buttons(proposal.proposal, None)
    if not buttons:
        return ""
    return '<div class="region-jumps">' + "".join(buttons) + "</div>"


def _image_html(
    page: SealedPage | None,
    document_id: int,
    page_label: str,
    proposal: PendingProposalRecord | None = None,
) -> str:
    if page is None:
        return (
            '<div class="viewport"><p class="banner">תמונת העמוד לא זמינה. '
            "לא הומצא מיקום.</p></div>"
        )
    overlay = ""
    if (
        proposal is not None
        and proposal.proposal.page_image_sha256 == page.sha256
        and proposal.proposal.page_width == page.width
        and proposal.proposal.page_height == page.height
    ):
        overlay = _proposal_overlay(proposal.proposal)
    return (
        '<div class="viewport">'
        f'<div class="sheet" data-native-width="{page.width}" '
        f'data-native-height="{page.height}" style="width:100%">'
        f'<img class="page" draggable="false" src="{_esc(page.relative_path)}" '
        f'width="{page.width}" height="{page.height}" '
        f'alt="עמוד מקורי, מסמך {document_id}, עמוד {_esc(page_label)}">'
        f"{overlay}</div></div>"
    )


def _json_for_html(payload: dict[str, object]) -> str:
    return json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c")
