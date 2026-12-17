"""A rectangle drag must not pan the document image.

The operator-reported failure is a hit-tested pointer gesture: pressing on
the localization rectangle scrolled the page. Dispatching a script function
does not catch that, so this test drives a headless browser pointer.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from transcription_review_agent.review.browser_qa_isolation import (
    BrowserQaContext,
    require_isolated_browser_qa,
)
from transcription_review_agent.review.human_review_workspace import (
    _DECISION_STYLE,
    _OVERLAY_SCRIPT,
)
from transcription_review_agent.review.human_verification_packet import _SCRIPT, _STYLE

pytest.importorskip("playwright.sync_api")


def _page_html() -> str:
    image = (
        "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' "
        "width='1000' height='1000'%3E%3Crect width='1000' height='1000' "
        "fill='%23ddd'/%3E%3C/svg%3E"
    )
    narrow = (
        '<div class="proposal" data-region="0" data-nx="85000" data-ny="282500" '
        'data-nw="400000" data-nh="120000" data-ox="85000" data-oy="282500" '
        'data-original-left="8.5000%" data-original-top="28.2500%" '
        'style="left:8.5000%;top:28.2500%;width:40.0000%;height:12.0000%">'
        '<span class="proposal-caption">הצעת מיקום</span></div>'
    )
    band = (
        '<div class="proposal" data-region="0" data-nx="0" data-ny="640000" '
        'data-nw="1000000" data-nh="130000" data-ox="0" data-oy="640000" '
        'data-original-left="0.0000%" data-original-top="64.0000%" '
        'style="left:0.0000%;top:64.0000%;width:100.0000%;height:13.0000%">'
        '<span class="proposal-caption">הצעת מיקום</span></div>'
    )

    def article(case_id: str, title: str, overlay: str, active: bool) -> str:
        state = "case active" if active else "case"
        return (
            f'<article class="{state}" id="{case_id}" data-candidate-id="{case_id}" '
            'data-document="482" data-page-label="1" data-page-id="page_001" '
            'data-page-sha="abc" data-page-width="1000" data-page-height="1000" '
            f'data-location-status="{"PROPOSED" if overlay else "MISSING"}" '
            'data-auto-focus="0" data-queue-label="חובה">'
            '<div class="layout"><div class="read"><h2>'
            f"{title}</h2></div>"
            '<div class="viewport"><div class="sheet" data-native-width="1000" '
            'data-native-height="1000" style="width:100%">'
            f'<img class="page" draggable="false" alt="page" width="1000" height="1000" src="{image}">'
            f"{overlay}</div></div></div></article>"
        )

    return "\n".join(
        [
            "<!DOCTYPE html>",
            '<html lang="he" dir="rtl"><head><meta charset="utf-8"><style>',
            _STYLE,
            _DECISION_STYLE,
            "</style></head><body><nav>",
            '<button type="button" id="prev">הקודם</button>',
            '<div class="progress"><span id="position"></span><span id="case-meta"></span><span id="view-status"></span></div>',
            '<button type="button" id="next">הבא</button>',
            '<div class="view-controls">',
            '<button type="button" id="fit-page">עמוד מלא</button>',
            '<button type="button" id="focus-region">מיקוד</button>',
            '<button type="button" id="zoom-out">התרחקות</button>',
            '<button type="button" id="zoom-in">התקרבות</button>',
            '<button type="button" id="move-overlay">הזזת מסגרת</button>',
            '<button type="button" id="hide-overlay">הסתרת מסגרת</button>',
            '<button type="button" id="show-overlay">הצגת מסגרת</button>',
            '<button type="button" id="reset-overlay">החזרה למקום השמור</button>',
            '</div><p id="overlay-notice"></p></nav><main>',
            article("case-narrow", "narrow", narrow, True),
            article("case-band", "band", band, False),
            article("case-none", "none", "", False),
            "</main><script>",
            _SCRIPT,
            "</script><script>",
            _OVERLAY_SCRIPT,
            "</script></body></html>",
        ]
    )


def _measure(page) -> dict[str, object]:
    return page.evaluate(
        """() => {
          const article = document.querySelector('article.case.active');
          const viewport = article.querySelector('.viewport');
          const sheet = article.querySelector('.sheet');
          const box = article.querySelector('.proposal');
          return {
            id: article.id,
            armed: article.classList.contains('overlay-armed'),
            hidden: article.classList.contains('overlay-hidden'),
            pressed: document.getElementById('move-overlay').getAttribute('aria-pressed'),
            disabled: document.getElementById('move-overlay').disabled,
            notice: document.getElementById('overlay-notice').textContent,
            scrollLeft: viewport.scrollLeft,
            scrollTop: viewport.scrollTop,
            sheetWidth: sheet.style.width,
            box: box ? {left: box.style.left, top: box.style.top} : null
          };
        }"""
    )


def _zoom_and_center(page) -> None:
    for _ in range(4):
        page.click("#zoom-in")
    page.evaluate(
        "document.querySelector('article.case.active .proposal').scrollIntoView({block:'center', inline:'center'})"
    )


def _drag(page, x: float, y: float, dx: float, dy: float) -> None:
    page.mouse.move(x, y)
    page.mouse.down()
    page.mouse.move(x + dx, y + dy, steps=12)
    page.mouse.up()


def _box_point(page) -> dict[str, float]:
    point = page.evaluate(
        """() => {
          const box = document.querySelector('article.case.active .proposal');
          box.scrollIntoView({block: 'center', inline: 'center'});
          const rect = box.getBoundingClientRect();
          const x = Math.min(window.innerWidth - 20, Math.max(20, rect.left + 36));
          const y = Math.min(window.innerHeight - 20, Math.max(20, rect.top + Math.min(rect.height / 2, 24)));
          const hit = document.elementFromPoint(x, y);
          const hitName = hit ? ((hit.className && String(hit.className)) || hit.tagName) : null;
          return {x: x, y: y, hit: hitName, rect: {l: rect.left, t: rect.top, w: rect.width, h: rect.height}};
        }"""
    )
    if point["hit"] != "proposal":
        raise AssertionError(f"rectangle is not the pointer target: {point}")
    return point


def _image_point(page) -> dict[str, float]:
    point = page.evaluate(
        """() => {
          const viewport = document.querySelector('article.case.active .viewport');
          const bounds = viewport.getBoundingClientRect();
          for (let y = bounds.top + 24; y < bounds.bottom - 24; y += 18) {
            for (let x = bounds.left + 24; x < bounds.right - 24; x += 24) {
              const el = document.elementFromPoint(x, y);
              if (el && el.classList && el.classList.contains('page')) return {x: x, y: y};
            }
          }
          return null;
        }"""
    )
    if point is None:
        raise AssertionError("no image point outside the localization rectangle")
    return point


def test_overlay_drag_does_not_pan_the_image(tmp_path: Path) -> None:
    profile = tmp_path / "browser-profile"
    profile.mkdir()
    require_isolated_browser_qa(
        BrowserQaContext(
            headless=True,
            isolated_user_data_dir=str(profile),
        )
    )
    html_path = tmp_path / "review.html"
    html_path.write_text(_page_html(), encoding="utf-8")
    from playwright.sync_api import sync_playwright

    try:
        playwright = sync_playwright().start()
        context = playwright.chromium.launch_persistent_context(
            str(profile),
            headless=True,
            viewport={"width": 1400, "height": 900},
            args=["--no-first-run", "--no-default-browser-check"],
        )
    except Exception as exc:
        pytest.skip(f"isolated headless browser unavailable: {exc}")
    page = context.pages[0] if context.pages else context.new_page()
    try:
        page.goto(html_path.as_uri())
        page.wait_for_timeout(200)
        _zoom_and_center(page)
        page.click("#move-overlay")
        before = _measure(page)
        assert before["armed"] is True
        assert before["pressed"] == "true"
        origin = _box_point(page)
        _drag(page, origin["x"], origin["y"], 120, 55)
        moved = _measure(page)
        assert moved["scrollLeft"] == before["scrollLeft"]
        assert moved["scrollTop"] == before["scrollTop"]
        assert moved["sheetWidth"] == before["sheetWidth"]
        assert moved["box"]["left"] != before["box"]["left"]
        assert moved["box"]["top"] != before["box"]["top"]

        image = _image_point(page)
        _drag(page, image["x"], image["y"], -90, -40)
        panned = _measure(page)
        assert panned["box"] == moved["box"]
        assert (panned["scrollLeft"], panned["scrollTop"]) != (
            moved["scrollLeft"],
            moved["scrollTop"],
        )

        page.click("#zoom-in")
        _zoom_and_center(page)
        zoomed = _measure(page)
        origin = _box_point(page)
        _drag(page, origin["x"], origin["y"], 40, 30)
        after_zoom = _measure(page)
        assert after_zoom["scrollLeft"] == zoomed["scrollLeft"]
        assert after_zoom["scrollTop"] == zoomed["scrollTop"]
        assert after_zoom["sheetWidth"] == zoomed["sheetWidth"]
        assert after_zoom["box"]["left"] != zoomed["box"]["left"]

        page.click("#hide-overlay")
        hidden = _measure(page)
        assert hidden["hidden"] is True
        page.click("#show-overlay")
        assert _measure(page)["hidden"] is False
        page.click("#reset-overlay")
        reset = _measure(page)
        assert reset["box"]["left"].startswith("8.5")
        assert reset["box"]["top"].startswith("28.25")
        page.reload()
        page.wait_for_timeout(200)
        reloaded = _measure(page)
        assert reloaded["box"]["left"].startswith("8.5")
        assert reloaded["box"]["top"].startswith("28.25")
        assert reloaded["armed"] is False

        page.click("#next")
        page.wait_for_timeout(100)
        _zoom_and_center(page)
        page.click("#move-overlay")
        band_before = _measure(page)
        assert band_before["id"] == "case-band"
        assert band_before["box"]["left"].startswith("0")
        origin = _box_point(page)
        _drag(page, origin["x"], origin["y"], 110, -45)
        band = _measure(page)
        assert band["scrollLeft"] == band_before["scrollLeft"]
        assert band["scrollTop"] == band_before["scrollTop"]
        assert float(band["box"]["left"].rstrip("%")) > 1
        assert float(band["box"]["top"].rstrip("%")) < float(
            band_before["box"]["top"].rstrip("%")
        )

        page.click("#next")
        page.wait_for_timeout(100)
        empty = _measure(page)
        assert empty["id"] == "case-none"
        assert empty["box"] is None
        assert empty["disabled"] is True
        assert empty["armed"] is False
    finally:
        context.close()
        playwright.stop()
