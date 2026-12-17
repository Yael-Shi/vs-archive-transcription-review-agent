"""Deterministic checks for the indexed-band experiment.

These tests do not call a provider. The pixel-coordinate contract stays in
place beside this experiment.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from transcription_review_agent.bundling.hashing import sha256_bytes, sha256_text
from transcription_review_agent.bundling.publish import canonical_json
from transcription_review_agent.review.errors import (
    ReviewIntegrityError,
    ReviewPathError,
    ReviewUsageError,
)
from transcription_review_agent.review.human_verification_packet import (
    _proposal_overlay,
)
from transcription_review_agent.review.indexed_band_localization import (
    EXPERIMENT_BAND_CONFIG,
    METHOD_VERSION,
    BandGenerationConfig,
    IndexedBandMaterials,
    build_experimental_record,
    build_indexed_band_materials,
    generate_bands,
    indexed_band_desktop_request,
    interpret_indexed_band_response,
    output_schema_text,
    paint_text,
    prepare_indexed_band_task,
    render_band_prompt,
    render_indexed_visual,
)
from transcription_review_agent.review.jpegutil import (
    decode_jpeg,
    encode_grayscale_dc_jpeg,
)
from transcription_review_agent.review.pending_localization import (
    PendingLocalizationInput,
    load_pending_sidecar,
    store_pending_proposal,
)
from transcription_review_agent.review.pending_localization import (
    output_schema_text as pixel_output_schema_text,
)
from transcription_review_agent.review.pngutil import decode_png
from transcription_review_agent.review.reproducible_localization import (
    ModelResponse,
    PilotCase,
    interpret_model_output,
)
from transcription_review_agent.review.visual_localization import (
    normalize_measured_pixels,
)

SMALL = BandGenerationConfig(
    band_height_px=40,
    overlap_px=16,
    max_contiguous_bands=2,
    max_union_height_numerator=1,
    max_union_height_denominator=4,
)
PAGE_SHA = "ab" * 32


@pytest.fixture(scope="module")
def page_file(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[Path, bytes, IndexedBandMaterials]:
    data = encode_grayscale_dc_jpeg(64, 400, [8] * 400)
    directory = tmp_path_factory.mktemp("band-page")
    path = directory / "page.jpg"
    path.write_bytes(data)
    materials = build_indexed_band_materials(data, SMALL)
    return path, data, materials


def _item(
    path: Path,
    data: bytes,
    *,
    dispute_id: str = "dsp_" + "a" * 16,
    subject_id: str = "lc_" + "a" * 20,
    gpt_text: str = "Charley",
    grok_text: str = "Charles",
    uncertain: bool = False,
) -> PendingLocalizationInput:
    return PendingLocalizationInput(
        subject_id=subject_id,
        batch_id="batch-000001",
        document_id=482,
        dispute_id=dispute_id,
        page_id="page_001",
        page_image_sha256=sha256_bytes(data),
        page_width=64,
        page_height=400,
        image_path=str(path),
        dispute_category="NAME_OR_ENTITY",
        requirement="required",
        comparison_sha256="cd" * 32,
        reconciliation_sha256="ef" * 32,
        source_bundle_sha256="12" * 32,
        gpt_text=gpt_text,
        grok_text=grok_text,
        alternatives=[("gpt", gpt_text), ("grok", grok_text)],
        provider_regions=[],
        context_notes=[],
        occurrence_uncertain=uncertain,
    )


def _reply(
    item: PendingLocalizationInput,
    materials: IndexedBandMaterials,
    status: str,
    selections: list[list[str]],
    **extra: object,
) -> str:
    body: dict[str, object] = {
        "candidate_id": item.subject_id,
        "dispute_id": item.dispute_id,
        "page_image_sha256": item.page_image_sha256,
        "manifest_sha256": materials.manifest_sha256,
        "status": status,
        "selections": [{"band_ids": ids} for ids in selections],
    }
    body.update(extra)
    return json.dumps(body)


def test_experiment_geometry_covers_the_document_page() -> None:
    bands = generate_bands(3000, 4000, EXPERIMENT_BAND_CONFIG)
    again = generate_bands(3000, 4000, EXPERIMENT_BAND_CONFIG)
    assert [band.model_dump() for band in bands] == [
        band.model_dump() for band in again
    ]
    assert bands[0].y == 0
    assert bands[-1].y + bands[-1].height == 4000
    assert len({band.band_id for band in bands}) == len(bands)
    assert all(
        band.x == 0 and band.width == 3000 and band.height == 520 for band in bands
    )
    for earlier, later in zip(bands, bands[1:], strict=False):
        assert earlier.y + earlier.height - later.y >= 200
    covered = 0
    for y in range(4000):
        assert any(band.y <= y < band.y + band.height for band in bands)
        covered += 1
    assert covered == 4000
    union = bands[1].y + bands[1].height - bands[0].y
    assert union == 840
    assert union * 4 <= 4000


def test_manifest_and_visual_are_deterministic(
    page_file: tuple[Path, bytes, IndexedBandMaterials],
) -> None:
    _path, data, materials = page_file
    again = build_indexed_band_materials(data, SMALL)
    assert again.manifest_sha256 == materials.manifest_sha256
    assert again.derived_sha256 == materials.derived_sha256
    assert canonical_json(materials.manifest) == canonical_json(again.manifest)
    width, height, rows, bpp = decode_jpeg(data)
    before = [bytes(row) for row in rows]
    derived = render_indexed_visual(
        rows,
        width=width,
        bpp=bpp,
        bands=list(materials.manifest.bands),
        gutter_px=SMALL.gutter_px,
    )
    assert [bytes(row) for row in rows] == before
    assert sha256_bytes(data) == sha256_bytes(page_file[0].read_bytes())
    parsed_w, parsed_h, parsed_rows, parsed_bpp = decode_png(derived)
    gutter = SMALL.gutter_px
    assert (parsed_w, parsed_h, parsed_bpp) == (width + gutter, height, bpp)
    assert bytes(parsed_rows[20][gutter * bpp :]) == bytes(rows[20])
    assert any(value != 255 for value in parsed_rows[20][:gutter])
    assert materials.manifest.derived_visual.page_origin_x == gutter
    assert (
        "not source coordinates" in materials.manifest.derived_visual.note.lower()
        or ("Source rectangles" in materials.manifest.derived_visual.note)
    )


def test_single_and_contiguous_bands_map_to_source_pixels(
    page_file: tuple[Path, bytes, IndexedBandMaterials],
) -> None:
    path, data, materials = page_file
    item = _item(path, data)
    first = materials.manifest.bands[0].band_id
    second = materials.manifest.bands[1].band_id
    one = interpret_indexed_band_response(
        item, materials, _reply(item, materials, "PROPOSED", [[first]])
    )
    two = interpret_indexed_band_response(
        item, materials, _reply(item, materials, "PROPOSED", [[first, second]])
    )
    assert one.accepted and one.source_rectangles == ((0, 0, 64, 40),)
    assert two.accepted and two.source_rectangles == ((0, 0, 64, 64),)
    assert two.selections == ((first, second),)
    expected = normalize_measured_pixels(
        x=0, y=0, width=64, height=64, page_width=64, page_height=400
    )
    assert two.normalized_boxes == (expected,)
    record = build_experimental_record(
        item,
        materials,
        "prompt",
        two,
        tool="synthetic",
        model_id="synthetic",
        synthetic=True,
    )
    assert record.proposal.method == "MODEL_PROPOSAL"
    assert record.proposal.provenance.method_version == METHOD_VERSION
    assert "did not supply pixel coordinates" in (record.proposal.explanation or "")
    overlay = _proposal_overlay(record.proposal)
    assert "left:0.0000%" in overlay
    assert "width:100.0000%" in overlay
    assert 'data-provenance="MODEL_PROPOSED"' in overlay


def test_ambiguous_alternatives_stay_separate(
    page_file: tuple[Path, bytes, IndexedBandMaterials],
) -> None:
    path, data, materials = page_file
    item = _item(path, data)
    bands = materials.manifest.bands
    result = interpret_indexed_band_response(
        item,
        materials,
        _reply(item, materials, "AMBIGUOUS", [[bands[0].band_id], [bands[3].band_id]]),
    )
    assert result.accepted and result.provider_status == "AMBIGUOUS"
    assert len(result.source_rectangles) == 2
    assert result.source_rectangles[0][1] != result.source_rectangles[1][1]
    merged_height = result.source_rectangles[1][1] + result.source_rectangles[1][3]
    assert merged_height > result.source_rectangles[0][3]
    record = build_experimental_record(
        item,
        materials,
        "prompt",
        result,
        tool="synthetic",
        model_id="synthetic",
        synthetic=True,
    )
    assert len(record.proposal.boxes) == 2
    assert "not merged" in (record.proposal.explanation or "")


def test_rejections_keep_no_rectangle(
    page_file: tuple[Path, bytes, IndexedBandMaterials],
) -> None:
    path, data, materials = page_file
    item = _item(path, data)
    bands = [band.band_id for band in materials.manifest.bands]
    cases = [
        _reply(item, materials, "PROPOSED", [["99"]]),
        _reply(item, materials, "PROPOSED", [[bands[0], bands[2]]]),
        _reply(item, materials, "PROPOSED", [bands[:3]]),
        _reply(item, materials, "AMBIGUOUS", [[bands[0]], [bands[1]]]),
        _reply(item, materials, "PROPOSED", [[bands[0]]], manifest_sha256="0" * 64),
        _reply(item, materials, "PROPOSED", [[bands[0]]], page_image_sha256="0" * 64),
        _reply(
            item, materials, "PROPOSED", [[bands[0]]], candidate_id="lc_" + "b" * 20
        ),
        "not json",
        _reply(
            item,
            materials,
            "PROPOSED",
            [[bands[0]]],
            boxes=[{"x": 1, "y": 2, "width": 3, "height": 4}],
        ),
        _reply(item, materials, "NOT_FOUND", [[bands[0]]]),
        _reply(item, materials, "PROPOSED", []),
    ]
    for payload in cases:
        result = interpret_indexed_band_response(item, materials, payload)
        assert result.accepted is False
        assert result.source_rectangles == ()
        assert result.normalized_boxes == ()
        with pytest.raises(ReviewUsageError):
            build_experimental_record(
                item,
                materials,
                "prompt",
                result,
                tool="synthetic",
                model_id="synthetic",
                synthetic=True,
            )
    uncertain = _item(
        path,
        data,
        dispute_id="dsp_" + "b" * 16,
        subject_id="lc_" + "b" * 20,
        uncertain=True,
    )
    refused = interpret_indexed_band_response(
        uncertain, materials, _reply(uncertain, materials, "PROPOSED", [[bands[0]]])
    )
    assert refused.accepted is False
    assert "occurrence is not identified" in refused.reason
    missing = interpret_indexed_band_response(
        item, materials, _reply(item, materials, "NOT_FOUND", [])
    )
    assert missing.accepted and missing.provider_status == "NOT_FOUND"
    assert missing.source_rectangles == ()


def test_full_page_band_is_rejected() -> None:
    data = encode_grayscale_dc_jpeg(64, 64, [4] * 64)
    config = BandGenerationConfig(
        band_height_px=80,
        overlap_px=16,
        max_contiguous_bands=2,
        max_union_height_numerator=1,
        max_union_height_denominator=4,
    )
    materials = build_indexed_band_materials(data, config)
    assert len(materials.manifest.bands) == 1
    item = PendingLocalizationInput(
        subject_id="lc_" + "c" * 20,
        batch_id="batch-000001",
        document_id=1,
        dispute_id="dsp_" + "c" * 16,
        page_id="page_001",
        page_image_sha256=sha256_bytes(data),
        page_width=64,
        page_height=64,
        image_path="unused",
        dispute_category="NAME_OR_ENTITY",
        requirement="required",
        comparison_sha256="cd" * 32,
        reconciliation_sha256="ef" * 32,
        source_bundle_sha256="12" * 32,
        gpt_text="one",
        grok_text="two",
        alternatives=[],
        provider_regions=[],
        context_notes=[],
        occurrence_uncertain=False,
    )
    result = interpret_indexed_band_response(
        item,
        materials,
        _reply(item, materials, "PROPOSED", [[materials.manifest.bands[0].band_id]]),
    )
    assert result.accepted is False
    assert "entire page" in result.reason


def test_prompt_has_band_ids_and_no_prior_rectangles(
    page_file: tuple[Path, bytes, IndexedBandMaterials],
) -> None:
    path, data, materials = page_file
    first = _item(path, data, gpt_text="Charley", grok_text="Charles")
    second = _item(
        path,
        data,
        dispute_id="dsp_" + "d" * 16,
        subject_id="lc_" + "d" * 20,
        gpt_text="soeur",
        grok_text="sœur",
    )
    left = render_band_prompt(
        first,
        materials,
        source_filename="page.jpg",
        derived_filename="indexed_bands.png",
        windows_source_path=r"C:\temp\page.jpg",
        windows_derived_path=r"C:\temp\indexed_bands.png",
        transport_request_id="task-1",
    )
    right = render_band_prompt(
        second,
        materials,
        source_filename="page.jpg",
        derived_filename="indexed_bands.png",
        transport_request_id="task-2",
    )
    assert "Charley" in left and "soeur" in right
    assert "band_ids_top_to_bottom" in left
    assert materials.manifest.bands[0].band_id in left
    assert left != right
    schema = json.loads(output_schema_text())
    assert "band_ids" in schema["properties"]["selections"]["items"]["properties"]
    assert "boxes" not in schema["properties"]
    for band in materials.manifest.bands:
        assert f"y: {band.y}" not in left
        assert f'"y": {band.y}' not in left
    for forbidden in ("2680", "3520", "2260", "unsuccessful", "INVESTIGATOR"):
        assert forbidden not in left
    assert "Do not return pixel positions" in left
    assert sha256_text(left) != sha256_text(right)


def test_prepare_copies_images_and_does_not_send(
    page_file: tuple[Path, bytes, IndexedBandMaterials],
    tmp_path: Path,
) -> None:
    path, data, materials = page_file
    item = _item(path, data)
    before = sha256_bytes(data)
    plan = prepare_indexed_band_task(
        item,
        tmp_path / "task",
        materials,
        windows_source_path=r"C:\temp\page.jpg",
        windows_derived_path=r"C:\temp\indexed_bands.png",
    )
    assert plan.executed is False
    assert sha256_bytes(path.read_bytes()) == before
    assert sha256_bytes(plan.source_image_path.read_bytes()) == before
    assert (
        sha256_bytes(plan.derived_image_path.read_bytes()) == materials.derived_sha256
    )
    assert "boxes" not in (tmp_path / "task" / "model_output_schema.json").read_text(
        encoding="utf-8"
    )
    stored = json.loads((tmp_path / "task" / "task.json").read_text(encoding="utf-8"))
    assert stored["executed"] is False
    assert stored["production_default"] is False
    assert stored["retries"] == 0
    request = indexed_band_desktop_request(
        plan, thread_id="thread-1", transport_request_id=plan.task_id
    )
    assert request.image_sha256 == (plan.source_sha256, plan.derived_sha256)
    assert plan.task_id in request.message
    assert plan.executed is False
    with pytest.raises(ReviewIntegrityError):
        prepare_indexed_band_task(item, tmp_path / "task", materials)
    with pytest.raises(ReviewPathError):
        prepare_indexed_band_task(
            item,
            tmp_path / "desktop_pilot" / "doc482_e2e_01" / "task",
            materials,
        )


def test_record_does_not_create_a_human_decision(
    page_file: tuple[Path, bytes, IndexedBandMaterials],
    tmp_path: Path,
) -> None:
    path, data, materials = page_file
    item = _item(path, data)
    result = interpret_indexed_band_response(
        item,
        materials,
        _reply(item, materials, "PROPOSED", [[materials.manifest.bands[0].band_id]]),
    )
    record = build_experimental_record(
        item,
        materials,
        "prompt",
        result,
        tool="synthetic",
        model_id="synthetic",
        synthetic=True,
    )
    destination = tmp_path / "localization" / "pending_visual_proposals.json"
    store_pending_proposal(destination, record)
    loaded = load_pending_sidecar(destination)
    assert loaded.records[0].proposal.status == "PROPOSED"
    assert loaded.decision_ledger_written is False
    assert list(tmp_path.rglob("decisions.jsonl")) == []


def test_pixel_coordinate_contract_remains() -> None:
    pixel_schema = pixel_output_schema_text()
    assert '"boxes"' in pixel_schema
    assert "band_ids" not in pixel_schema
    case = PilotCase(
        candidate_id="lc_" + "e" * 20,
        dispute_id="dsp_" + "e" * 16,
        document_id=482,
        page_id="page_001",
        page_image_sha256=PAGE_SHA,
        page_width=100,
        page_height=100,
        dispute_category="NAME_OR_ENTITY",
        gpt_text="left",
        grok_text="right",
        image_path="page.jpg",
    )
    payload = json.dumps(
        {
            "candidate_id": case.candidate_id,
            "page_image_sha256": case.page_image_sha256,
            "status": "PROPOSED",
            "boxes": [{"x": 10, "y": 10, "width": 20, "height": 20}],
        }
    )
    proposal = interpret_model_output(
        case,
        payload,
        ModelResponse(text=payload, model_id="synthetic", tool="synthetic"),
    )
    assert proposal.status == "PROPOSED"
    assert proposal.boxes[0].width == 200000


def test_bitmap_label_is_visible() -> None:
    rows = [bytearray([255, 255, 255]) * 40 for _ in range(30)]
    paint_text(rows, 40, 3, 2, 2, "01", (0, 0, 0), scale=2)
    assert any(value == 0 for row in rows for value in row)


def test_short_phrase_band_follows_the_occurrence_flag(
    page_file: tuple[Path, bytes, IndexedBandMaterials],
) -> None:
    """Band selection does not apply a separate word-count rule."""

    path, data, materials = page_file
    band = materials.manifest.bands[0].band_id
    short = _item(
        path,
        data,
        dispute_id="dsp_" + "d" * 16,
        subject_id="lc_" + "d" * 20,
        gpt_text="à la gare",
        grok_text="vers la gare",
        uncertain=False,
    )
    proposed = interpret_indexed_band_response(
        short, materials, _reply(short, materials, "PROPOSED", [[band]])
    )
    assert proposed.accepted and proposed.provider_status == "PROPOSED"
    missing = interpret_indexed_band_response(
        short, materials, _reply(short, materials, "NOT_FOUND", [])
    )
    assert missing.accepted and missing.provider_status == "NOT_FOUND"
    blocked = _item(
        path,
        data,
        dispute_id="dsp_" + "e" * 16,
        subject_id="lc_" + "e" * 20,
        gpt_text="à la gare",
        grok_text="vers la gare",
        uncertain=True,
    )
    refused = interpret_indexed_band_response(
        blocked, materials, _reply(blocked, materials, "PROPOSED", [[band]])
    )
    assert refused.accepted is False
    assert "occurrence is not identified" in refused.reason
