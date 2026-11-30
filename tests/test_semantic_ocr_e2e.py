# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Optional real-model end-to-end tests for semantic OCR tagging."""

from __future__ import annotations

import hashlib
import os
import zlib
from pathlib import Path

import pikepdf
import pytest
from pdfminer.high_level import extract_text
from pikepdf import Array, Dictionary, Name, NumberTree
from PIL import Image, ImageDraw, ImageFont

from pdftopdfa.converter import convert_to_pdfa
from pdftopdfa.tagging import ensure_logical_structure
from pdftopdfa.utils import resolve_indirect
from pdftopdfa.verapdf import is_verapdf_available, validate_with_verapdf


def _model_directories() -> tuple[Path, Path]:
    detection = os.environ.get("PDFTOPDFA_TEST_OCR_DETECTION_MODEL_DIR")
    recognition = os.environ.get("PDFTOPDFA_TEST_OCR_RECOGNITION_MODEL_DIR")
    if bool(detection) != bool(recognition):
        pytest.fail("Both real OCR model directories must be configured together")
    if detection is None or recognition is None:
        pytest.skip("Real OCR model directories are not configured")
    return Path(detection), Path(recognition)


def _model_snapshot(model_directories: tuple[Path, Path]) -> tuple[object, ...]:
    entries = []
    roots = (
        (model_directories[0].parent,)
        if model_directories[0].parent == model_directories[1].parent
        else model_directories
    )
    for model_index, root in enumerate(roots):
        for path in (root, *sorted(root.rglob("*"))):
            stat = path.stat()
            digest = None
            if path.is_file():
                with path.open("rb") as model_file:
                    digest = hashlib.file_digest(model_file, "sha256").hexdigest()
            entries.append(
                (
                    model_index,
                    path.relative_to(root).as_posix(),
                    path.is_dir(),
                    stat.st_size,
                    stat.st_mtime_ns,
                    digest,
                )
            )
    return tuple(entries)


def _text_layer_words(path: Path) -> str:
    """Return the first page's text in content order without whitespace.

    pdfminer's layout analysis splits rotated text into single letters, so the
    text-layer checks read the page with PDFium instead.
    """
    import pypdfium2

    document = pypdfium2.PdfDocument(str(path))
    try:
        page = document[0]
        text_page = page.get_textpage()
        try:
            return "".join(text_page.get_text_range().upper().split())
        finally:
            text_page.close()
            page.close()
    finally:
        document.close()


def _roles(pdf: pikepdf.Pdf) -> set[str]:
    root = resolve_indirect(pdf.Root["/StructTreeRoot"])
    pending = [root.get("/K")]
    roles = set()
    while pending:
        value = resolve_indirect(pending.pop())
        if isinstance(value, Array):
            pending.extend(value)
        elif isinstance(value, Dictionary):
            role = resolve_indirect(value.get("/S"))
            if isinstance(role, Name):
                roles.add(str(role))
            if value.get("/Type") == Name.StructElem:
                pending.append(value.get("/K"))
    return roles


def _mixed_ocr_source(path: Path, *, rotation: int) -> None:
    image = Image.new("RGB", (800, 1000), "white")
    font_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "pdftopdfa"
        / "resources"
        / "fonts"
        / "LiberationSans-Regular.ttf"
    )
    # Pin BASIC layout: Pillow uses raqm only when a FriBiDi library happens to
    # be installed, and raqm's kerning would move the scanned glyphs.
    font = ImageFont.truetype(font_path, 68, layout_engine=ImageFont.Layout.BASIC)
    drawing = ImageDraw.Draw(image)
    # The raster maps 10 px to 1 pt with its top-left corner at (10, 110), so
    # this header baseline is at (15, 98.3) pt in 6.8 pt type, exactly like the
    # native text below. Blanking the native text, which uses an unencoded
    # Helvetica that OCRmyPDF's own redo mask misses, also blanks this scanned
    # copy, so OCR must recognize only the scanned body.
    drawing.text((50, 117), "NATIVE HDR", fill="black", font=font, anchor="ls")
    drawing.text((120, 500), "SCAN BODY 789", fill="black", font=font)

    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(100, 120))
    raster = pdf.make_stream(zlib.compress(image.tobytes()))
    raster["/Type"] = Name.XObject
    raster["/Subtype"] = Name.Image
    raster["/Width"] = image.width
    raster["/Height"] = image.height
    raster["/ColorSpace"] = Name.DeviceRGB
    raster["/BitsPerComponent"] = 8
    raster["/Filter"] = Name.FlateDecode
    font_resource = pdf.make_indirect(
        Dictionary(
            Type=Name.Font,
            Subtype=Name.Type1,
            BaseFont=Name.Helvetica,
        )
    )
    page.obj["/Resources"] = Dictionary(
        Font=Dictionary(F1=font_resource),
        XObject=Dictionary(Im0=raster),
    )
    page.obj["/Contents"] = pdf.make_stream(
        b"q 80 0 0 100 10 10 cm /Im0 Do Q\nBT /F1 6.8 Tf 15 98.3 Td (NATIVE HDR) Tj ET"
    )
    page.obj["/MediaBox"] = Array([0, 0, 100, 120])
    page.obj["/CropBox"] = Array([10, 10, 90, 110])
    page.obj["/Rotate"] = rotation
    page.obj["/UserUnit"] = 2
    link = pdf.make_indirect(
        Dictionary(
            Type=Name.Annot,
            Subtype=Name.Link,
            Rect=Array([14, 97, 65, 109]),
            Border=Array([0, 0, 0]),
            A=Dictionary(S=Name.URI, URI=pikepdf.String("https://example.test")),
            P=page.obj,
        )
    )
    page.obj["/Annots"] = Array([link])
    pdf.save(path)


def _content_markers(
    container: pikepdf.Page | pikepdf.Stream,
) -> tuple[tuple[str, str | None, int | None], ...]:
    markers = []
    for instruction in pikepdf.parse_content_stream(container):
        if (
            not isinstance(instruction, pikepdf.ContentStreamInstruction)
            or str(instruction.operator) != "BDC"
            or len(instruction.operands) < 2
        ):
            continue
        tag = str(resolve_indirect(instruction.operands[0]))
        properties = resolve_indirect(instruction.operands[1])
        if not isinstance(properties, Dictionary):
            continue
        artifact_type = resolve_indirect(properties.get("/Type"))
        mcid = resolve_indirect(properties.get("/MCID"))
        markers.append(
            (
                tag,
                str(artifact_type) if isinstance(artifact_type, Name) else None,
                int(mcid) if isinstance(mcid, int) else None,
            )
        )
    return tuple(markers)


def _structure_dictionaries(pdf: pikepdf.Pdf) -> tuple[Dictionary, ...]:
    root = resolve_indirect(pdf.Root["/StructTreeRoot"])
    pending = [root.get("/K")]
    values = []
    while pending:
        value = resolve_indirect(pending.pop())
        if isinstance(value, Array):
            pending.extend(value)
        elif isinstance(value, Dictionary):
            values.append(value)
            if value.get("/Type") == Name.StructElem:
                pending.append(value.get("/K"))
    return tuple(values)


@pytest.mark.parametrize("level", ["2a", "3a"])
def test_real_ocr_semantics_survive_reopen_and_pass_verapdf(
    tmp_path: Path,
    level: str,
) -> None:
    """Exercise recognition, manifest binding, tagging, persistence, and PDF/A."""
    detection, recognition = _model_directories()
    if not is_verapdf_available():
        pytest.skip("veraPDF is not installed")
    model_snapshot = _model_snapshot((detection, recognition))
    image = Image.new("RGB", (1800, 650), "white")
    font_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "pdftopdfa"
        / "resources"
        / "fonts"
        / "LiberationSans-Regular.ttf"
    )
    font = ImageFont.truetype(font_path, 96)
    drawing = ImageDraw.Draw(image)
    drawing.text((100, 90), "SEMANTIC OCR TEST 123", fill="black", font=font)
    drawing.text((100, 280), "Foerderung Groesse Rueckgabe", fill="black", font=font)
    source = tmp_path / "semantic-ocr-source.pdf"
    image.save(source, "PDF", resolution=300.0)
    output = tmp_path / f"semantic-ocr-{level}.pdf"

    try:
        result = convert_to_pdfa(
            source,
            output,
            level=level,
            ocr_languages=["de"],
            ocr_detection_model_dir=detection,
            ocr_recognition_model_dir=recognition,
            ocr_force=True,
            ocr_layout=True,
            validate=True,
        )
    finally:
        assert _model_snapshot((detection, recognition)) == model_snapshot

    assert result.success is True
    assert result.validation_failed is False
    assert validate_with_verapdf(output, flavour=level).compliant is True
    extracted = extract_text(output)
    assert "SEMANTIC OCR TEST" in extracted.upper()
    assert "\ufffd" not in extracted

    roundtrip = tmp_path / f"semantic-ocr-{level}-roundtrip.pdf"
    with pikepdf.Pdf.open(output) as pdf:
        root = resolve_indirect(pdf.Root["/StructTreeRoot"])
        forms = [
            item
            for item in pdf.objects
            if isinstance(item, pikepdf.Stream)
            and resolve_indirect(item.get("/Subtype")) == Name.Form
            and "/StructParents" in item
        ]
        assert len(forms) == 1
        form = forms[0]
        parent_tree = NumberTree(root["/ParentTree"])
        owners = resolve_indirect(parent_tree[int(form["/StructParents"])])
        assert isinstance(owners, Array)
        assert owners
        assert {"/Document", "/Div", "/P"} <= _roles(pdf)
        original_root = root.objgen
        preserved = ensure_logical_structure(pdf, semantic=True)
        assert preserved["structure_preserved"] is True
        assert preserved["structure_rebuilt"] is False
        assert preserved["semantic_repairs"] == 0
        assert pdf.Root["/StructTreeRoot"].objgen == original_root
        pdf.save(roundtrip)

    assert validate_with_verapdf(roundtrip, flavour=level).compliant is True


@pytest.mark.parametrize(
    ("level", "rotation"),
    [("2a", 0), ("3a", 90)],
)
def test_real_mixed_ocr_keeps_native_and_scan_semantics_once(
    tmp_path: Path,
    level: str,
    rotation: int,
) -> None:
    detection, recognition = _model_directories()
    if not is_verapdf_available():
        pytest.skip("veraPDF is not installed")
    model_snapshot = _model_snapshot((detection, recognition))
    source = tmp_path / f"mixed-ocr-source-{rotation}.pdf"
    output = tmp_path / f"mixed-ocr-{level}-{rotation}.pdf"
    _mixed_ocr_source(source, rotation=rotation)

    try:
        result = convert_to_pdfa(
            source,
            output,
            level=level,
            ocr_languages=["en"],
            ocr_detection_model_dir=detection,
            ocr_recognition_model_dir=recognition,
            ocr_layout=True,
            validate=True,
        )
    finally:
        assert _model_snapshot((detection, recognition)) == model_snapshot

    assert result.success is True
    assert result.validation_failed is False
    assert validate_with_verapdf(output, flavour=level).compliant is True
    words = _text_layer_words(output)
    assert words.count("NATIVEHDR") == 1
    assert words.count("SCANBODY789") == 1
    roundtrip = tmp_path / f"mixed-ocr-{level}-{rotation}-roundtrip.pdf"
    with pikepdf.Pdf.open(output) as pdf:
        page = pdf.pages[0]
        root = resolve_indirect(pdf.Root["/StructTreeRoot"])
        forms = [
            item
            for item in pdf.objects
            if isinstance(item, pikepdf.Stream)
            and resolve_indirect(item.get("/Subtype")) == Name.Form
            and "/StructParents" in item
        ]
        assert len(forms) == 1
        ocr_form = forms[0]
        page_markers = _content_markers(page)
        form_markers = _content_markers(ocr_form)
        assert [marker[2] for marker in page_markers if marker[2] is not None] == [0]
        assert ("/Artifact", "/Layout", None) in page_markers
        # The native header is blanked before recognition, so the OCR Form
        # holds only the scanned body and no OCR duplicate to demote.
        assert [marker[2] for marker in form_markers if marker[2] is not None] == [0]
        assert all(marker[0] != "/Artifact" for marker in form_markers)
        assert "/StructParents" in page.obj
        assert "/StructParents" in ocr_form
        assert int(page.obj["/StructParents"]) != int(ocr_form["/StructParents"])
        parent_tree = NumberTree(root["/ParentTree"])
        page_owners = resolve_indirect(parent_tree[int(page.obj["/StructParents"])])
        form_owners = resolve_indirect(parent_tree[int(ocr_form["/StructParents"])])
        assert isinstance(page_owners, Array) and len(page_owners) == 1
        assert isinstance(form_owners, Array) and len(form_owners) == 1
        assert isinstance(resolve_indirect(form_owners[0]), Dictionary)
        structure = _structure_dictionaries(pdf)
        mcrs = [item for item in structure if item.get("/Type") == Name.MCR]
        assert len(mcrs) == 2
        assert sum("/Stm" not in item for item in mcrs) == 1
        assert (
            sum(
                "/Stm" in item
                and resolve_indirect(item["/Stm"]).objgen == ocr_form.objgen
                and int(item["/MCID"]) == 0
                for item in mcrs
            )
            == 1
        )
        annotation = resolve_indirect(page.obj["/Annots"][0])
        assert annotation.get("/Subtype") == Name.Link
        assert "/StructParent" in annotation
        assert "/Tabs" not in page.obj
        assert {"/Document", "/Div", "/P", "/Link"} <= _roles(pdf)
        original_root = root.objgen
        preserved = ensure_logical_structure(pdf, semantic=True)
        assert preserved["structure_preserved"] is True
        assert preserved["structure_rebuilt"] is False
        assert pdf.Root["/StructTreeRoot"].objgen == original_root
        pdf.save(roundtrip)

    assert validate_with_verapdf(roundtrip, flavour=level).compliant is True


def _user_unit_redo_source(path: Path, *, encoded: bool) -> None:
    # 300 x 400 units at /UserUnit 2 with a 400 dpi scan: OCRmyPDF records
    # 800 dpi on the raster, which pdftopdfa renders at its 600 dpi
    # oversampling, so OCRmyPDF's own blank for the native text lands 4/3 as
    # far from the MediaBox origin, on SCAN MIDDLE.
    pixels_per_unit = 2 * 400 / 72
    image = Image.new(
        "L",
        (round(300 * pixels_per_unit), round(400 * pixels_per_unit)),
        255,
    )
    font_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "pdftopdfa"
        / "resources"
        / "fonts"
        / "LiberationSans-Regular.ttf"
    )
    font = ImageFont.truetype(
        font_path,
        round(18 * pixels_per_unit),
        layout_engine=ImageFont.Layout.BASIC,
    )
    drawing = ImageDraw.Draw(image)
    for (x, y), text in (((40, 40), "SCAN LOWER 789"), ((60, 130), "SCAN MIDDLE 456")):
        drawing.text(
            (round(x * pixels_per_unit), round((400 - y) * pixels_per_unit)),
            text,
            fill=0,
            font=font,
            anchor="ls",
        )

    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(300, 400))
    raster = pdf.make_stream(zlib.compress(image.tobytes()))
    raster["/Type"] = Name.XObject
    raster["/Subtype"] = Name.Image
    raster["/Width"] = image.width
    raster["/Height"] = image.height
    raster["/ColorSpace"] = Name.DeviceGray
    raster["/BitsPerComponent"] = 8
    raster["/Filter"] = Name.FlateDecode
    font_resource = Dictionary(
        Type=Name.Font,
        Subtype=Name.Type1,
        BaseFont=Name.Helvetica,
    )
    if encoded:
        font_resource["/Encoding"] = Name.WinAnsiEncoding
    page.obj["/Resources"] = Dictionary(
        Font=Dictionary(F1=pdf.make_indirect(font_resource)),
        XObject=Dictionary(Im0=raster),
    )
    page.obj["/Contents"] = pdf.make_stream(
        b"q 300 0 0 400 0 0 cm /Im0 Do Q\nBT /F1 18 Tf 40 100 Td (NATIVE HEADER) Tj ET"
    )
    page.obj["/UserUnit"] = 2
    pdf.save(path)


@pytest.mark.parametrize("encoded", [False, True], ids=["unencoded", "winansi"])
def test_real_redo_ocr_blanks_native_text_only_where_it_is_rendered(
    tmp_path: Path,
    encoded: bool,
) -> None:
    """Native text is recognized neither twice nor at the cost of scan text."""
    detection, recognition = _model_directories()
    if not is_verapdf_available():
        pytest.skip("veraPDF is not installed")
    model_snapshot = _model_snapshot((detection, recognition))
    source = tmp_path / "user-unit-redo-source.pdf"
    output = tmp_path / "user-unit-redo.pdf"
    _user_unit_redo_source(source, encoded=encoded)

    try:
        result = convert_to_pdfa(
            source,
            output,
            level="2b",
            ocr_languages=["en"],
            ocr_detection_model_dir=detection,
            ocr_recognition_model_dir=recognition,
            ocr_layout=True,
            validate=True,
        )
    finally:
        assert _model_snapshot((detection, recognition)) == model_snapshot

    assert result.success is True
    assert result.validation_failed is False
    words = _text_layer_words(output)
    assert words.count("NATIVEHEADER") == 1
    assert words.count("SCANMIDDLE456") == 1
    assert words.count("SCANLOWER789") == 1


@pytest.mark.parametrize("level", ["2a", "3a"])
@pytest.mark.parametrize(
    ("filename", "ocr_options"),
    [
        (
            "200+210 - C1+2 - Crop Bons.pdf",
            {"ocr_force": True},
        ),
    ],
    ids=["cropped-receipts-force"],
)
def test_real_test_document_ocr_is_stable_tagged_and_compliant(
    tmp_path: Path,
    level: str,
    filename: str,
    ocr_options: dict[str, bool],
) -> None:
    """Cover representative real scans with the configured immutable models."""
    detection, recognition = _model_directories()
    if not is_verapdf_available():
        pytest.skip("veraPDF is not installed")
    source = Path(__file__).resolve().parents[1] / "test_docs" / filename
    if not source.is_file():
        pytest.skip(f"Real-document regression fixture is missing: {source}")
    with source.open("rb") as source_file:
        source_digest = hashlib.file_digest(source_file, "sha256").hexdigest()
    model_snapshot = _model_snapshot((detection, recognition))
    output = tmp_path / f"{source.stem}-{level}.pdf"
    roundtrip = tmp_path / f"{source.stem}-{level}-roundtrip.pdf"

    try:
        result = convert_to_pdfa(
            source,
            output,
            level=level,
            ocr_languages=["de", "en"],
            ocr_detection_model_dir=detection,
            ocr_recognition_model_dir=recognition,
            ocr_layout=True,
            validate=True,
            **ocr_options,
        )

        assert result.success is True
        assert result.validation_failed is False
        assert validate_with_verapdf(output, flavour=level).compliant is True
        extracted = extract_text(output)
        assert sum(character.isalnum() for character in extracted) >= 10
        assert "\ufffd" not in extracted

        with pikepdf.Pdf.open(output) as pdf:
            root = resolve_indirect(pdf.Root["/StructTreeRoot"])
            assert isinstance(resolve_indirect(root.get("/ParentTree")), Dictionary)
            assert {"/Document", "/Div", "/P"} <= _roles(pdf)
            structure = _structure_dictionaries(pdf)
            assert any(item.get("/Type") == Name.MCR for item in structure)
            original_root = root.objgen
            preserved = ensure_logical_structure(pdf, semantic=True)
            assert preserved["structure_preserved"] is True
            assert preserved["structure_rebuilt"] is False
            assert pdf.Root["/StructTreeRoot"].objgen == original_root
            pdf.save(roundtrip)

        assert validate_with_verapdf(roundtrip, flavour=level).compliant is True
    finally:
        with source.open("rb") as source_file:
            assert (
                hashlib.file_digest(source_file, "sha256").hexdigest() == source_digest
            )
        assert _model_snapshot((detection, recognition)) == model_snapshot
