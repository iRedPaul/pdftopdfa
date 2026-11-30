# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Tests for font subsetting."""

import re
from io import BytesIO

import pikepdf
from conftest import new_pdf
from pikepdf import Array, Dictionary, Name, Stream

from pdftopdfa.fonts.subsetter import (
    FontSubsetter,
    SubsettingResult,
    _build_glyphnames_from_unicode,
    _build_macroman_glyphnames,
    _check_subsetting_allowed,
    _find_font_file,
    _generate_subset_prefix,
    _is_subset_font,
    _populate_from_encoding,
    _resolve_cidfont_used_gids,
    _resolve_simple_font_encoding,
    _subset_font_data,
)
from pdftopdfa.fonts.tounicode import (
    generate_cidfont_tounicode_cmap,
    generate_tounicode_cmap_data,
    parse_tounicode_cmap,
    parse_tounicode_cmap_sequences,
    validate_tounicode_cmap,
)


def _load_liberation_sans() -> bytes:
    """Loads LiberationSans-Regular.ttf for testing."""
    from importlib import resources

    font_path = (
        resources.files("pdftopdfa")
        / "resources"
        / "fonts"
        / "LiberationSans-Regular.ttf"
    )
    return font_path.read_bytes()


def _load_noto_sans_symbols2() -> bytes:
    """Loads the bundled ZapfDingbats replacement font."""
    from importlib import resources

    font_path = (
        resources.files("pdftopdfa")
        / "resources"
        / "fonts"
        / "NotoSansSymbols2-Regular.ttf"
    )
    return font_path.read_bytes()


def _make_embedded_truetype_font(pdf, font_name, font_data):
    """Helper: creates an embedded TrueType font with FontFile2.

    Returns the indirect font object.
    """
    font_stream = Stream(pdf, font_data)
    font_stream[Name.Length1] = len(font_data)

    font_descriptor = pdf.make_indirect(
        Dictionary(
            Type=Name.FontDescriptor,
            FontName=Name(f"/{font_name}"),
            Flags=32,
            FontBBox=Array([-500, -300, 1300, 1000]),
            ItalicAngle=0,
            Ascent=900,
            Descent=-200,
            CapHeight=700,
            StemV=80,
            FontFile2=pdf.make_indirect(font_stream),
        )
    )

    font = Dictionary(
        Type=Name.Font,
        Subtype=Name.TrueType,
        BaseFont=Name(f"/{font_name}"),
        FirstChar=0,
        LastChar=255,
        Widths=Array([600] * 256),
        Encoding=Name.WinAnsiEncoding,
        FontDescriptor=font_descriptor,
    )

    return pdf.make_indirect(font)


def _make_embedded_cidfont(pdf, font_name, font_data):
    """Helper: creates an embedded CIDFont (Type0) with FontFile2.

    Returns the indirect font object.
    """
    font_stream = Stream(pdf, font_data)
    font_stream[Name.Length1] = len(font_data)

    font_descriptor = pdf.make_indirect(
        Dictionary(
            Type=Name.FontDescriptor,
            FontName=Name(f"/{font_name}"),
            Flags=4,
            FontBBox=Array([-500, -300, 1300, 1000]),
            ItalicAngle=0,
            Ascent=900,
            Descent=-200,
            CapHeight=700,
            StemV=80,
            FontFile2=pdf.make_indirect(font_stream),
        )
    )

    desc_font = pdf.make_indirect(
        Dictionary(
            Type=Name.Font,
            Subtype=Name("/CIDFontType2"),
            BaseFont=Name(f"/{font_name}"),
            CIDToGIDMap=Name.Identity,
            FontDescriptor=font_descriptor,
            CIDSystemInfo=Dictionary(
                Registry=pikepdf.String("Adobe"),
                Ordering=pikepdf.String("Identity"),
                Supplement=0,
            ),
        )
    )

    font = Dictionary(
        Type=Name.Font,
        Subtype=Name.Type0,
        BaseFont=Name(f"/{font_name}"),
        Encoding=Name("/Identity-H"),
        DescendantFonts=Array([desc_font]),
    )

    return pdf.make_indirect(font)


def _make_embedded_cidfont_with_map(pdf, font_name, font_data, cid_to_gid):
    """Helper: creates an embedded CIDFont with an explicit CIDToGIDMap."""
    font_stream = Stream(pdf, font_data)
    font_stream[Name.Length1] = len(font_data)

    font_descriptor = pdf.make_indirect(
        Dictionary(
            Type=Name.FontDescriptor,
            FontName=Name(f"/{font_name}"),
            Flags=4,
            FontBBox=Array([-500, -300, 1300, 1000]),
            ItalicAngle=0,
            Ascent=900,
            Descent=-200,
            CapHeight=700,
            StemV=80,
            FontFile2=pdf.make_indirect(font_stream),
        )
    )

    max_cid = max(cid_to_gid, default=0)
    gid_data = bytearray((max_cid + 1) * 2)
    for cid, gid in cid_to_gid.items():
        gid_data[cid * 2 : cid * 2 + 2] = gid.to_bytes(2, "big")

    gid_map_stream = pdf.make_indirect(Stream(pdf, bytes(gid_data)))

    desc_font = pdf.make_indirect(
        Dictionary(
            Type=Name.Font,
            Subtype=Name("/CIDFontType2"),
            BaseFont=Name(f"/{font_name}"),
            CIDToGIDMap=gid_map_stream,
            FontDescriptor=font_descriptor,
            CIDSystemInfo=Dictionary(
                Registry=pikepdf.String("Adobe"),
                Ordering=pikepdf.String("Identity"),
                Supplement=0,
            ),
        )
    )

    font = Dictionary(
        Type=Name.Font,
        Subtype=Name.Type0,
        BaseFont=Name(f"/{font_name}"),
        Encoding=Name("/Identity-H"),
        DescendantFonts=Array([desc_font]),
    )

    return pdf.make_indirect(font)


class TestIsSubsetFont:
    """Tests for _is_subset_font."""

    def test_subset_prefix(self):
        """Detects 6-letter uppercase prefix + plus sign."""
        assert _is_subset_font("ABCDEF+Arial") is True

    def test_no_prefix(self):
        """Regular font names are not subsets."""
        assert _is_subset_font("Arial") is False

    def test_short_prefix(self):
        """Prefix shorter than 6 chars is not a subset tag."""
        assert _is_subset_font("ABC+Arial") is False

    def test_lowercase_prefix(self):
        """Lowercase prefix is not a subset tag."""
        assert _is_subset_font("abcdef+Arial") is False

    def test_mixed_case_prefix(self):
        """Mixed case prefix is not a subset tag."""
        assert _is_subset_font("AbCdEf+Arial") is False


class TestGenerateSubsetPrefix:
    """Tests for _generate_subset_prefix."""

    def test_format(self):
        """Prefix is 6 uppercase letters followed by +."""
        prefix = _generate_subset_prefix(b"font data")
        assert re.match(r"^[A-Z]{6}\+$", prefix)

    def test_deterministic(self):
        """Same font data always yields the same prefix."""
        assert _generate_subset_prefix(b"font data") == _generate_subset_prefix(
            b"font data"
        )

    def test_distinct_data_distinct_prefixes(self):
        """Different font data yields different prefixes (with high probability)."""
        prefixes = {_generate_subset_prefix(f"font {i}".encode()) for i in range(100)}
        # With 26^6 possibilities, 100 hashes should all be unique
        assert len(prefixes) == 100


class TestSubsetFontData:
    """Tests for _subset_font_data."""

    def test_unicode_cmap_ignores_variation_sequence_subtable(self):
        """A format-14 variation subtable without `.cmap` is safely ignored."""
        from types import SimpleNamespace

        from fontTools.ttLib.tables._c_m_a_p import cmap_format_14

        from pdftopdfa.fonts.subsetter import _get_unicode_cmap

        unicode_table = SimpleNamespace(
            platformID=3,
            platEncID=1,
            cmap={0x2714: "A"},
        )
        variation_table = cmap_format_14(14)
        variation_table.platformID = 0
        variation_table.platEncID = 5
        variation_table.uvsDict = {}
        tt_font = {
            "cmap": SimpleNamespace(tables=[unicode_table, variation_table]),
        }

        assert _get_unicode_cmap(tt_font) == {0x2714: "A"}

    def test_subset_reduces_size(self):
        """Subsetting with few glyphs produces smaller data."""
        font_data = _load_liberation_sans()
        # Only use a few character codes
        used_codes = {65, 66, 67}  # A, B, C

        result = _subset_font_data(font_data, used_codes, is_cid=False)

        assert result is not None
        assert len(result) < len(font_data)

    def test_subset_cid_mode(self):
        """CID mode preserves the original GID address space."""
        font_data = _load_liberation_sans()
        # Use a few GIDs
        used_codes = {36, 37, 38}

        result = _subset_font_data(font_data, used_codes, is_cid=True)

        assert result is not None
        assert len(result) < len(font_data)
        from fontTools.ttLib import TTFont

        original_font = TTFont(BytesIO(font_data))
        subsetted_font = TTFont(BytesIO(result))
        try:
            assert subsetted_font["maxp"].numGlyphs == original_font["maxp"].numGlyphs
            assert [
                subsetted_font["hmtx"].metrics[name]
                for name in subsetted_font.getGlyphOrder()
            ] == [
                original_font["hmtx"].metrics[name]
                for name in original_font.getGlyphOrder()
            ]
        finally:
            original_font.close()
            subsetted_font.close()

    def test_subset_empty_usage(self):
        """Subsetting with no usage still produces valid font (.notdef)."""
        font_data = _load_liberation_sans()

        result = _subset_font_data(font_data, set(), is_cid=False)

        assert result is not None
        # Should still be smaller (only .notdef retained)
        assert len(result) < len(font_data)

    def test_subset_preserves_gids(self):
        """retain_gids=True means glyph order is preserved."""
        from fontTools.ttLib import TTFont

        font_data = _load_liberation_sans()
        original_font = TTFont(BytesIO(font_data))
        original_font.close()

        used_codes = {65, 66}  # A, B
        result = _subset_font_data(font_data, used_codes, is_cid=False)

        subsetted_font = TTFont(BytesIO(result))
        subsetted_order = subsetted_font.getGlyphOrder()
        subsetted_font.close()

        # With retain_gids=True, the subsetted font should have at least
        # as many glyph slots as the highest retained GID
        assert len(subsetted_order) > 1  # More than just .notdef

    def test_zapfdingbats_difference_retains_authoritative_glyph(self):
        """Zapf /a20 retains the Adobe heavy-check-mark glyph, not raw code 52."""
        from fontTools.ttLib import TTFont

        result = _subset_font_data(
            _load_noto_sans_symbols2(),
            {52},
            is_cid=False,
            code_to_glyphname={52: "a20"},
        )

        assert result is not None
        tt_font = TTFont(BytesIO(result))
        try:
            cmap = tt_font.getBestCmap()
            assert cmap is not None
            glyph_name = cmap[0x2714]
            advance = tt_font["hmtx"].metrics[glyph_name][0]
            assert round(advance * 1000 / tt_font["head"].unitsPerEm) == 930
        finally:
            tt_font.close()


class TestFontSubsetter:
    """Tests for FontSubsetter."""

    def test_form_inherited_font_keeps_glyphs_with_empty_local_resources(self):
        from fontTools.ttLib import TTFont

        pdf = new_pdf()
        font = _make_embedded_truetype_font(pdf, "ReviewFont", _load_liberation_sans())
        form = pdf.make_stream(b"BT 72 600 Td (BBBB) Tj ET")
        form.Subtype = Name.Form
        form.BBox = Array([0, 0, 612, 792])
        form.Resources = Dictionary()
        page = pdf.add_blank_page()
        page.Resources = Dictionary(
            Font=Dictionary(F1=font),
            XObject=Dictionary(Fm=form),
        )
        page.Contents = pdf.make_stream(b"BT /F1 24 Tf 72 700 Td (AAAA) Tj ET /Fm Do")
        result = FontSubsetter(pdf).subset_all_fonts()
        assert result.fonts_subsetted
        with TTFont(BytesIO(font.FontDescriptor.FontFile2.read_bytes())) as subset:
            for code in (65, 66):
                glyph = subset.getBestCmap()[code]
                assert subset["glyf"][glyph].numberOfContours > 0

    def test_subset_simple_font(self):
        """Subsets a simple TrueType font and adds prefix."""
        pdf = new_pdf()
        font_data = _load_liberation_sans()

        font_obj = _make_embedded_truetype_font(pdf, "LiberationSans", font_data)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf (AB) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 1
        assert "LiberationSans" in result.fonts_subsetted[0]
        assert result.bytes_saved > 0

        # Check BaseFont has subset prefix
        new_name = str(font_obj.get("/BaseFont"))[1:]  # Remove "/"
        assert "+" in new_name
        prefix = new_name.split("+")[0]
        assert len(prefix) == 6
        assert prefix.isupper()

    def test_subset_cidfont(self):
        """Subsets a CIDFont (Type0) and adds prefix."""
        pdf = new_pdf()
        font_data = _load_liberation_sans()

        font_obj = _make_embedded_cidfont(pdf, "TestCID", font_data)
        font_dict = Dictionary(F1=font_obj)

        # CID content with 2-byte codes
        content = b"BT /F1 12 Tf <00410042> Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 1
        assert result.bytes_saved > 0

    def test_cid_zero_keeps_semantic_tounicode_glyph_for_ocr_remap(self):
        """A CID0 OCR mapping retains the real glyph needed for safe repair."""
        from fontTools.ttLib import TTFont
        from fontTools.ttLib.tables._c_m_a_p import (
            cmap_format_4,
            table__c_m_a_p,
        )

        source_font = TTFont(BytesIO(_load_liberation_sans()))
        glyph_name = source_font.getBestCmap()[0x41]
        cmap_table = table__c_m_a_p()
        cmap_table.tableVersion = 0
        cmap_table.tables = []
        for platform_id, encoding_id, mapping in (
            (3, 10, {0x42: glyph_name}),
            (3, 1, {0x41: glyph_name}),
        ):
            subtable = cmap_format_4(4)
            subtable.platformID = platform_id
            subtable.platEncID = encoding_id
            subtable.language = 0
            subtable.cmap = mapping
            cmap_table.tables.append(subtable)
        source_font["cmap"] = cmap_table
        buffer = BytesIO()
        source_font.save(buffer)
        source_font.close()

        pdf = new_pdf()
        font_obj = _make_embedded_cidfont(
            pdf,
            "TestCID",
            buffer.getvalue(),
        )
        font_obj[Name.ToUnicode] = pdf.make_indirect(
            Stream(pdf, generate_cidfont_tounicode_cmap({0: 0x41}))
        )
        page = pikepdf.Page(
            Dictionary(
                Type=Name.Page,
                MediaBox=Array([0, 0, 612, 792]),
                Resources=Dictionary(Font=Dictionary(F1=font_obj)),
                Contents=pdf.make_stream(b"BT /F1 12 Tf 3 Tr <0000> Tj ET"),
            )
        )
        pdf.pages.append(page)

        result = FontSubsetter(pdf).subset_all_fonts()

        font_stream = font_obj.DescendantFonts[0].FontDescriptor.FontFile2
        subsetted = TTFont(BytesIO(font_stream.read_bytes()))
        try:
            from pdftopdfa.fonts.subsetter import _get_unicode_cmap

            retained_glyph = _get_unicode_cmap(subsetted).get(0x41)
            assert retained_glyph == glyph_name
            assert subsetted.getGlyphID(retained_glyph) > 0
        finally:
            subsetted.close()
        assert len(result.fonts_subsetted) == 1

    def test_subset_cidfont_with_explicit_cidtogidmap(self):
        """CIDFont subsetting follows explicit CIDToGIDMap streams."""
        from fontTools.ttLib import TTFont

        pdf = new_pdf()
        font_data = _load_liberation_sans()

        font_obj = _make_embedded_cidfont_with_map(
            pdf,
            "MappedCID",
            font_data,
            {1: 36, 2: 37},
        )
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf <00010002> Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 1
        assert result.bytes_saved > 0

        desc_font = font_obj["/DescendantFonts"][0]
        font_descriptor = desc_font["/FontDescriptor"]
        font_stream = font_descriptor["/FontFile2"]
        subsetted_font = TTFont(BytesIO(bytes(font_stream.read_bytes())))
        glyph_order = subsetted_font.getGlyphOrder()
        subsetted_font.close()

        assert len(glyph_order) > 37
        assert glyph_order[36] == "A"
        assert glyph_order[37] == "B"

    def test_resolve_cidfont_used_gids_from_stream_map(self):
        """Explicit CIDToGIDMap streams are translated to the mapped GIDs."""
        pdf = new_pdf()
        font_data = _load_liberation_sans()
        font_obj = _make_embedded_cidfont_with_map(
            pdf,
            "MappedCID",
            font_data,
            {1: 36, 2: 37, 3: 190},
        )

        desc_font = font_obj["/DescendantFonts"][0]

        assert _resolve_cidfont_used_gids(desc_font, {1, 3}) == {36, 190}

    def test_skip_type3_font(self):
        """Type3 fonts are skipped."""
        pdf = new_pdf()

        font = Dictionary(
            Type=Name.Font,
            Subtype=Name.Type3,
            FontBBox=Array([0, 0, 1000, 1000]),
            FontMatrix=Array([0.001, 0, 0, 0.001, 0, 0]),
        )
        char_procs = Dictionary()
        font[Name("/CharProcs")] = char_procs
        font_obj = pdf.make_indirect(font)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf (A) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 0
        assert any("Type3" in s for s in result.fonts_skipped)

    def test_skip_already_subsetted_font(self):
        """Fonts with ABCDEF+ prefix are skipped."""
        pdf = new_pdf()
        font_data = _load_liberation_sans()

        font_obj = _make_embedded_truetype_font(pdf, "ABCDEF+LiberationSans", font_data)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf (A) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 0
        assert any("already subsetted" in s for s in result.fonts_skipped)

    def test_skip_font_without_fontfile2(self):
        """Fonts without FontFile2 are skipped."""
        pdf = new_pdf()

        font_descriptor = pdf.make_indirect(
            Dictionary(
                Type=Name.FontDescriptor,
                FontName=Name("/TestFont"),
                Flags=32,
            )
        )

        font = Dictionary(
            Type=Name.Font,
            Subtype=Name.TrueType,
            BaseFont=Name("/TestFont"),
            FontDescriptor=font_descriptor,
        )
        font_obj = pdf.make_indirect(font)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf (A) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 0
        assert any("no FontFile2 or FontFile3" in s for s in result.fonts_skipped)

    def test_skip_non_embedded_font(self):
        """Non-embedded fonts (no FontDescriptor) are skipped."""
        pdf = new_pdf()

        font = Dictionary(
            Type=Name.Font,
            Subtype=Name.TrueType,
            BaseFont=Name("/Helvetica"),
        )
        font_obj = pdf.make_indirect(font)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf (A) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 0

    def test_shared_font_across_pages(self):
        """Font shared across pages is only subsetted once."""
        pdf = new_pdf()
        font_data = _load_liberation_sans()

        font_obj = _make_embedded_truetype_font(pdf, "SharedFont", font_data)

        for text in [b"(AB)", b"(CD)"]:
            font_dict = Dictionary(F1=font_obj)
            content = b"BT /F1 12 Tf " + text + b" Tj ET"
            page_dict = Dictionary(
                Type=Name.Page,
                MediaBox=Array([0, 0, 612, 792]),
                Resources=Dictionary(Font=font_dict),
                Contents=pdf.make_stream(content),
            )
            pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 1
        assert result.bytes_saved > 0

    def test_subsetting_result_dataclass(self):
        """SubsettingResult initializes with empty defaults."""
        result = SubsettingResult()
        assert result.fonts_subsetted == []
        assert result.fonts_skipped == []
        assert result.warnings == []
        assert result.bytes_saved == 0

    def test_fonttools_error_handled(self):
        """fontTools errors are caught and reported as warnings."""
        pdf = new_pdf()

        # Create a font with invalid font data
        invalid_data = b"not a real font"
        font_stream = Stream(pdf, invalid_data)
        font_stream[Name.Length1] = len(invalid_data)

        font_descriptor = pdf.make_indirect(
            Dictionary(
                Type=Name.FontDescriptor,
                FontName=Name("/BadFont"),
                Flags=32,
                FontFile2=pdf.make_indirect(font_stream),
            )
        )

        font = Dictionary(
            Type=Name.Font,
            Subtype=Name.TrueType,
            BaseFont=Name("/BadFont"),
            FontDescriptor=font_descriptor,
        )
        font_obj = pdf.make_indirect(font)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf (A) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        # Should not crash, font should be skipped or warned
        assert len(result.fonts_subsetted) == 0


class TestNoUsageFontsNotSubsetted:
    """Fonts without any collected glyph usage must not be subsetted."""

    def test_unresolved_text_does_not_enable_subsetting_unrelated_font(
        self, monkeypatch
    ):
        pdf = new_pdf()
        font_data = _load_liberation_sans()
        caller = _make_embedded_truetype_font(pdf, "Caller", font_data)
        unrelated = _make_embedded_truetype_font(pdf, "Unrelated", font_data)
        inherited = pdf.make_stream(b"BT (B) Tj ET")
        inherited.Subtype = Name.Form
        inherited.BBox = Array([0, 0, 100, 100])
        inherited.Resources = Dictionary()
        unreadable = pdf.make_stream(b"BT /F2 12 Tf (Z) Tj ET")
        unreadable.Subtype = Name.Form
        unreadable.BBox = Array([0, 0, 100, 100])
        unreadable.Resources = Dictionary(Font=Dictionary(F2=unrelated))
        page = pdf.add_blank_page()
        page.Resources = Dictionary(
            Font=Dictionary(F1=caller),
            XObject=Dictionary(Inherited=inherited, Unreadable=unreadable),
        )
        page.Contents = pdf.make_stream(
            b"BT /F1 12 Tf (A) Tj ET /Inherited Do /Unreadable Do"
        )
        parse = pikepdf.parse_content_stream

        def parse_with_unreadable_stream(owner, *args, **kwargs):
            if isinstance(owner, Stream) and owner.objgen == unreadable.objgen:
                raise pikepdf.PdfError("Unparsable content stream")
            return parse(owner, *args, **kwargs)

        monkeypatch.setattr(
            pikepdf, "parse_content_stream", parse_with_unreadable_stream
        )
        result = FontSubsetter(pdf).subset_all_fonts()

        assert any("Caller" in name for name in result.fonts_subsetted)
        assert "Unrelated (no glyph usage found)" in result.fonts_skipped
        assert unrelated.FontDescriptor.FontFile2.read_bytes() == font_data
        assert unrelated.BaseFont == Name.Unrelated

    def test_simple_font_without_usage_is_skipped(self):
        """A font never seen in a text operator is skipped, not emptied."""
        pdf = new_pdf()
        font_data = _load_liberation_sans()

        font_obj = _make_embedded_truetype_font(pdf, "LiberationSans", font_data)
        font_dict = Dictionary(F1=font_obj)

        # Content selects the font but never shows any text with it
        content = b"BT /F1 12 Tf ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 0
        assert any("no glyph usage" in s for s in result.fonts_skipped)

        # Font program and name are untouched
        assert "+" not in str(font_obj.get("/BaseFont"))
        fd = font_obj.get("/FontDescriptor")
        assert len(bytes(fd["/FontFile2"].read_bytes())) == len(font_data)

    def test_cidfont_without_usage_is_skipped(self):
        """A CIDFont without collected usage is skipped, not emptied."""
        pdf = new_pdf()
        font_data = _load_liberation_sans()

        font_obj = _make_embedded_cidfont(pdf, "TestCID", font_data)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 0
        assert any("no glyph usage" in s for s in result.fonts_skipped)

        desc_font = font_obj["/DescendantFonts"][0]
        fd = desc_font["/FontDescriptor"]
        assert len(bytes(fd["/FontFile2"].read_bytes())) == len(font_data)


class TestType3CharProcUsage:
    """Fonts used only inside Type3 CharProcs keep their glyphs."""

    def test_font_used_only_in_type3_charproc_keeps_glyphs(self):
        """Glyphs drawn only via a Type3 CharProc survive subsetting."""
        from fontTools.ttLib import TTFont

        pdf = new_pdf()
        font_data = _load_liberation_sans()

        inner_font_obj = _make_embedded_truetype_font(pdf, "LiberationSans", font_data)

        charproc = pdf.make_stream(b"BT /F2 10 Tf (AB) Tj ET")
        type3 = Dictionary(
            Type=Name.Font,
            Subtype=Name.Type3,
            FontBBox=Array([0, 0, 1000, 1000]),
            FontMatrix=Array([0.001, 0, 0, 0.001, 0, 0]),
            CharProcs=Dictionary(a=pdf.make_indirect(charproc)),
            Resources=Dictionary(Font=Dictionary(F2=inner_font_obj)),
        )
        type3_obj = pdf.make_indirect(type3)

        font_dict = Dictionary(F1=type3_obj)
        content = b"BT /F1 12 Tf (a) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        # The embedded font is subsetted using the CharProc usage
        assert any("LiberationSans" in s for s in result.fonts_subsetted)

        # The glyphs used inside the CharProc are still present
        fd = inner_font_obj["/FontDescriptor"]
        subsetted = TTFont(BytesIO(bytes(fd["/FontFile2"].read_bytes())))
        glyf = subsetted["glyf"]
        assert glyf["A"].numberOfContours > 0
        assert glyf["B"].numberOfContours > 0
        subsetted.close()


def _make_cff_otf_font_data() -> bytes:
    """Creates a minimal CFF-based OpenType font programmatically."""
    from fontTools.fontBuilder import FontBuilder
    from fontTools.misc.psCharStrings import T2CharString

    fb = FontBuilder(1000, isTTF=False)
    fb.setupGlyphOrder([".notdef", "A", "B", "C", "space"])
    fb.setupCharacterMap({65: "A", 66: "B", 67: "C", 32: "space"})
    fb.setupHorizontalMetrics(
        {
            ".notdef": (500, 0),
            "A": (600, 0),
            "B": (600, 0),
            "C": (600, 0),
            "space": (250, 0),
        }
    )
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupNameTable({"familyName": "TestCFF", "styleName": "Regular"})
    fb.setupOS2()
    fb.setupPost()

    # Build T2CharString objects with minimal programs
    charstrings = {}
    for gn in [".notdef", "A", "B", "C", "space"]:
        cs = T2CharString()
        cs.program = ["endchar"]
        charstrings[gn] = cs

    fb.setupCFF("TestCFF", {}, charstrings, {})

    buf = BytesIO()
    fb.font.save(buf)
    return buf.getvalue()


def _make_embedded_cff_otf_font(pdf, font_name, font_data):
    """Helper: creates a simple font with FontFile3 /OpenType.

    Returns the indirect font object.
    """
    font_stream = Stream(pdf, font_data)
    font_stream[Name.Subtype] = Name.OpenType

    font_descriptor = pdf.make_indirect(
        Dictionary(
            Type=Name.FontDescriptor,
            FontName=Name(f"/{font_name}"),
            Flags=32,
            FontBBox=Array([-500, -300, 1300, 1000]),
            ItalicAngle=0,
            Ascent=900,
            Descent=-200,
            CapHeight=700,
            StemV=80,
            FontFile3=pdf.make_indirect(font_stream),
        )
    )

    font = Dictionary(
        Type=Name.Font,
        Subtype=Name.TrueType,
        BaseFont=Name(f"/{font_name}"),
        FirstChar=0,
        LastChar=255,
        Widths=Array([600] * 256),
        Encoding=Name.WinAnsiEncoding,
        FontDescriptor=font_descriptor,
    )

    return pdf.make_indirect(font)


def _make_embedded_cff_otf_cidfont(pdf, font_name, font_data):
    """Helper: creates a CIDFont (Type0) with FontFile3 /OpenType.

    Returns the indirect font object.
    """
    font_stream = Stream(pdf, font_data)
    font_stream[Name.Subtype] = Name.OpenType

    font_descriptor = pdf.make_indirect(
        Dictionary(
            Type=Name.FontDescriptor,
            FontName=Name(f"/{font_name}"),
            Flags=4,
            FontBBox=Array([-500, -300, 1300, 1000]),
            ItalicAngle=0,
            Ascent=900,
            Descent=-200,
            CapHeight=700,
            StemV=80,
            FontFile3=pdf.make_indirect(font_stream),
        )
    )

    desc_font = pdf.make_indirect(
        Dictionary(
            Type=Name.Font,
            Subtype=Name("/CIDFontType0"),
            BaseFont=Name(f"/{font_name}"),
            CIDToGIDMap=Name.Identity,
            FontDescriptor=font_descriptor,
            CIDSystemInfo=Dictionary(
                Registry=pikepdf.String("Adobe"),
                Ordering=pikepdf.String("Identity"),
                Supplement=0,
            ),
        )
    )

    font = Dictionary(
        Type=Name.Font,
        Subtype=Name.Type0,
        BaseFont=Name(f"/{font_name}"),
        Encoding=Name("/Identity-H"),
        DescendantFonts=Array([desc_font]),
    )

    return pdf.make_indirect(font)


class TestSubsetFontDataCFF:
    """Tests for _subset_font_data with CFF/OpenType fonts."""

    def test_cff_otf_reduces_size(self):
        """Subsetting a CFF OTF with few glyphs produces smaller data."""
        font_data = _make_cff_otf_font_data()
        used_codes = {65}  # A

        result = _subset_font_data(font_data, used_codes, is_cid=False)

        assert result is not None
        assert len(result) < len(font_data)

    def test_cff_otf_preserves_otto_signature(self):
        """Subsetted CFF OTF still has OTTO signature."""
        font_data = _make_cff_otf_font_data()
        assert font_data[:4] == b"OTTO"

        result = _subset_font_data(font_data, {65}, is_cid=False)

        assert result is not None
        assert result[:4] == b"OTTO"

    def test_cff_otf_cid_mode(self):
        """CID mode subsetting works with CFF OTF."""
        font_data = _make_cff_otf_font_data()
        used_codes = {1, 2}  # GIDs

        result = _subset_font_data(font_data, used_codes, is_cid=True)

        assert result is not None
        assert len(result) < len(font_data)


class TestFontSubsetterFontFile3:
    """Tests for FontSubsetter with FontFile3 (CFF/OpenType) fonts."""

    def test_subset_simple_font_fontfile3(self):
        """Subsets a simple font with FontFile3 /OpenType."""
        pdf = new_pdf()
        font_data = _make_cff_otf_font_data()

        font_obj = _make_embedded_cff_otf_font(pdf, "TestCFF", font_data)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf (AB) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 1
        assert "TestCFF" in result.fonts_subsetted[0]
        assert result.bytes_saved > 0

        # Check BaseFont has subset prefix
        new_name = str(font_obj.get("/BaseFont"))[1:]
        assert "+" in new_name

        # FontFile3 key should be preserved (not FontFile2)
        fd = font_obj.get("/FontDescriptor")
        assert fd.get("/FontFile3") is not None
        assert fd.get("/FontFile2") is None

        # /Subtype /OpenType should be preserved on the stream
        ff3_stream = fd.get("/FontFile3")
        assert str(ff3_stream.get("/Subtype")) == "/OpenType"

        # No Length1 on FontFile3
        assert ff3_stream.get("/Length1") is None

    def test_subset_cidfont_fontfile3(self):
        """Subsets a CIDFont (Type0) with FontFile3 /OpenType."""
        pdf = new_pdf()
        font_data = _make_cff_otf_font_data()

        font_obj = _make_embedded_cff_otf_cidfont(pdf, "TestCIDCFF", font_data)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf <00410042> Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 1
        assert result.bytes_saved > 0

        # FontFile3 key should be preserved
        descendants = font_obj.get("/DescendantFonts")
        desc_font = descendants[0]
        fd = desc_font.get("/FontDescriptor")
        assert fd.get("/FontFile3") is not None
        assert fd.get("/FontFile2") is None


def _make_standard_encoded_cff_otf_data(encoding: list[str] | None = None) -> bytes:
    """Creates a CFF OpenType font whose built-in encoding is StandardEncoding.

    Code 0xFB selects germandbls there, while U+00FB is ucircumflex. A given
    ``encoding`` replaces StandardEncoding as the built-in encoding.
    """
    from fontTools.fontBuilder import FontBuilder
    from fontTools.misc.psCharStrings import T2CharString

    glyph_order = [".notdef", "space", "germandbls", "ucircumflex"]
    fb = FontBuilder(1000, isTTF=False)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap({0x20: "space", 0xDF: "germandbls", 0xFB: "ucircumflex"})
    fb.setupHorizontalMetrics({name: (500, 0) for name in glyph_order})
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupNameTable({"familyName": "StandardCFF", "styleName": "Regular"})
    fb.setupOS2()
    fb.setupPost()
    charstrings = {}
    for name in glyph_order:
        charstring = T2CharString()
        charstring.program = [100, 0, "rmoveto", 300, 0, 0, 500, -300, 0, "rlineto"]
        charstring.program.append("endchar")
        charstrings[name] = charstring
    fb.setupCFF("StandardCFF", {}, charstrings, {})
    if encoding is not None:
        fb.font["CFF "].cff.topDictIndex[0].Encoding = encoding
    buffer = BytesIO()
    fb.font.save(buffer)
    return buffer.getvalue()


def _subset_encoding_less_type1(font_data: bytes, content: bytes):
    """Subsets an embedded OpenType Type1 font that has no /Encoding."""
    pdf = new_pdf()
    font_stream = Stream(pdf, font_data)
    font_stream[Name.Subtype] = Name.OpenType
    font_obj = pdf.make_indirect(
        Dictionary(
            Type=Name.Font,
            Subtype=Name.Type1,
            BaseFont=Name("/StandardCFF"),
            FirstChar=32,
            LastChar=251,
            Widths=Array([500] * 220),
            FontDescriptor=pdf.make_indirect(
                Dictionary(
                    Type=Name.FontDescriptor,
                    FontName=Name("/StandardCFF"),
                    Flags=32,
                    FontBBox=Array([0, 0, 500, 700]),
                    ItalicAngle=0,
                    Ascent=800,
                    Descent=-200,
                    CapHeight=700,
                    StemV=80,
                    FontFile3=pdf.make_indirect(font_stream),
                )
            ),
        )
    )
    pdf.pages.append(
        pikepdf.Page(
            Dictionary(
                Type=Name.Page,
                MediaBox=Array([0, 0, 612, 792]),
                Resources=Dictionary(Font=Dictionary(F1=font_obj)),
                Contents=pdf.make_stream(content),
            )
        )
    )
    result = FontSubsetter(pdf).subset_all_fonts()
    return result, font_obj


class TestEncodingLessType1Subsetting:
    """Type1 fonts without /Encoding select glyphs by built-in encoding."""

    def test_keeps_glyph_of_builtin_encoding(self):
        from fontTools.pens.boundsPen import BoundsPen
        from fontTools.ttLib import TTFont

        result, font_obj = _subset_encoding_less_type1(
            _make_standard_encoded_cff_otf_data(),
            b"BT /F1 12 Tf <FB> Tj ET",
        )

        assert len(result.fonts_subsetted) == 1
        font_file = font_obj.FontDescriptor.FontFile3
        with TTFont(BytesIO(font_file.read_bytes())) as subset:
            glyph_set = subset.getGlyphSet()

            def bounds(name):
                pen = BoundsPen(glyph_set)
                glyph_set[name].draw(pen)
                return pen.bounds

            drawn = {name for name in subset.getGlyphOrder() if bounds(name)}

        assert "germandbls" in drawn
        assert "ucircumflex" not in drawn

    def test_skips_program_without_builtin_cff_encoding(self):
        result, font_obj = _subset_encoding_less_type1(
            _load_liberation_sans(),
            b"BT /F1 12 Tf (A) Tj ET",
        )

        assert result.fonts_subsetted == []
        assert any(
            "built-in encoding not subsettable" in skipped
            for skipped in result.fonts_skipped
        )
        assert "+" not in str(font_obj.BaseFont)

    def test_skips_program_with_custom_builtin_encoding(self):
        """fontTools would reset the custom Encoding to StandardEncoding."""
        encoding = [".notdef"] * 256
        encoding[0x41] = "germandbls"
        font_data = _make_standard_encoded_cff_otf_data(encoding)

        result, font_obj = _subset_encoding_less_type1(
            font_data,
            b"BT /F1 12 Tf <41> Tj ET",
        )

        assert result.fonts_subsetted == []
        assert any(
            "built-in encoding not subsettable" in skipped
            for skipped in result.fonts_skipped
        )
        assert font_obj.FontDescriptor.FontFile3.read_bytes() == font_data


class TestFindFontFile:
    """Tests for _find_font_file helper."""

    def test_finds_fontfile2(self):
        """Returns FontFile2 info when present."""
        pdf = new_pdf()
        font_stream = Stream(pdf, b"fake ttf data")
        font_stream[Name.Length1] = 13

        fd = Dictionary(
            Type=Name.FontDescriptor,
            FontFile2=pdf.make_indirect(font_stream),
        )
        fd = pdf.make_indirect(fd)

        info = _find_font_file(fd)
        assert info is not None
        assert info.descriptor_key == Name.FontFile2
        assert info.is_fontfile3 is False

    def test_finds_fontfile3_opentype(self):
        """Returns FontFile3 info when /Subtype /OpenType."""
        pdf = new_pdf()
        font_stream = Stream(pdf, b"fake otf data")
        font_stream[Name.Subtype] = Name.OpenType

        fd = Dictionary(
            Type=Name.FontDescriptor,
            FontFile3=pdf.make_indirect(font_stream),
        )
        fd = pdf.make_indirect(fd)

        info = _find_font_file(fd)
        assert info is not None
        assert info.descriptor_key == Name.FontFile3
        assert info.is_fontfile3 is True

    def test_prefers_fontfile2_over_fontfile3(self):
        """FontFile2 is preferred when both are present."""
        pdf = new_pdf()
        ff2_stream = Stream(pdf, b"ttf data")
        ff2_stream[Name.Length1] = 8

        ff3_stream = Stream(pdf, b"otf data")
        ff3_stream[Name.Subtype] = Name.OpenType

        fd = Dictionary(
            Type=Name.FontDescriptor,
            FontFile2=pdf.make_indirect(ff2_stream),
            FontFile3=pdf.make_indirect(ff3_stream),
        )
        fd = pdf.make_indirect(fd)

        info = _find_font_file(fd)
        assert info is not None
        assert info.descriptor_key == Name.FontFile2
        assert info.is_fontfile3 is False

    def test_returns_none_no_font_file(self):
        """Returns None when no font file is present."""
        pdf = new_pdf()

        fd = Dictionary(Type=Name.FontDescriptor)
        fd = pdf.make_indirect(fd)

        info = _find_font_file(fd)
        assert info is None

    def test_skips_fontfile3_non_opentype(self):
        """Returns None for FontFile3 with non-OpenType subtype."""
        pdf = new_pdf()
        font_stream = Stream(pdf, b"bare cff data")
        font_stream[Name.Subtype] = Name("/CIDFontType0C")

        fd = Dictionary(
            Type=Name.FontDescriptor,
            FontFile3=pdf.make_indirect(font_stream),
        )
        fd = pdf.make_indirect(fd)

        info = _find_font_file(fd)
        assert info is None


class TestFontFile3BareCFF:
    """Tests that bare CFF programs (not full OTF) skip gracefully."""

    def test_bare_cidfonttype0c_skipped(self):
        """FontFile3 with /CIDFontType0C is skipped (not crashed)."""
        pdf = new_pdf()

        bare_cff_data = b"\x01\x00\x04\x01" + b"\x00" * 100
        font_stream = Stream(pdf, bare_cff_data)
        font_stream[Name.Subtype] = Name("/CIDFontType0C")

        font_descriptor = pdf.make_indirect(
            Dictionary(
                Type=Name.FontDescriptor,
                FontName=Name("/BareCFF"),
                Flags=4,
                FontFile3=pdf.make_indirect(font_stream),
            )
        )

        desc_font = pdf.make_indirect(
            Dictionary(
                Type=Name.Font,
                Subtype=Name("/CIDFontType0"),
                BaseFont=Name("/BareCFF"),
                FontDescriptor=font_descriptor,
                CIDSystemInfo=Dictionary(
                    Registry=pikepdf.String("Adobe"),
                    Ordering=pikepdf.String("Identity"),
                    Supplement=0,
                ),
            )
        )

        font = Dictionary(
            Type=Name.Font,
            Subtype=Name.Type0,
            BaseFont=Name("/BareCFF"),
            Encoding=Name("/Identity-H"),
            DescendantFonts=Array([desc_font]),
        )
        font_obj = pdf.make_indirect(font)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf <0041> Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        # Should be skipped, not crashed
        assert len(result.fonts_subsetted) == 0
        assert any("no FontFile2 or FontFile3" in s for s in result.fonts_skipped)

    def test_bare_type1c_skipped(self):
        """FontFile3 with /Type1C is skipped (not crashed)."""
        pdf = new_pdf()

        bare_cff_data = b"\x01\x00\x04\x01" + b"\x00" * 100
        font_stream = Stream(pdf, bare_cff_data)
        font_stream[Name.Subtype] = Name("/Type1C")

        font_descriptor = pdf.make_indirect(
            Dictionary(
                Type=Name.FontDescriptor,
                FontName=Name("/BareType1C"),
                Flags=32,
                FontFile3=pdf.make_indirect(font_stream),
            )
        )

        font = Dictionary(
            Type=Name.Font,
            Subtype=Name.Type1,
            BaseFont=Name("/BareType1C"),
            FontDescriptor=font_descriptor,
        )
        font_obj = pdf.make_indirect(font)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf (A) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        # Should be skipped, not crashed
        assert len(result.fonts_subsetted) == 0
        assert any("no FontFile2 or FontFile3" in s for s in result.fonts_skipped)


def _make_cff_otf_no_cmap_data() -> bytes:
    """Creates a CFF-based OpenType font WITHOUT a cmap table.

    This simulates a bare CFF wrapped in an OpenType container where
    the cmap table is absent — a rare edge case that cannot be subset
    via unicode-based population.
    """
    from fontTools.fontBuilder import FontBuilder
    from fontTools.misc.psCharStrings import T2CharString

    fb = FontBuilder(1000, isTTF=False)
    fb.setupGlyphOrder([".notdef", "A", "B", "C", "space"])
    fb.setupCharacterMap({65: "A", 66: "B", 67: "C", 32: "space"})
    fb.setupHorizontalMetrics(
        {
            ".notdef": (500, 0),
            "A": (600, 0),
            "B": (600, 0),
            "C": (600, 0),
            "space": (250, 0),
        }
    )
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupNameTable({"familyName": "TestNoCmap", "styleName": "Regular"})
    fb.setupOS2()
    fb.setupPost()

    charstrings = {}
    for gn in [".notdef", "A", "B", "C", "space"]:
        cs = T2CharString()
        cs.program = ["endchar"]
        charstrings[gn] = cs
    fb.setupCFF("TestNoCmap", {}, charstrings, {})

    # Remove the cmap table
    del fb.font["cmap"]

    buf = BytesIO()
    fb.font.save(buf)
    return buf.getvalue()


class TestCFFNoCmapSubsetting:
    """CFF-in-OpenType fonts without cmap are skipped gracefully."""

    def test_simple_font_cff_no_cmap_skipped(self):
        """Simple font with CFF OTF (no cmap, no encoding) is skipped."""
        pdf = new_pdf()
        font_data = _make_cff_otf_no_cmap_data()

        # Embed as simple font with FontFile3 /OpenType, no Encoding
        font_stream = Stream(pdf, font_data)
        font_stream[Name.Subtype] = Name.OpenType

        font_descriptor = pdf.make_indirect(
            Dictionary(
                Type=Name.FontDescriptor,
                FontName=Name("/NoCmapCFF"),
                Flags=32,
                FontBBox=Array([-500, -300, 1300, 1000]),
                ItalicAngle=0,
                Ascent=900,
                Descent=-200,
                CapHeight=700,
                StemV=80,
                FontFile3=pdf.make_indirect(font_stream),
            )
        )

        font = Dictionary(
            Type=Name.Font,
            Subtype=Name.TrueType,
            BaseFont=Name("/NoCmapCFF"),
            FirstChar=0,
            LastChar=255,
            Widths=Array([600] * 256),
            FontDescriptor=font_descriptor,
            # No Encoding
        )
        font_obj = pdf.make_indirect(font)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf (AB) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        # Should be skipped (subsetting failed), not crash
        assert len(result.fonts_subsetted) == 0
        assert any("subsetting failed" in s for s in result.fonts_skipped)

        # Font name should NOT have a subset prefix
        base_font = str(font_obj.get("/BaseFont"))
        assert "+" not in base_font

    def test_cff_no_cmap_with_encoding_also_skipped(self):
        """CFF OTF without cmap is skipped even with encoding.

        fontTools requires a cmap table internally for subsetting,
        so fonts without one cannot be subset regardless of PDF encoding.
        """
        pdf = new_pdf()
        font_data = _make_cff_otf_no_cmap_data()

        font_stream = Stream(pdf, font_data)
        font_stream[Name.Subtype] = Name.OpenType

        font_descriptor = pdf.make_indirect(
            Dictionary(
                Type=Name.FontDescriptor,
                FontName=Name("/NoCmapWithEnc"),
                Flags=32,
                FontBBox=Array([-500, -300, 1300, 1000]),
                ItalicAngle=0,
                Ascent=900,
                Descent=-200,
                CapHeight=700,
                StemV=80,
                FontFile3=pdf.make_indirect(font_stream),
            )
        )

        font = Dictionary(
            Type=Name.Font,
            Subtype=Name.TrueType,
            BaseFont=Name("/NoCmapWithEnc"),
            FirstChar=0,
            LastChar=255,
            Widths=Array([600] * 256),
            Encoding=Name.WinAnsiEncoding,
            FontDescriptor=font_descriptor,
        )
        font_obj = pdf.make_indirect(font)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf (AB) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 0
        assert any("subsetting failed" in s for s in result.fonts_skipped)

    def test_subset_font_data_no_cmap_returns_none(self):
        """_subset_font_data returns None for font without cmap."""
        font_data = _make_cff_otf_no_cmap_data()
        used_codes = {65, 66}

        result = _subset_font_data(font_data, used_codes, is_cid=False)

        assert result is None

    def test_subset_font_data_no_cmap_cid_returns_none(self):
        """_subset_font_data CID mode also returns None without cmap.

        fontTools requires cmap internally for all subsetting paths.
        """
        font_data = _make_cff_otf_no_cmap_data()
        used_codes = {1, 2}  # GIDs

        result = _subset_font_data(font_data, used_codes, is_cid=True)

        assert result is None


class TestFontEmbedderSubset:
    """Tests for FontEmbedder.subset_embedded_fonts integration."""

    def test_subset_via_embedder(self):
        """FontEmbedder.subset_embedded_fonts delegates to FontSubsetter."""
        from pdftopdfa.fonts.embedder import FontEmbedder

        pdf = new_pdf()
        font_data = _load_liberation_sans()

        font_obj = _make_embedded_truetype_font(pdf, "LiberationSans", font_data)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf (Test) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        with FontEmbedder(pdf) as embedder:
            result = embedder.subset_embedded_fonts()

        assert isinstance(result, SubsettingResult)
        assert len(result.fonts_subsetted) == 1
        assert result.bytes_saved > 0


class TestParseToUnicodeCmap:
    """Tests for parse_tounicode_cmap."""

    def test_parse_8bit_bfchar(self):
        """Parses 8-bit bfchar entries."""
        mapping = {65: 0x0041, 66: 0x0042, 67: 0x0043}
        cmap_data = generate_tounicode_cmap_data(mapping)

        result = parse_tounicode_cmap(cmap_data)

        assert result == mapping

    def test_parse_16bit_bfchar(self):
        """Parses 16-bit bfchar entries."""
        mapping = {0x0041: 0x0041, 0x0042: 0x0042}
        cmap_data = generate_cidfont_tounicode_cmap(mapping)

        result = parse_tounicode_cmap(cmap_data)

        assert result == mapping

    def test_parse_bfrange(self):
        """Parses bfrange entries."""
        cmap_data = (
            b"/CIDInit /ProcSet findresource begin\n"
            b"12 dict begin\n"
            b"begincmap\n"
            b"1 begincodespacerange\n"
            b"<00> <FF>\n"
            b"endcodespacerange\n"
            b"1 beginbfrange\n"
            b"<41> <43> <0041>\n"
            b"endbfrange\n"
            b"endcmap\n"
        )

        result = parse_tounicode_cmap(cmap_data)

        assert result == {0x41: 0x0041, 0x42: 0x0042, 0x43: 0x0043}

    def test_parse_empty_returns_empty(self):
        """Empty input returns empty dict."""
        assert parse_tounicode_cmap(b"") == {}

    def test_parse_malformed_returns_empty(self):
        """Malformed CMap without valid entries returns empty dict."""
        assert parse_tounicode_cmap(b"not a cmap at all") == {}

    def test_parse_surrogate_pair(self):
        """Parses surrogate pair for Unicode > U+FFFF."""
        # U+1F600 = D83D DE00 as surrogate pair
        mapping = {0x01: 0x1F600}
        cmap_data = generate_tounicode_cmap_data(mapping)

        result = parse_tounicode_cmap(cmap_data)

        assert result == {0x01: 0x1F600}

    def test_roundtrip_8bit(self):
        """Roundtrip: generate then parse 8-bit CMap preserves mapping."""
        original = {32: 0x0020, 65: 0x0041, 97: 0x0061, 255: 0x00FF}
        cmap_data = generate_tounicode_cmap_data(original)
        parsed = parse_tounicode_cmap(cmap_data)

        assert parsed == original

    def test_roundtrip_16bit(self):
        """Roundtrip: generate then parse 16-bit CMap preserves mapping."""
        original = {1: 0x0041, 2: 0x0042, 100: 0x4E2D}
        cmap_data = generate_cidfont_tounicode_cmap(original)
        parsed = parse_tounicode_cmap(cmap_data)

        assert parsed == original


class TestValidateToUnicodeCmap:
    """Tests for validate_tounicode_cmap."""

    def test_valid_8bit_cmap(self):
        """Valid 8-bit CMap passes validation."""
        mapping = {65: 0x0041, 66: 0x0042}
        data = generate_tounicode_cmap_data(mapping)
        # Should not raise
        validate_tounicode_cmap(data)

    def test_valid_16bit_cmap(self):
        """Valid 16-bit CMap passes validation."""
        mapping = {0x0041: 0x0041, 0x0042: 0x0042}
        data = generate_cidfont_tounicode_cmap(mapping)
        validate_tounicode_cmap(data)

    def test_valid_large_mapping(self):
        """CMap with >100 entries (multiple chunks) passes validation."""
        mapping = {i: 0x0020 + i for i in range(250)}
        data = generate_tounicode_cmap_data(mapping)
        validate_tounicode_cmap(data)

    def test_valid_surrogate_pair(self):
        """CMap with surrogate pair entries passes validation."""
        mapping = {1: 0x1F600}
        data = generate_tounicode_cmap_data(mapping)
        validate_tounicode_cmap(data)

    def test_missing_begincmap(self):
        """Rejects CMap missing begincmap."""
        import pytest

        data = (
            b"/CIDInit /ProcSet findresource begin\n"
            b"12 dict begin\n"
            b"/CIDSystemInfo <<\n"
            b"  /Registry (Adobe)\n"
            b"  /Ordering (UCS)\n"
            b"  /Supplement 0\n"
            b">> def\n"
            b"1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
            b"endcmap\n"
            b"CMapName currentdict /CMap defineresource pop\n"
            b"end\nend\n"
        )
        with pytest.raises(ValueError, match="begincmap"):
            validate_tounicode_cmap(data)

    def test_missing_endcmap(self):
        """Rejects CMap missing endcmap."""
        import pytest

        data = (
            b"/CIDInit /ProcSet findresource begin\n"
            b"12 dict begin\n"
            b"begincmap\n"
            b"/CIDSystemInfo <<\n"
            b"  /Registry (Adobe)\n"
            b"  /Ordering (UCS)\n"
            b"  /Supplement 0\n"
            b">> def\n"
            b"1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
            b"CMapName currentdict /CMap defineresource pop\n"
            b"end\nend\n"
        )
        with pytest.raises(ValueError, match="endcmap"):
            validate_tounicode_cmap(data)

    def test_missing_cidsysteminfo(self):
        """Rejects CMap missing /CIDSystemInfo."""
        import pytest

        data = (
            b"/CIDInit /ProcSet findresource begin\n"
            b"begincmap\n"
            b"1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
            b"endcmap\n"
            b"CMapName currentdict /CMap defineresource pop\n"
        )
        with pytest.raises(ValueError, match="CIDSystemInfo"):
            validate_tounicode_cmap(data)

    def test_wrong_bfchar_count(self):
        """Rejects bfchar block with wrong entry count."""
        import pytest

        data = (
            b"/CIDInit /ProcSet findresource begin\n"
            b"12 dict begin\n"
            b"begincmap\n"
            b"/CIDSystemInfo <<\n"
            b"  /Registry (Adobe)\n"
            b"  /Ordering (UCS)\n"
            b"  /Supplement 0\n"
            b">> def\n"
            b"/CMapName /Adobe-Identity-UCS def\n"
            b"/CMapType 2 def\n"
            b"1 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
            b"3 beginbfchar\n"
            b"<41> <0041>\n"
            b"<42> <0042>\n"
            b"endbfchar\n"
            b"endcmap\n"
            b"CMapName currentdict /CMap defineresource pop\n"
            b"end\nend\n"
        )
        with pytest.raises(ValueError, match="declares 3.*contains 2"):
            validate_tounicode_cmap(data)

    def test_non_ascii_rejected(self):
        """Rejects CMap with non-ASCII bytes."""
        import pytest

        data = b"\xff\xfe invalid"
        with pytest.raises(ValueError, match="non-ASCII"):
            validate_tounicode_cmap(data)

    def test_wrong_codespacerange_count(self):
        """Rejects codespacerange with wrong declared count."""
        import pytest

        data = (
            b"/CIDInit /ProcSet findresource begin\n"
            b"12 dict begin\n"
            b"begincmap\n"
            b"/CIDSystemInfo <<\n"
            b"  /Registry (Adobe)\n"
            b"  /Ordering (UCS)\n"
            b"  /Supplement 0\n"
            b">> def\n"
            b"/CMapName /Adobe-Identity-UCS def\n"
            b"/CMapType 2 def\n"
            b"2 begincodespacerange\n<00> <FF>\nendcodespacerange\n"
            b"endcmap\n"
            b"CMapName currentdict /CMap defineresource pop\n"
            b"end\nend\n"
        )
        with pytest.raises(ValueError, match="codespacerange declares 2"):
            validate_tounicode_cmap(data)


class TestToUnicodePreservation:
    """Tests that font subsetting never rewrites semantic Unicode mappings."""

    def test_simple_font_tounicode_preserved(self):
        """Simple-font mappings, sequences, and inheritance stay byte-exact."""
        pdf = new_pdf()
        font_data = _load_liberation_sans()

        font_obj = _make_embedded_truetype_font(pdf, "LiberationSans", font_data)

        # Add a ToUnicode with entries for A(65), B(66), C(67)
        mapping = {65: 0x0041, 66: 0x0042, 67: 0x0043}
        cmap_data = generate_tounicode_cmap_data(mapping).replace(
            b"<41> <0041>",
            b"<41> <00660069>",
        )
        original_stream = pdf.make_indirect(Stream(pdf, cmap_data))
        inherited_cmap = pdf.make_indirect(
            Stream(pdf, generate_tounicode_cmap_data({68: 0x0044}))
        )
        original_stream[Name("/UseCMap")] = inherited_cmap
        font_obj[Name.ToUnicode] = original_stream

        font_dict = Dictionary(F1=font_obj)
        # Content only uses A and B
        content = b"BT /F1 12 Tf (AB) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 1

        tounicode_stream = font_obj.get("/ToUnicode")
        assert tounicode_stream is not None
        assert tounicode_stream.objgen == original_stream.objgen
        assert tounicode_stream.get("/UseCMap").objgen == inherited_cmap.objgen
        preserved_data = bytes(tounicode_stream.read_bytes())
        assert preserved_data == cmap_data
        preserved = parse_tounicode_cmap_sequences(preserved_data)
        assert preserved[b"A"] == (0x66, 0x69)
        assert preserved[b"B"] == (0x42,)
        assert preserved[b"C"] == (0x43,)

    def test_cidfont_tounicode_preserved(self):
        """CIDFont ToUnicode remains byte-exact after font subsetting."""
        pdf = new_pdf()
        font_data = _load_liberation_sans()

        font_obj = _make_embedded_cidfont(pdf, "TestCID", font_data)

        # Add a ToUnicode with entries for GIDs 0x41, 0x42, 0x43
        mapping = {0x0041: 0x0041, 0x0042: 0x0042, 0x0043: 0x0043}
        cmap_data = generate_cidfont_tounicode_cmap(mapping)
        original_stream = pdf.make_indirect(Stream(pdf, cmap_data))
        font_obj[Name.ToUnicode] = original_stream

        font_dict = Dictionary(F1=font_obj)
        # Content uses codes 0x0041 and 0x0042 only
        content = b"BT /F1 12 Tf <00410042> Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 1

        tounicode_stream = font_obj.get("/ToUnicode")
        assert tounicode_stream is not None
        assert tounicode_stream.objgen == original_stream.objgen
        assert bytes(tounicode_stream.read_bytes()) == cmap_data

    def test_font_without_tounicode_not_affected(self):
        """Font without ToUnicode is subsetted without errors."""
        pdf = new_pdf()
        font_data = _load_liberation_sans()

        font_obj = _make_embedded_truetype_font(pdf, "LiberationSans", font_data)

        # No ToUnicode entry
        assert font_obj.get("/ToUnicode") is None

        font_dict = Dictionary(F1=font_obj)
        content = b"BT /F1 12 Tf (AB) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 1
        # Still no ToUnicode
        assert font_obj.get("/ToUnicode") is None


def _make_font_with_fstype(fstype_value: int) -> bytes:
    """Creates a minimal TrueType font with a specific fsType value."""
    from fontTools.fontBuilder import FontBuilder
    from fontTools.ttLib.tables._g_l_y_f import Glyph

    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder([".notdef", "A", "B", "space"])
    fb.setupCharacterMap({65: "A", 66: "B", 32: "space"})
    fb.setupGlyf(
        {
            ".notdef": Glyph(),
            "A": Glyph(),
            "B": Glyph(),
            "space": Glyph(),
        }
    )
    fb.setupHorizontalMetrics(
        {
            ".notdef": (500, 0),
            "A": (600, 0),
            "B": (600, 0),
            "space": (250, 0),
        }
    )
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupNameTable({"familyName": "TestFS", "styleName": "Regular"})
    fb.setupOS2(fsType=fstype_value)
    fb.setupPost()

    buf = BytesIO()
    fb.font.save(buf)
    return buf.getvalue()


class TestCheckSubsettingAllowed:
    """Tests for _check_subsetting_allowed."""

    def test_installable_font_allowed(self):
        """Font with fsType 0 (installable) is allowed."""
        font_data = _make_font_with_fstype(0x0000)
        result = SubsettingResult()
        assert _check_subsetting_allowed(font_data, "Test", result) is True
        assert result.warnings == []
        assert result.fonts_skipped == []

    def test_no_subsetting_bit_blocks(self):
        """Font with fsType 0x0100 (no subsetting) is blocked."""
        font_data = _make_font_with_fstype(0x0100)
        result = SubsettingResult()
        assert _check_subsetting_allowed(font_data, "Test", result) is False
        assert any("no subsetting" in s for s in result.fonts_skipped)
        assert any("No subsetting" in w for w in result.warnings)

    def test_restricted_license_blocks_subsetting(self):
        """Font with fsType 0x0002 (restricted) blocks subsetting."""
        font_data = _make_font_with_fstype(0x0002)
        result = SubsettingResult()
        assert _check_subsetting_allowed(font_data, "Test", result) is False
        assert any("Restricted License" in w for w in result.warnings)
        assert any("embedding not allowed" in s for s in result.fonts_skipped)

    def test_invalid_font_data_allows(self):
        """Invalid font data (no OS/2) defaults to allowing subsetting."""
        result = SubsettingResult()
        assert _check_subsetting_allowed(b"not a font", "Test", result) is True
        assert result.warnings == []

    def test_bitmap_only_blocks_subsetting(self):
        """Bitmap-only embedding flags block outline subsetting too."""
        font_data = _make_font_with_fstype(0x0200)
        result = SubsettingResult()
        assert _check_subsetting_allowed(font_data, "Test", result) is False
        assert any("Bitmap embedding only" in w for w in result.warnings)
        assert any("embedding not allowed" in s for s in result.fonts_skipped)


class TestFontSubsetterFsType:
    """Integration tests for fsType checking in FontSubsetter."""

    def test_no_subsetting_font_skipped(self):
        """Font with no-subsetting fsType is skipped by FontSubsetter."""
        pdf = new_pdf()
        font_data = _make_font_with_fstype(0x0100)

        font_obj = _make_embedded_truetype_font(pdf, "NoSubsetFont", font_data)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf (AB) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 0
        assert any("no subsetting" in s for s in result.fonts_skipped)
        assert any("No subsetting" in w for w in result.warnings)

        # Font name should NOT have a subset prefix
        base_font = str(font_obj.get("/BaseFont"))
        assert "+" not in base_font

    def test_installable_font_subsetted(self):
        """Font with installable fsType is subsetted normally."""
        pdf = new_pdf()
        font_data = _make_font_with_fstype(0x0000)

        font_obj = _make_embedded_truetype_font(pdf, "InstallableFont", font_data)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf (AB) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 1
        assert result.bytes_saved > 0

    def test_restricted_license_skips_subsetting(self):
        """Font with restricted license fsType is skipped with warning."""
        pdf = new_pdf()
        font_data = _make_font_with_fstype(0x0002)

        font_obj = _make_embedded_truetype_font(pdf, "RestrictedFont", font_data)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf (AB) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 0
        assert any("Restricted License" in w for w in result.warnings)
        assert any("embedding not allowed" in s for s in result.fonts_skipped)

    def test_editable_embedding_is_info_only(self, caplog):
        """Editable embedding should not surface as a subsetting warning."""
        pdf = new_pdf()
        font_data = _make_font_with_fstype(0x0008)

        font_obj = _make_embedded_truetype_font(pdf, "EditableFont", font_data)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf (AB) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        caplog.set_level("INFO")
        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 1
        assert not any("Editable embedding allowed" in w for w in result.warnings)
        assert any(
            "Editable embedding allowed" in record.message for record in caplog.records
        )

    def test_no_subsetting_cidfont_skipped(self):
        """CIDFont with no-subsetting fsType is skipped."""
        pdf = new_pdf()
        font_data = _make_font_with_fstype(0x0100)

        font_obj = _make_embedded_cidfont(pdf, "NoSubsetCID", font_data)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf <00410042> Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 0
        assert any("no subsetting" in s for s in result.fonts_skipped)


class TestResolveSimpleFontEncoding:
    """Tests for _resolve_simple_font_encoding."""

    def test_winansi_encoding(self):
        """WinAnsiEncoding produces glyph name mapping."""
        pdf = new_pdf()
        font = Dictionary(
            Type=Name.Font,
            Subtype=Name.TrueType,
            BaseFont=Name("/TestFont"),
            Encoding=Name.WinAnsiEncoding,
        )
        font_obj = pdf.make_indirect(font)

        result = _resolve_simple_font_encoding(font_obj)

        assert result is not None
        assert result[65] == "A"
        assert result[32] == "space"
        assert result[160] == "space"
        assert result[173] == "hyphen"
        assert result[178] == "twosuperior"

    def test_standard_encoding(self):
        """StandardEncoding produces correct glyph name mapping."""
        pdf = new_pdf()
        font = Dictionary(
            Type=Name.Font,
            Subtype=Name.Type1,
            BaseFont=Name("/TestFont"),
            Encoding=Name("/StandardEncoding"),
        )
        font_obj = pdf.make_indirect(font)

        result = _resolve_simple_font_encoding(font_obj)

        assert result is not None
        assert result[65] == "A"
        assert result[225] == "AE"  # StandardEncoding specific

    def test_macroman_encoding(self):
        """MacRomanEncoding produces glyph name mapping."""
        pdf = new_pdf()
        font = Dictionary(
            Type=Name.Font,
            Subtype=Name.TrueType,
            BaseFont=Name("/TestFont"),
            Encoding=Name("/MacRomanEncoding"),
        )
        font_obj = pdf.make_indirect(font)

        result = _resolve_simple_font_encoding(font_obj)

        assert result is not None
        assert result[65] == "A"

    def test_encoding_dict_with_differences(self):
        """Encoding dictionary with Differences overrides base entries."""
        pdf = new_pdf()
        enc_dict = Dictionary()
        enc_dict[Name("/BaseEncoding")] = Name.WinAnsiEncoding
        enc_dict[Name("/Differences")] = Array(
            [
                128,
                Name("/Euro"),
                Name("/ellipsis"),
            ]
        )
        font = Dictionary(
            Type=Name.Font,
            Subtype=Name.TrueType,
            BaseFont=Name("/TestFont"),
            Encoding=enc_dict,
        )
        font_obj = pdf.make_indirect(font)

        result = _resolve_simple_font_encoding(font_obj)

        assert result is not None
        # Differences override
        assert result[128] == "Euro"
        assert result[129] == "ellipsis"
        # Base encoding still works for other codes
        assert result[65] == "A"
        assert result[160] == "space"
        assert result[173] == "hyphen"

    def test_no_encoding_returns_none(self):
        """Font without /Encoding returns None."""
        pdf = new_pdf()
        font = Dictionary(
            Type=Name.Font,
            Subtype=Name.TrueType,
            BaseFont=Name("/TestFont"),
        )
        font_obj = pdf.make_indirect(font)

        result = _resolve_simple_font_encoding(font_obj)

        assert result is None

    def test_encoding_dict_no_base(self):
        """Encoding dict without BaseEncoding defaults to StandardEncoding."""
        pdf = new_pdf()
        enc_dict = Dictionary()
        enc_dict[Name("/Differences")] = Array(
            [
                200,
                Name("/fi"),
            ]
        )
        font = Dictionary(
            Type=Name.Font,
            Subtype=Name.TrueType,
            BaseFont=Name("/TestFont"),
            Encoding=enc_dict,
        )
        font_obj = pdf.make_indirect(font)

        result = _resolve_simple_font_encoding(font_obj)

        assert result is not None
        # Differences override
        assert result[200] == "fi"
        # Base is StandardEncoding
        assert result[65] == "A"


class TestBuildGlyphnamesFromUnicode:
    """Tests for _build_glyphnames_from_unicode."""

    def test_basic_ascii(self):
        """Maps ASCII Unicode values to standard glyph names."""
        mapping = {65: 0x0041, 66: 0x0042, 32: 0x0020}
        result = _build_glyphnames_from_unicode(mapping)

        assert result[65] == "A"
        assert result[66] == "B"
        assert result[32] == "space"

    def test_unknown_unicode_omitted(self):
        """Unicode values without AGL entry are omitted."""
        # U+FFFF has no standard glyph name
        mapping = {1: 0xFFFF}
        result = _build_glyphnames_from_unicode(mapping)

        assert 1 not in result

    def test_empty_input(self):
        """Empty mapping returns empty result."""
        assert _build_glyphnames_from_unicode({}) == {}


class TestBuildMacRomanGlyphnames:
    """MacRomanEncoding glyph names follow ISO 32000-1, Annex D."""

    def test_pdf_table_names_ligatures_and_currency(self):
        names = _build_macroman_glyphnames()

        assert names[0xDE] == "fi"
        assert names[0xDF] == "fl"
        assert names[0xDB] == "currency"
        assert names[0x41] == "A"

    def test_mac_os_only_codes_keep_their_names(self):
        """Codes undefined in the PDF table are not turned into .notdef."""
        assert _build_macroman_glyphnames()[0xAD] == "notequal"


class TestPopulateFromEncoding:
    """Tests for _populate_from_encoding."""

    def test_direct_glyph_name_match(self):
        """Glyph names found in font use populate(glyphs=)."""
        from fontTools.fontBuilder import FontBuilder
        from fontTools.subset import Options, Subsetter
        from fontTools.ttLib.tables._g_l_y_f import Glyph

        fb = FontBuilder(1000, isTTF=True)
        fb.setupGlyphOrder([".notdef", "A", "B", "space"])
        fb.setupCharacterMap({65: "A", 66: "B", 32: "space"})
        fb.setupGlyf(
            {
                ".notdef": Glyph(),
                "A": Glyph(),
                "B": Glyph(),
                "space": Glyph(),
            }
        )
        fb.setupHorizontalMetrics(
            {
                ".notdef": (500, 0),
                "A": (600, 0),
                "B": (600, 0),
                "space": (250, 0),
            }
        )
        fb.setupHorizontalHeader(ascent=800, descent=-200)
        fb.setupNameTable({"familyName": "Test", "styleName": "Regular"})
        fb.setupOS2()
        fb.setupPost()

        tt_font = fb.font
        options = Options()
        options.retain_gids = True
        subsetter = Subsetter(options=options)

        # Encoding maps code 65 -> "A", code 32 -> "space"
        code_to_glyphname = {65: "A", 32: "space"}
        used_codes = {65, 32}

        _populate_from_encoding(subsetter, tt_font, used_codes, code_to_glyphname)
        subsetter.subset(tt_font)

        # Glyphs A and space should be retained
        glyph_order = tt_font.getGlyphOrder()
        assert "A" in glyph_order
        assert "space" in glyph_order
        tt_font.close()


class TestSubsetWithEncoding:
    """Integration tests for encoding-aware subsetting."""

    def test_subset_with_code_to_glyphname(self):
        """_subset_font_data with code_to_glyphname produces smaller font."""
        font_data = _load_liberation_sans()
        used_codes = {65, 66}  # A, B
        code_to_glyphname = {65: "A", 66: "B"}

        result = _subset_font_data(
            font_data,
            used_codes,
            is_cid=False,
            code_to_glyphname=code_to_glyphname,
        )

        assert result is not None
        assert len(result) < len(font_data)

    def test_subset_with_custom_differences(self):
        """Full integration: font with custom Differences is subsetted."""
        pdf = new_pdf()
        font_data = _load_liberation_sans()

        # Create font with custom encoding + Differences
        enc_dict = Dictionary()
        enc_dict[Name("/BaseEncoding")] = Name.WinAnsiEncoding
        enc_dict[Name("/Differences")] = Array(
            [
                65,
                Name("/B"),  # Code 65 remapped to glyph "B"
            ]
        )

        font_stream = Stream(pdf, font_data)
        font_stream[Name.Length1] = len(font_data)

        font_descriptor = pdf.make_indirect(
            Dictionary(
                Type=Name.FontDescriptor,
                FontName=Name("/CustomEnc"),
                Flags=32,
                FontBBox=Array([-500, -300, 1300, 1000]),
                ItalicAngle=0,
                Ascent=900,
                Descent=-200,
                CapHeight=700,
                StemV=80,
                FontFile2=pdf.make_indirect(font_stream),
            )
        )

        font = Dictionary(
            Type=Name.Font,
            Subtype=Name.TrueType,
            BaseFont=Name("/CustomEnc"),
            FirstChar=0,
            LastChar=255,
            Widths=Array([600] * 256),
            Encoding=enc_dict,
            FontDescriptor=font_descriptor,
        )
        font_obj = pdf.make_indirect(font)
        font_dict = Dictionary(F1=font_obj)

        # Content uses code 65 (which via Differences maps to glyph "B")
        content = b"BT /F1 12 Tf (A) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 1
        assert result.bytes_saved > 0

    def test_subset_no_encoding_fallback(self):
        """Font without encoding falls back to codes-as-unicodes."""
        pdf = new_pdf()
        font_data = _load_liberation_sans()

        font_stream = Stream(pdf, font_data)
        font_stream[Name.Length1] = len(font_data)

        font_descriptor = pdf.make_indirect(
            Dictionary(
                Type=Name.FontDescriptor,
                FontName=Name("/NoEnc"),
                Flags=32,
                FontBBox=Array([-500, -300, 1300, 1000]),
                ItalicAngle=0,
                Ascent=900,
                Descent=-200,
                CapHeight=700,
                StemV=80,
                FontFile2=pdf.make_indirect(font_stream),
            )
        )

        # No Encoding entry
        font = Dictionary(
            Type=Name.Font,
            Subtype=Name.TrueType,
            BaseFont=Name("/NoEnc"),
            FirstChar=0,
            LastChar=255,
            Widths=Array([600] * 256),
            FontDescriptor=font_descriptor,
        )
        font_obj = pdf.make_indirect(font)
        font_dict = Dictionary(F1=font_obj)

        content = b"BT /F1 12 Tf (AB) Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 1
        assert result.bytes_saved > 0


def _make_symbolic_truetype_font_data() -> bytes:
    """Creates a symbolic TrueType font with (3,0) and (1,0) cmap subtables.

    The font contains glyphs mapped at 0xF020-0xF043 (Microsoft Symbol
    convention) and direct codes 0x20-0x43 (Mac convention).

    Returns:
        Serialized TrueType font bytes.
    """
    from fontTools.fontBuilder import FontBuilder
    from fontTools.ttLib.tables._c_m_a_p import (
        cmap_format_4,
        table__c_m_a_p,
    )
    from fontTools.ttLib.tables._g_l_y_f import Glyph

    glyph_names = [".notdef", "space", "symbolA", "symbolB", "symbolC"]
    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder(glyph_names)
    fb.setupCharacterMap({0x20: "space"})
    fb.setupGlyf({name: Glyph() for name in glyph_names})
    metrics = {name: (500, 0) for name in glyph_names}
    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=800, descent=-200)
    fb.setupNameTable({"familyName": "TestSymbol", "styleName": "Regular"})
    fb.setupOS2(sTypoAscender=800, sTypoDescender=-200, sCapHeight=700)
    fb.setupPost()
    fb.setupHead(unitsPerEm=1000)

    tt = fb.font

    # Replace cmap with (3,0) and (1,0) subtables
    cmap_table = table__c_m_a_p()
    cmap_table.tableVersion = 0

    # (3,0) Microsoft Symbol: codes at 0xF0XX
    subtable30 = cmap_format_4(4)
    subtable30.platformID = 3
    subtable30.platEncID = 0
    subtable30.format = 4
    subtable30.reserved = 0
    subtable30.length = 0
    subtable30.language = 0
    subtable30.cmap = {
        0xF020: "space",
        0xF041: "symbolA",
        0xF042: "symbolB",
        0xF043: "symbolC",
    }

    # (1,0) Mac Roman: direct codes
    subtable10 = cmap_format_4(4)
    subtable10.platformID = 1
    subtable10.platEncID = 0
    subtable10.format = 4
    subtable10.reserved = 0
    subtable10.length = 0
    subtable10.language = 0
    subtable10.cmap = {
        0x20: "space",
        0x41: "symbolA",
        0x42: "symbolB",
        0x43: "symbolC",
    }

    cmap_table.tables = [subtable10, subtable30]
    tt["cmap"] = cmap_table

    buf = BytesIO()
    tt.save(buf)
    tt.close()
    return buf.getvalue()


def _make_embedded_symbolic_font(pdf, font_name, font_data):
    """Creates an embedded symbolic TrueType font (Flags=4, no Encoding).

    Returns the indirect font object.
    """
    font_stream = Stream(pdf, font_data)
    font_stream[Name.Length1] = len(font_data)

    font_descriptor = pdf.make_indirect(
        Dictionary(
            Type=Name.FontDescriptor,
            FontName=Name(f"/{font_name}"),
            Flags=4,  # Symbolic
            FontBBox=Array([-500, -300, 1300, 1000]),
            ItalicAngle=0,
            Ascent=900,
            Descent=-200,
            CapHeight=700,
            StemV=80,
            FontFile2=pdf.make_indirect(font_stream),
        )
    )

    font = Dictionary(
        Type=Name.Font,
        Subtype=Name.TrueType,
        BaseFont=Name(f"/{font_name}"),
        FirstChar=0,
        LastChar=255,
        Widths=Array([500] * 256),
        FontDescriptor=font_descriptor,
        # No Encoding — symbolic font
    )

    return pdf.make_indirect(font)


class TestSymbolicTrueTypeSubsetting:
    """Symbolic TrueType fonts should preserve cmap during subsetting."""

    def test_symbolic_font_subsetted(self) -> None:
        """Symbolic TrueType font is subsetted successfully."""
        from fontTools.ttLib import TTFont

        font_data = _make_symbolic_truetype_font_data()
        pdf = new_pdf()
        font_obj = _make_embedded_symbolic_font(pdf, "TestSymbol", font_data)
        font_dict = Dictionary(F1=font_obj)
        content = b"BT /F1 12 Tf <4142> Tj ET"
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=font_dict),
            Contents=pdf.make_stream(content),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subsetter = FontSubsetter(pdf)
        result = subsetter.subset_all_fonts()

        assert len(result.fonts_subsetted) == 1
        assert result.bytes_saved > 0

        # Verify the subsetted font has a (3,0) cmap subtable
        from pdftopdfa.utils import resolve_indirect

        font = resolve_indirect(font_obj)
        fd = resolve_indirect(font["/FontDescriptor"])
        ff2 = resolve_indirect(fd["/FontFile2"])
        new_data = bytes(ff2.read_bytes())

        tt = TTFont(BytesIO(new_data))
        cmap = tt["cmap"]
        has_30 = any(t.platformID == 3 and t.platEncID == 0 for t in cmap.tables)
        assert has_30, "Symbolic font must have (3,0) cmap after subsetting"

        for table in cmap.tables:
            if table.platformID == 3 and table.platEncID == 0:
                assert len(table.cmap) > 0
                break

        tt.close()

    def test_build_symbolic_truetype_encoding(self) -> None:
        """_build_symbolic_truetype_encoding returns code-to-glyph map."""
        from pdftopdfa.fonts.subsetter import (
            _build_symbolic_truetype_encoding,
        )

        font_data = _make_symbolic_truetype_font_data()
        pdf = new_pdf()
        font_obj = _make_embedded_symbolic_font(pdf, "TestSymbol", font_data)

        encoding = _build_symbolic_truetype_encoding(font_obj, font_data)

        assert encoding is not None
        assert encoding.get(0x41) == "symbolA"
        assert encoding.get(0x42) == "symbolB"
        assert encoding.get(0x20) == "space"

    def test_program_byte_mapping_is_not_reinterpreted_as_agl(self) -> None:
        """A byte-cmap glyph name is already the final program glyph."""
        from fontTools.ttLib import TTFont
        from fontTools.ttLib.tables._c_m_a_p import cmap_format_4

        from pdftopdfa.fonts.subsetter import (
            _populate_from_encoding,
            _resolve_truetype_font_encoding_with_source,
        )

        tt_font = TTFont(BytesIO(_make_symbolic_truetype_font_data()))
        # Force all lazy cmap subtables to decompile before replacing one;
        # otherwise fontTools may serialize the original shared table bytes.
        for table in tt_font["cmap"].tables:
            _ = table.cmap
        symbol_cmap = next(
            table
            for table in tt_font["cmap"].tables
            if (table.platformID, table.platEncID) == (3, 0)
        )
        symbol_cmap.cmap = {0xF041: "symbolB"}
        unicode_cmap = cmap_format_4(4)
        unicode_cmap.platformID = 3
        unicode_cmap.platEncID = 1
        unicode_cmap.language = 0
        unicode_cmap.cmap = {
            0x41: "symbolB",
            0x42: "symbolA",
        }
        tt_font["cmap"].tables = [symbol_cmap, unicode_cmap]
        buffer = BytesIO()
        tt_font.save(buffer)
        tt_font.close()

        pdf = new_pdf()
        font_obj = _make_embedded_symbolic_font(
            pdf,
            "TestSymbol",
            buffer.getvalue(),
        )
        encoding, from_program = _resolve_truetype_font_encoding_with_source(
            font_obj,
            buffer.getvalue(),
        )
        assert encoding == {0x41: "symbolB"}
        assert from_program is True

        class CaptureSubsetter:
            glyphs = set()
            unicodes = set()

            def populate(self, *, glyphs=(), unicodes=()):
                self.glyphs.update(glyphs)
                self.unicodes.update(unicodes)

        parsed = TTFont(BytesIO(buffer.getvalue()))
        try:
            capture = CaptureSubsetter()
            _populate_from_encoding(
                capture,
                parsed,
                {0x41},
                encoding,
                glyph_names_are_program=True,
            )
            assert capture.glyphs == {"symbolB"}
            assert "symbolA" not in capture.glyphs
        finally:
            parsed.close()

    def test_f2_symbol_cmap_precedes_conflicting_mac_cmap(self) -> None:
        """Microsoft Symbol F200 mapping is authoritative over Mac Roman."""
        from fontTools.ttLib import TTFont

        from pdftopdfa.fonts.subsetter import _build_symbolic_truetype_encoding

        tt_font = TTFont(BytesIO(_make_symbolic_truetype_font_data()))
        for table in tt_font["cmap"].tables:
            _ = table.cmap
        symbol_cmap = next(
            table
            for table in tt_font["cmap"].tables
            if (table.platformID, table.platEncID) == (3, 0)
        )
        symbol_cmap.cmap = {0xF241: "symbolB"}
        mac_cmap = next(
            table
            for table in tt_font["cmap"].tables
            if (table.platformID, table.platEncID) == (1, 0)
        )
        mac_cmap.cmap = {0x41: "symbolA"}
        buffer = BytesIO()
        tt_font.save(buffer)
        tt_font.close()

        pdf = new_pdf()
        font_obj = _make_embedded_symbolic_font(
            pdf,
            "TestSymbol",
            buffer.getvalue(),
        )

        assert _build_symbolic_truetype_encoding(
            font_obj,
            buffer.getvalue(),
        ) == {0x41: "symbolB"}

    def test_existing_symbol_cmap_wins_over_difference_when_subsetting(self) -> None:
        """Subsetting follows the authoritative Microsoft Symbol cmap."""
        from fontTools.ttLib import TTFont
        from fontTools.ttLib.tables._c_m_a_p import cmap_format_4

        from pdftopdfa.sanitizers.truetype_encoding import (
            sanitize_truetype_encoding,
        )

        tt_font = TTFont(BytesIO(_load_noto_sans_symbols2()))
        expected_glyph = tt_font.getBestCmap()[0x2714]
        symbol_cmap = cmap_format_4(4)
        symbol_cmap.platformID = 3
        symbol_cmap.platEncID = 0
        symbol_cmap.language = 0
        symbol_cmap.cmap = {0xF041: expected_glyph}
        tt_font["cmap"].tables.append(symbol_cmap)
        buffer = BytesIO()
        tt_font.save(buffer)
        tt_font.close()

        pdf = new_pdf()
        font_obj = _make_embedded_symbolic_font(
            pdf,
            "TestSymbol",
            buffer.getvalue(),
        )
        font_obj[Name.Encoding] = pdf.make_indirect(
            Dictionary(
                Type=Name.Encoding,
                Differences=Array([52, Name("/a20")]),
            )
        )
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=Dictionary(F1=font_obj)),
            Contents=pdf.make_stream(b"BT /F1 12 Tf <41> Tj ET"),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        subset_result = FontSubsetter(pdf).subset_all_fonts()
        sanitize_truetype_encoding(pdf)

        assert len(subset_result.fonts_subsetted) == 1
        assert font_obj.get("/Encoding") is None
        font_stream = font_obj.FontDescriptor.FontFile2
        subsetted_font = TTFont(BytesIO(font_stream.read_bytes()))
        try:
            assert subsetted_font.getBestCmap()[0x2714] == expected_glyph
            symbol_cmap = next(
                table
                for table in subsetted_font["cmap"].tables
                if table.platformID == 3 and table.platEncID == 0
            )
            assert symbol_cmap.cmap[0xF041] == expected_glyph
            assert 0xF034 not in symbol_cmap.cmap
        finally:
            subsetted_font.close()

    def test_mac_symbol_cmap_survives_subsetting(self) -> None:
        """A Mac-only symbolic byte cmap remains usable after subsetting."""
        from fontTools.ttLib import TTFont

        tt_font = TTFont(BytesIO(_make_symbolic_truetype_font_data()))
        tt_font["cmap"].tables = [
            table
            for table in tt_font["cmap"].tables
            if not (table.platformID == 3 and table.platEncID == 0)
        ]
        buffer = BytesIO()
        tt_font.save(buffer)
        tt_font.close()

        pdf = new_pdf()
        font_obj = _make_embedded_symbolic_font(
            pdf,
            "TestSymbol",
            buffer.getvalue(),
        )
        page_dict = Dictionary(
            Type=Name.Page,
            MediaBox=Array([0, 0, 612, 792]),
            Resources=Dictionary(Font=Dictionary(F1=font_obj)),
            Contents=pdf.make_stream(b"BT /F1 12 Tf <4142> Tj ET"),
        )
        pdf.pages.append(pikepdf.Page(page_dict))

        result = FontSubsetter(pdf).subset_all_fonts()

        assert len(result.fonts_subsetted) == 1
        font_stream = font_obj.FontDescriptor.FontFile2
        subsetted_font = TTFont(BytesIO(font_stream.read_bytes()))
        try:
            mac_cmap = next(
                table
                for table in subsetted_font["cmap"].tables
                if table.platformID == 1 and table.platEncID == 0
            )
            assert mac_cmap.cmap[0x41] == "symbolA"
            assert mac_cmap.cmap[0x42] == "symbolB"
        finally:
            subsetted_font.close()

    def test_nonsymbolic_font_returns_none(self) -> None:
        """Non-symbolic font should return None."""
        from pdftopdfa.fonts.subsetter import (
            _build_symbolic_truetype_encoding,
        )

        font_data = _make_symbolic_truetype_font_data()
        pdf = new_pdf()
        font_obj = _make_embedded_truetype_font(pdf, "TestFont", font_data)

        encoding = _build_symbolic_truetype_encoding(font_obj, font_data)

        assert encoding is None

    def test_rebuild_symbolic_cmap(self) -> None:
        """_rebuild_symbolic_cmap restores (3,0) cmap after subsetting."""
        from fontTools.ttLib import TTFont

        from pdftopdfa.fonts.subsetter import (
            _rebuild_symbolic_cmap,
            _subset_font_data,
        )

        font_data = _make_symbolic_truetype_font_data()

        encoding = {0x41: "symbolA", 0x42: "symbolB", 0x20: "space"}
        used_codes = {0x41, 0x42, 0x20}
        subsetted = _subset_font_data(
            font_data,
            used_codes,
            is_cid=False,
            code_to_glyphname=encoding,
        )

        # Verify cmap is empty
        tt = TTFont(BytesIO(subsetted))
        assert len(tt["cmap"].tables) == 0
        tt.close()

        # Rebuild cmap
        fixed = _rebuild_symbolic_cmap(font_data, subsetted)
        assert fixed != subsetted

        # Verify (3,0) cmap is restored
        tt2 = TTFont(BytesIO(fixed))
        has_30 = any(t.platformID == 3 and t.platEncID == 0 for t in tt2["cmap"].tables)
        assert has_30
        tt2.close()
