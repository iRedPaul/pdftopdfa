# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""PaddleOCR engine plugin for OCRmyPDF."""

from __future__ import annotations

import functools
import itertools
import logging
import math
import re
import statistics
import threading
import unicodedata
from argparse import SUPPRESS
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import ocrmypdf
import pikepdf
from ocrmypdf.builtin_plugins import pypdfium as pypdfium_rasterizer
from ocrmypdf.helpers import Resolution
from ocrmypdf.hocrtransform import Baseline, BoundingBox, OcrClass, OcrElement
from ocrmypdf.pluginspec import OcrEngine, OrientationConfidence
from pdfminer.encodingdb import EncodingDB, name2unicode
from pdfminer.fontmetrics import FONT_METRICS
from pdfminer.layout import LTChar
from pdfminer.pdfdevice import PDFTextDevice
from pdfminer.pdfdocument import PDFDocument
from pdfminer.pdffont import PDFFont, PDFSimpleFont
from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager
from pdfminer.pdfpage import LITERAL_PAGE, PDFPage
from pdfminer.pdfparser import PDFParser
from pdfminer.pdftypes import PDFObjRef, resolve1
from pdfminer.psparser import literal_name
from PIL import Image, ImageDraw
from pydantic import BaseModel

from ._ocr_runtime import _MODEL_FILENAMES as _MODEL_FILENAMES
from ._ocr_runtime import (
    _format_exception_message,
    _ModelSpec,
    _validate_model_directory,
    execution_provider_base,
    onnxruntime_engine_config,
    require_execution_provider,
    validate_ocr_execution_provider,
)
from .exceptions import OCRError
from .fonts.encodings import SYMBOL_ENCODING, ZAPFDINGBATS_ENCODING
from .ocr import (
    _OCR_MANIFEST_SCHEMA_VERSION,
    _OCR_MAX_PAGE_RASTER_PIXELS,
    _OCR_PAGE_MANIFEST_TYPE,
    PADDLE_OCR_LANGUAGES,
    _latin_only_ocr_languages,
    _ocr_raster_pixel_count,
    _validate_ocr_page_manifest,
    _write_json_atomic,
)

if TYPE_CHECKING:
    import pluggy
    from ocrmypdf._jobcontext import PageContext
    from ocrmypdf._options import OcrOptions
    from pdfminer.pdfcolor import PDFColorSpace
    from pdfminer.pdfdevice import PDFTextSeq
    from pdfminer.pdfinterp import PDFGraphicState, PDFTextState
    from pdfminer.utils import Matrix

logger = logging.getLogger(__name__)

_TESSERACT_PLUGIN = "ocrmypdf.builtin_plugins.tesseract_ocr"
_MIN_DESKEW_ANGLE = 0.05
_MAX_DESKEW_ANGLE = 10.0
_TEXT_DETECTION_LIMIT_SIDE_LEN = 1600
_SPANNING_LINE_WIDTH_RATIO = 0.7
# OCRmyPDF 17.8.1 stores the unmasked page raster of each OCR image here.
_OCRMYPDF_PAGE_RASTER = "rasterize.png"
# OCRmyPDF's text blanks are undone only when they land more than this many
# raster pixels off; smaller offsets come from rounding the raster size.
_TEXT_MASK_TOLERANCE_PIXELS = 2.0
_PIXEL_COMPARISON_ROWS = 256
# pdfminer never repairs these fonts; any other subtype may be a simple font.
_NON_REPAIRABLE_FONT_SUBTYPES = frozenset({pikepdf.Name.Type0, pikepdf.Name.Type3})
# FontDescriptor flag bit 6 marks a font that uses the standard Latin set.
_NONSYMBOLIC_FONT_FLAG = 1 << 5
# Space advances from Adobe's Symbol and ZapfDingbats AFM files.
_SYMBOLIC_STANDARD_SPACE_WIDTHS = {"Symbol": 250.0, "ZapfDingbats": 278.0}

_TextArea = tuple[float, float, float, float]


@dataclass(frozen=True)
class _CachedPrediction:
    result: Any
    model_pair: tuple[Path, Path, str]
    image_size: tuple[int, int]
    latin_only: bool


_DETECTION_MODEL = _ModelSpec(name="PP-OCRv6_medium_det")
_RECOGNITION_MODEL = _ModelSpec(name="PP-OCRv6_medium_rec")


@dataclass(frozen=True)
class _LayoutRegion:
    left: float
    top: float
    right: float
    bottom: float


class _PaddleOptions(BaseModel):
    """Private OCRmyPDF options used to carry model directories to workers."""

    detection_model_dir: Path | None = None
    recognition_model_dir: Path | None = None
    execution_provider: str = "cpu"
    layout: bool = False
    manifest_dir: Path | None = None
    mask_all_text: bool = False


class _TesseractCompatibilityOptions(BaseModel):
    """Fields OCRmyPDF 17.8.1 reads even when Tesseract is blocked."""

    pagesegmode: int | None = None
    downsample_above: int = 32767
    downsample_large_images: bool = True


_model_lock = threading.RLock()
_prediction_lock = threading.RLock()
_cached_pair: tuple[Path, Path] | None = None
_cached_fingerprint: tuple[tuple[int, int, int, int, int, int], ...] | None = None
_cached_model: Any | None = None
_cached_execution_provider: str | None = None
_pending_deskew_results: dict[tuple[Path, int], _CachedPrediction] = {}
_prediction_result_by_image: dict[Path, _CachedPrediction] = {}
_coordinate_dpi_lock = threading.Lock()
_coordinate_dpi_by_image: dict[Path, float] = {}


def _resolve_model_directories(
    detection_model_dir: Path | None,
    recognition_model_dir: Path | None,
) -> tuple[Path, Path]:
    if detection_model_dir is None or recognition_model_dir is None:
        raise OCRError(
            "Both PaddleOCR detection and recognition model directories are required"
        )
    try:
        unresolved_pair = (
            Path(detection_model_dir).expanduser(),
            Path(recognition_model_dir).expanduser(),
        )
    except (OSError, TypeError, ValueError) as exc:
        raise OCRError(f"Invalid PaddleOCR model directory: {exc}") from exc

    if any(model_dir.is_symlink() for model_dir in unresolved_pair):
        raise OCRError("PaddleOCR model directories must not be symbolic links")

    try:
        pair = tuple(model_dir.resolve() for model_dir in unresolved_pair)
    except (OSError, RuntimeError) as exc:
        raise OCRError(f"Invalid PaddleOCR model directory: {exc}") from exc
    return pair


def _resolve_and_validate_model_directories(
    detection_model_dir: Path | None,
    recognition_model_dir: Path | None,
    *,
    recheck: bool,
) -> tuple[Path, Path]:
    pair = _resolve_model_directories(
        detection_model_dir,
        recognition_model_dir,
    )

    with _model_lock:
        if not recheck and pair == _cached_pair and _cached_fingerprint is not None:
            return pair

        fingerprint = (
            *_validate_model_directory(pair[0], _DETECTION_MODEL),
            *_validate_model_directory(pair[1], _RECOGNITION_MODEL),
        )
        if pair != _cached_pair or fingerprint != _cached_fingerprint:
            _replace_cached_model(pair, fingerprint)
        return pair


def validate_model_directories(
    detection_model_dir: Path | None,
    recognition_model_dir: Path | None,
) -> tuple[Path, Path]:
    """Validate the offline PP-OCRv6 Medium model directory structure."""
    with _prediction_lock:
        return _resolve_and_validate_model_directories(
            detection_model_dir,
            recognition_model_dir,
            recheck=True,
        )


def _replace_cached_model(
    pair: tuple[Path, Path],
    fingerprint: tuple[tuple[int, int, int, int, int, int], ...],
) -> None:
    global _cached_execution_provider, _cached_fingerprint, _cached_model, _cached_pair

    if _cached_model is not None:
        close = getattr(_cached_model, "close", None)
        if callable(close):
            close()
    _cached_model = None
    _cached_execution_provider = None
    _cached_pair = pair
    _cached_fingerprint = fingerprint


def _create_model(
    detection_model_dir: Path,
    recognition_model_dir: Path,
    execution_provider: str = "cpu",
) -> Any:
    try:
        from paddleocr import PaddleOCR

        paddlex_logger = logging.getLogger("paddlex")
        paddlex_logger.setLevel(
            max(paddlex_logger.getEffectiveLevel(), logger.getEffectiveLevel())
        )
        model = PaddleOCR(
            text_detection_model_name=_DETECTION_MODEL.name,
            text_detection_model_dir=str(detection_model_dir),
            text_recognition_model_name=_RECOGNITION_MODEL.name,
            text_recognition_model_dir=str(recognition_model_dir),
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            text_det_limit_side_len=_TEXT_DETECTION_LIMIT_SIDE_LEN,
            text_det_limit_type="max",
            return_word_box=True,
            engine="onnxruntime",
            device="cpu",
            engine_config=onnxruntime_engine_config(execution_provider),
        )
        if execution_provider_base(execution_provider) == "directml":
            try:
                pipeline = model.paddlex_pipeline
                require_execution_provider(
                    pipeline.text_det_model.runner.session,
                    execution_provider,
                )
                require_execution_provider(
                    pipeline.text_rec_model.runner.session,
                    execution_provider,
                )
            except Exception:
                close = getattr(model, "close", None)
                if callable(close):
                    close()
                raise
        return model
    except OCRError:
        raise
    except Exception as exc:
        raise OCRError(
            f"Could not initialize PaddleOCR: {_format_exception_message(exc)}"
        ) from exc


def _get_model(options: OcrOptions) -> Any:
    paddle_options = options.paddle
    execution_provider = validate_ocr_execution_provider(
        getattr(paddle_options, "execution_provider", "cpu")
    )
    global _cached_execution_provider, _cached_model
    with _prediction_lock:
        pair = _resolve_and_validate_model_directories(
            paddle_options.detection_model_dir,
            paddle_options.recognition_model_dir,
            recheck=False,
        )
        with _model_lock:
            if (
                _cached_model is not None
                and _cached_execution_provider != execution_provider
            ):
                close = getattr(_cached_model, "close", None)
                if callable(close):
                    close()
                _cached_model = None
            if _cached_model is None:
                _cached_model = _create_model(*pair, execution_provider)
                _cached_execution_provider = execution_provider
            return _cached_model


def _model_pair_for_cache(options: OcrOptions) -> tuple[Path, Path, str] | None:
    try:
        paddle_options = options.paddle
        if (
            paddle_options.detection_model_dir is None
            or paddle_options.recognition_model_dir is None
        ):
            return None
        pair = (
            Path(paddle_options.detection_model_dir).expanduser().resolve(),
            Path(paddle_options.recognition_model_dir).expanduser().resolve(),
        )
        execution_provider = validate_ocr_execution_provider(
            getattr(paddle_options, "execution_provider", "cpu")
        )
        return (*pair, execution_provider)
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return None


def _page_cache_key(path: Path) -> tuple[Path, int] | None:
    try:
        resolved = path.resolve()
    except (OSError, RuntimeError):
        return None
    page_prefix, separator, _name = resolved.name.partition("_")
    if not separator or not page_prefix.isascii() or not page_prefix.isdecimal():
        return None
    try:
        page_number = int(page_prefix)
    except ValueError:
        return None
    if page_number <= 0:
        return None
    return resolved.parent, page_number


def _discard_stale_prediction_results() -> None:
    stale_pages = [key for key in _pending_deskew_results if not key[0].is_dir()]
    for key in stale_pages:
        _pending_deskew_results.pop(key, None)

    stale_images = [
        path for path in _prediction_result_by_image if not path.parent.is_dir()
    ]
    for path in stale_images:
        _prediction_result_by_image.pop(path, None)


def _ocr_image_masks_text(page: PageContext) -> bool:
    """Return conservatively whether OCRmyPDF will blank existing text areas."""
    try:
        return any(
            page.pageinfo.get_textareas(
                visible=None,
                corrupt=None,
            )
        )
    except Exception:
        return True


def _has_only_latin_letters(character: str) -> bool:
    for value in character:
        category = unicodedata.category(value)[0]
        if category == "L":
            if "LATIN" not in unicodedata.name(value, ""):
                return False
        elif not value.isspace() and category not in {"M", "N", "P", "S"}:
            return False
    return True


def _latin_only(options: OcrOptions) -> bool:
    return _latin_only_ocr_languages(list(options.languages))


@contextmanager
def _allowed_character_decoder(
    text_rec_model: Any,
    allowed_characters: str | None,
    *,
    latin_only: bool = False,
) -> Iterator[None]:
    if allowed_characters is None and not latin_only:
        yield
        return

    decoder = text_rec_model.post_op
    try:
        characters = decoder.character
        ignored_tokens = set(decoder.get_ignored_tokens())
    except AttributeError as exc:
        raise OCRError("PP-OCRv6 CTC decoder is unavailable") from exc

    allowed = set(allowed_characters) if allowed_characters is not None else None
    masked_classes = np.array(
        [
            index not in ignored_tokens
            and (
                allowed is not None
                and character not in allowed
                or latin_only
                and not _has_only_latin_letters(character)
            )
            for index, character in enumerate(characters)
        ],
        dtype=bool,
    )

    def decode(prediction: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            logits = np.asarray(prediction[0])
        except (IndexError, TypeError) as exc:
            raise OCRError("PP-OCRv6 CTC decoder received invalid logits") from exc
        if logits.ndim == 0 or logits.shape[-1] != len(characters):
            raise OCRError("PP-OCRv6 CTC decoder received incompatible logits")

        masked_logits = np.array(logits, copy=True)
        masked_logits[..., masked_classes] = -np.inf
        prediction = list(prediction)
        prediction[0] = masked_logits
        return decoder(prediction, *args, **kwargs)

    text_rec_model.post_op = decode
    try:
        yield
    finally:
        text_rec_model.post_op = decoder


def _predict(
    input_file: Path,
    options: OcrOptions,
    *,
    allowed_characters: str | None = None,
    latin_only: bool = False,
    model: Any | None = None,
) -> Any:
    try:
        with _prediction_lock:
            if model is None:
                _discard_stale_prediction_results()
                cached_prediction = _prediction_result_by_image.pop(
                    input_file.resolve(),
                    None,
                )
                if (
                    allowed_characters is None
                    and cached_prediction is not None
                    and cached_prediction.model_pair == _model_pair_for_cache(options)
                    and cached_prediction.latin_only == latin_only
                ):
                    return cached_prediction.result
                model = _get_model(options)
            if allowed_characters is None and not latin_only:
                results = list(
                    model.predict(
                        str(input_file),
                        return_word_box=True,
                        text_det_limit_side_len=_TEXT_DETECTION_LIMIT_SIDE_LEN,
                        text_det_limit_type="max",
                    )
                )
            else:
                with _allowed_character_decoder(
                    model.paddlex_pipeline.text_rec_model,
                    allowed_characters,
                    latin_only=latin_only,
                ):
                    results = list(
                        model.predict(
                            str(input_file),
                            return_word_box=True,
                            text_det_limit_side_len=_TEXT_DETECTION_LIMIT_SIDE_LEN,
                            text_det_limit_type="max",
                        )
                    )
    except OCRError:
        raise
    except Exception as exc:
        raise OCRError(f"PaddleOCR inference failed for {input_file}: {exc}") from exc

    if len(results) != 1:
        raise OCRError(f"PaddleOCR returned {len(results)} results for one page image")
    result = results[0]
    try:
        if "rec_texts" not in result and "res" in result:
            result = result["res"]
    except (KeyError, TypeError):
        pass
    return result


def _text_confidence_results(
    texts: Any,
    scores: Any,
) -> list[tuple[str, float]]:
    text_count = _sequence_length(texts, "rec_texts")
    score_count = _sequence_length(scores, "rec_scores")
    if text_count != score_count:
        raise OCRError(
            "PaddleOCR returned inconsistent recognition arrays: "
            f"rec_texts={text_count}, rec_scores={score_count}"
        )

    results = []
    for index, (text, score) in enumerate(zip(texts, scores, strict=True)):
        if not isinstance(text, str):
            raise OCRError(
                f"PaddleOCR result field rec_texts[{index}] must be a string"
            )
        confidence = _confidence(score)
        if confidence is None:
            raise OCRError(
                f"PaddleOCR result field rec_scores[{index}] is not a valid confidence"
            )
        results.append((text, confidence))
    return results


def _validate_image_options(
    layout: str,
    allowed_characters: str | None,
) -> None:
    if layout not in {"auto", "single_line"}:
        raise ValueError("layout must be 'auto' or 'single_line'")
    if allowed_characters is not None and not isinstance(allowed_characters, str):
        raise TypeError("allowed_characters must be a string or None")


class _ImageOCRSession:
    """Own one lazy PaddleOCR model for sequential image recognition."""

    def __init__(
        self,
        *,
        detection_model_dir: Path,
        recognition_model_dir: Path,
        ocr_execution_provider: str = "cpu",
    ) -> None:
        self._model_directories = _resolve_model_directories(
            detection_model_dir,
            recognition_model_dir,
        )
        _validate_model_directory(self._model_directories[0], _DETECTION_MODEL)
        _validate_model_directory(self._model_directories[1], _RECOGNITION_MODEL)
        self._execution_provider = validate_ocr_execution_provider(
            ocr_execution_provider
        )
        self._model: Any | None = None
        self._closed = False
        self._lock = threading.RLock()

    def recognize_image(
        self,
        input_path: str | Path,
        *,
        layout: str = "auto",
        allowed_characters: str | None = None,
        latin_only: bool = False,
    ) -> list[tuple[str, float]]:
        with self._lock:
            if self._closed:
                raise RuntimeError("OCRSession is closed")
            _validate_image_options(layout, allowed_characters)
            if self._model is None:
                self._model = _create_model(
                    *self._model_directories,
                    self._execution_provider,
                )
            return recognize_image(
                input_path,
                detection_model_dir=self._model_directories[0],
                recognition_model_dir=self._model_directories[1],
                ocr_execution_provider=self._execution_provider,
                layout=layout,
                allowed_characters=allowed_characters,
                _latin_only=latin_only,
                _model=self._model,
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            model = self._model
            self._model = None

        if model is not None:
            close = getattr(model, "close", None)
            if callable(close):
                close()


def recognize_image(
    input_path: str | Path,
    *,
    detection_model_dir: Path,
    recognition_model_dir: Path,
    ocr_execution_provider: str = "cpu",
    layout: str = "auto",
    allowed_characters: str | None = None,
    _latin_only: bool = False,
    _model: Any | None = None,
) -> list[tuple[str, float]]:
    """Recognize text and confidence values in one image with PP-OCRv6."""
    _validate_image_options(layout, allowed_characters)

    input_file = Path(input_path)
    options = SimpleNamespace(
        paddle=_PaddleOptions(
            detection_model_dir=detection_model_dir,
            recognition_model_dir=recognition_model_dir,
            execution_provider=ocr_execution_provider,
        )
    )

    if layout == "auto":
        result = _predict(
            input_file,
            options,
            allowed_characters=allowed_characters,
            latin_only=_latin_only,
            model=_model,
        )
        return _text_confidence_results(
            _field(result, "rec_texts"),
            _field(result, "rec_scores"),
        )

    try:
        with _prediction_lock:
            model = _model if _model is not None else _get_model(options)
            text_rec_model = model.paddlex_pipeline.text_rec_model
            with _allowed_character_decoder(
                text_rec_model,
                allowed_characters,
                latin_only=_latin_only,
            ):
                results = list(
                    text_rec_model(
                        str(input_file),
                        return_word_box=False,
                    )
                )
    except OCRError:
        raise
    except Exception as exc:
        raise OCRError(f"PaddleOCR inference failed for {input_file}: {exc}") from exc

    if len(results) != 1:
        raise OCRError(f"PaddleOCR returned {len(results)} results for one image")
    result = results[0]
    text = _field(result, "rec_text")
    if isinstance(text, tuple):
        text = text[0]
    return _text_confidence_results(
        [text],
        [_field(result, "rec_score")],
    )


def _field(result: Any, name: str) -> Any:
    try:
        return result[name]
    except (KeyError, TypeError) as exc:
        raise OCRError(f"PaddleOCR result is missing {name}") from exc


def _sequence_length(value: Any, name: str) -> int:
    if isinstance(value, str | bytes):
        raise OCRError(f"PaddleOCR result field {name} must be a sequence")
    try:
        return len(value)
    except TypeError as exc:
        raise OCRError(f"PaddleOCR result field {name} must be a sequence") from exc


def _parallel_line_data(result: Any) -> tuple[Any, Any, Any, Any]:
    values = tuple(
        _field(result, name)
        for name in ("rec_texts", "rec_scores", "rec_polys", "rec_boxes")
    )
    lengths = tuple(
        _sequence_length(value, name)
        for value, name in zip(
            values,
            ("rec_texts", "rec_scores", "rec_polys", "rec_boxes"),
            strict=True,
        )
    )
    if len(set(lengths)) != 1:
        raise OCRError(
            "PaddleOCR returned inconsistent line arrays: "
            f"rec_texts={lengths[0]}, rec_scores={lengths[1]}, "
            f"rec_polys={lengths[2]}, rec_boxes={lengths[3]}"
        )
    return values


def _optional_word_data(result: Any, line_count: int) -> tuple[Any, Any] | None:
    try:
        words = result["text_word"]
    except (KeyError, TypeError):
        return None

    regions = None
    for name in ("text_word_region", "text_word_boxes"):
        try:
            candidate = result[name]
        except (KeyError, TypeError):
            continue
        try:
            candidate_length = _sequence_length(candidate, name)
        except OCRError:
            return None
        if candidate_length != line_count:
            return None
        if regions is None:
            regions = candidate

    try:
        words_length = _sequence_length(words, "text_word")
    except OCRError:
        return None
    if words_length != line_count:
        return None
    if regions is None:
        return None
    return words, regions


def _polygon_geometry(
    value: Any,
    width: int,
    height: int,
    *,
    scale: float = 1.0,
    clip: bool = True,
) -> tuple[list[tuple[float, float]], BoundingBox] | None:
    try:
        if len(value) != 4:
            return None
        polygon = []
        for point in value:
            if len(point) != 2:
                return None
            x = float(point[0])
            y = float(point[1])
            if not math.isfinite(x) or not math.isfinite(y):
                return None
            if clip:
                x = min(max(x, 0.0), float(width))
                y = min(max(y, 0.0), float(height))
            polygon.append(
                (
                    x * scale,
                    y * scale,
                )
            )
    except (TypeError, ValueError, IndexError):
        return None

    left = min(point[0] for point in polygon)
    top = min(point[1] for point in polygon)
    right = max(point[0] for point in polygon)
    bottom = max(point[1] for point in polygon)
    area = abs(
        sum(
            x1 * y2 - x2 * y1
            for (x1, y1), (x2, y2) in zip(
                polygon,
                [*polygon[1:], polygon[0]],
                strict=True,
            )
        )
    )
    if right <= left or bottom <= top or area <= 1e-6:
        return None
    return polygon, BoundingBox(left=left, top=top, right=right, bottom=bottom)


def _word_polygon(value: Any) -> Any:
    try:
        if len(value) != 4:
            return ()
        try:
            if all(len(point) == 2 for point in value):
                return value
        except TypeError:
            pass
        left, top, right, bottom = value
        return (
            (left, top),
            (right, top),
            (right, bottom),
            (left, bottom),
        )
    except (TypeError, ValueError):
        return ()


def _line_angle(polygon: list[tuple[float, float]]) -> float:
    first, second = polygon[:2]
    image_angle = math.degrees(math.atan2(second[1] - first[1], second[0] - first[0]))
    return -image_angle


def _word_regions_are_vertical(polygon: list[tuple[float, float]]) -> bool:
    width = max(point[0] for point in polygon) - min(point[0] for point in polygon)
    height = max(point[1] for point in polygon) - min(point[1] for point in polygon)
    return width <= 0.0 or height / width > 1.5


def _line_uses_side_edges(polygon: list[tuple[float, float]]) -> bool:
    crop_width = max(
        math.dist(polygon[0], polygon[1]),
        math.dist(polygon[3], polygon[2]),
    )
    crop_height = max(
        math.dist(polygon[0], polygon[3]),
        math.dist(polygon[1], polygon[2]),
    )
    return crop_width <= 0.0 or crop_height / crop_width >= 1.5


def _text_layer_geometry(
    source_polygon: list[tuple[float, float]],
    rendered_polygon: list[tuple[float, float]],
    text: str,
) -> tuple[float, Baseline]:
    # A single narrow glyph has no reliable vertical signal; prefer horizontal.
    if len(text.strip()) > 1 and _line_uses_side_edges(source_polygon):
        first_start, first_end = source_polygon[0], source_polygon[3]
        second_start, second_end = source_polygon[1], source_polygon[2]
        baseline_start, baseline_end = source_polygon[0], source_polygon[3]
        opposite_start, opposite_end = source_polygon[1], source_polygon[2]
    else:
        first_start, first_end = source_polygon[0], source_polygon[1]
        second_start, second_end = source_polygon[3], source_polygon[2]
        baseline_start, baseline_end = source_polygon[3], source_polygon[2]
        opposite_start, opposite_end = source_polygon[0], source_polygon[1]

    dx = (first_end[0] - first_start[0]) + (second_end[0] - second_start[0])
    dy = (first_end[1] - first_start[1]) + (second_end[1] - second_start[1])
    length = math.hypot(dx, dy)
    if length <= 1e-6:
        dx = first_end[0] - first_start[0]
        dy = first_end[1] - first_start[1]
        length = math.hypot(dx, dy)
    if length <= 1e-6:
        return _line_angle(source_polygon), Baseline()

    unit_x = dx / length
    unit_y = dy / length
    normal_x = -unit_y
    normal_y = unit_x
    if (
        (baseline_start[0] + baseline_end[0]) / 2.0
        - (opposite_start[0] + opposite_end[0]) / 2.0
    ) * normal_x + (
        (baseline_start[1] + baseline_end[1]) / 2.0
        - (opposite_start[1] + opposite_end[1]) / 2.0
    ) * normal_y < 0.0:
        normal_x = -normal_x
        normal_y = -normal_y

    local_points = [
        (
            point[0] * unit_x + point[1] * unit_y,
            point[0] * normal_x + point[1] * normal_y,
        )
        for point in rendered_polygon
    ]
    baseline_points = [
        (
            point[0] * unit_x + point[1] * unit_y,
            point[0] * normal_x + point[1] * normal_y,
        )
        for point in (baseline_start, baseline_end)
    ]
    baseline_dx = baseline_points[1][0] - baseline_points[0][0]
    slope = (
        (baseline_points[1][1] - baseline_points[0][1]) / baseline_dx
        if abs(baseline_dx) > 1e-6
        else 0.0
    )
    if abs(slope) <= 1e-12:
        slope = 0.0
    left = min(point[0] for point in local_points)
    bottom = max(point[1] for point in local_points)
    baseline_at_left = baseline_points[0][1] + slope * (left - baseline_points[0][0])
    intercept = baseline_at_left - bottom
    if abs(intercept) <= 1e-6:
        intercept = 0.0
    textangle = -math.degrees(math.atan2(unit_y, unit_x))
    return textangle, Baseline(
        slope=slope,
        intercept=intercept,
    )


def _confidence(value: Any) -> float | None:
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        return None
    return confidence


def _text_direction(text: str) -> str:
    for character in text:
        bidi_class = unicodedata.bidirectional(character)
        if bidi_class in {"R", "AL"}:
            return "rtl"
        if bidi_class == "L":
            return "ltr"
    return "ltr"


def _fallback_word(
    text: str,
    polygon: list[tuple[float, float]],
    bbox: BoundingBox,
    confidence: float | None,
    language: str,
) -> OcrElement:
    return OcrElement(
        ocr_class=OcrClass.WORD,
        bbox=bbox,
        poly=polygon,
        text=text,
        confidence=confidence,
        direction=_text_direction(text),
        language=language,
    )


def _combined_word_geometry(
    geometries: list[tuple[list[tuple[float, float]], BoundingBox]],
    *,
    uses_side_edges: bool,
) -> tuple[list[tuple[float, float]], BoundingBox]:
    if len(geometries) == 1:
        return geometries[0]

    if uses_side_edges:
        polygon = [
            geometries[0][0][0],
            geometries[0][0][1],
            geometries[-1][0][2],
            geometries[-1][0][3],
        ]
    else:
        polygon = [
            geometries[0][0][0],
            geometries[-1][0][1],
            geometries[-1][0][2],
            geometries[0][0][3],
        ]
    left = min(point[0] for point in polygon)
    top = min(point[1] for point in polygon)
    right = max(point[0] for point in polygon)
    bottom = max(point[1] for point in polygon)
    bbox = BoundingBox(left=left, top=top, right=right, bottom=bottom)
    return polygon, bbox


def _line_slice(
    polygon: list[tuple[float, float]],
    start: float,
    end: float,
) -> tuple[list[tuple[float, float]], BoundingBox]:
    def interpolate(
        first: tuple[float, float],
        second: tuple[float, float],
        position: float,
    ) -> tuple[float, float]:
        return (
            first[0] + (second[0] - first[0]) * position,
            first[1] + (second[1] - first[1]) * position,
        )

    if _line_uses_side_edges(polygon):
        word_polygon = [
            interpolate(polygon[0], polygon[3], start),
            interpolate(polygon[1], polygon[2], start),
            interpolate(polygon[1], polygon[2], end),
            interpolate(polygon[0], polygon[3], end),
        ]
    else:
        word_polygon = [
            interpolate(polygon[0], polygon[1], start),
            interpolate(polygon[0], polygon[1], end),
            interpolate(polygon[3], polygon[2], end),
            interpolate(polygon[3], polygon[2], start),
        ]

    return word_polygon, BoundingBox(
        left=min(point[0] for point in word_polygon),
        top=min(point[1] for point in word_polygon),
        right=max(point[0] for point in word_polygon),
        bottom=max(point[1] for point in word_polygon),
    )


def _projected_line_slice(
    line_polygon: list[tuple[float, float]],
    start: float,
    end: float,
    width: int,
    height: int,
    scale: float,
) -> tuple[list[tuple[float, float]], BoundingBox] | None:
    polygon, _bbox = _line_slice(line_polygon, start, end)
    return _polygon_geometry(
        polygon,
        width,
        height,
        scale=scale,
    )


def _proportional_word_geometry(
    source_polygon: list[tuple[float, float]],
    line_polygon: list[tuple[float, float]],
    start: float,
    end: float,
    width: int,
    height: int,
    scale: float,
) -> tuple[list[tuple[float, float]], BoundingBox]:
    geometry = _projected_line_slice(
        source_polygon,
        start,
        end,
        width,
        height,
        scale,
    )
    return geometry or _line_slice(line_polygon, start, end)


def _project_word_region(
    line_polygon: list[tuple[float, float]],
    value: Any,
    width: int,
    height: int,
    scale: float,
) -> tuple[list[tuple[float, float]], BoundingBox] | None:
    geometry = _polygon_geometry(
        _word_polygon(value),
        width,
        height,
        clip=False,
    )
    if geometry is None:
        return None
    _polygon, bbox = geometry

    if _word_regions_are_vertical(line_polygon):
        line_start = line_polygon[0][1]
        line_end = line_polygon[2][1]
        region_start = bbox.top
        region_end = bbox.bottom
    else:
        line_start = line_polygon[0][0]
        line_end = line_polygon[1][0]
        region_start = bbox.left
        region_end = bbox.right

    line_length = line_end - line_start
    if abs(line_length) <= 1e-6:
        return None
    start, end = sorted(
        (
            (region_start - line_start) / line_length,
            (region_end - line_start) / line_length,
        )
    )
    start = min(max(start, 0.0), 1.0)
    end = min(max(end, 0.0), 1.0)
    if end - start <= 1e-6:
        return None
    return _projected_line_slice(
        line_polygon,
        start,
        end,
        width,
        height,
        scale,
    )


def _fallback_words(
    text: str,
    source_polygon: list[tuple[float, float]],
    line_polygon: list[tuple[float, float]],
    line_bbox: BoundingBox,
    confidence: float | None,
    language: str,
    width: int,
    height: int,
    scale: float,
) -> list[OcrElement]:
    matches = list(re.finditer(r"\S+", text))
    if not matches:
        return [
            _fallback_word(
                text,
                line_polygon,
                line_bbox,
                confidence,
                language,
            )
        ]

    words = []
    for match in matches:
        start = match.start() / len(text)
        end = match.end() / len(text)
        geometry = _proportional_word_geometry(
            source_polygon,
            line_polygon,
            start,
            end,
            width,
            height,
            scale,
        )
        words.append(
            _fallback_word(
                match.group(),
                *geometry,
                confidence,
                language,
            )
        )
    return words


def _words_for_line(
    text: str,
    source_polygon: list[tuple[float, float]],
    line_polygon: list[tuple[float, float]],
    line_bbox: BoundingBox,
    confidence: float | None,
    language: str,
    word_texts: Any,
    word_regions: Any,
    width: int,
    height: int,
    scale: float,
) -> list[OcrElement]:
    try:
        if len(word_texts) != len(word_regions) or not word_texts:
            raise ValueError
        tokens = [str(token) for token in word_texts]
        if any(not token for token in tokens):
            raise ValueError
        if "".join("".join(tokens).split()) != "".join(text.split()):
            raise ValueError

        normalized_text = " ".join(text.split())
        if all(not any(character.isspace() for character in token) for token in tokens):
            if " ".join(tokens) == normalized_text:
                matches = list(re.finditer(r"\S+", text))
                if len(matches) != len(tokens):
                    raise ValueError
                words = []
                for token, region, match in zip(
                    tokens,
                    word_regions,
                    matches,
                    strict=True,
                ):
                    geometry = _project_word_region(
                        source_polygon,
                        region,
                        width,
                        height,
                        scale,
                    )
                    if geometry is None:
                        geometry = _proportional_word_geometry(
                            source_polygon,
                            line_polygon,
                            match.start() / len(text),
                            match.end() / len(text),
                            width,
                            height,
                            scale,
                        )
                    polygon, bbox = geometry
                    words.append(
                        _fallback_word(
                            token,
                            polygon,
                            bbox,
                            confidence,
                            language,
                        )
                    )
                return words

        grouped_words: list[
            tuple[
                str,
                list[tuple[list[tuple[float, float]], BoundingBox]] | None,
            ]
        ] = []
        current_text = ""
        current_geometries: list[tuple[list[tuple[float, float]], BoundingBox]] = []
        current_geometry_valid = True

        def finish_word() -> None:
            nonlocal current_geometry_valid, current_geometries, current_text
            if current_text:
                grouped_words.append(
                    (
                        current_text,
                        current_geometries if current_geometry_valid else None,
                    )
                )
            current_text = ""
            current_geometries = []
            current_geometry_valid = True

        for token, region in zip(tokens, word_regions, strict=True):
            if token[:1].isspace():
                finish_word()

            content = token.strip()
            if content:
                geometry = _project_word_region(
                    source_polygon,
                    region,
                    width,
                    height,
                    scale,
                )
                if geometry is None:
                    current_geometry_valid = False
                else:
                    current_geometries.append(geometry)
                current_text += content

            if token[-1:].isspace():
                finish_word()
        finish_word()

        if not grouped_words:
            raise ValueError
        if " ".join(word[0] for word in grouped_words) != " ".join(text.split()):
            raise ValueError
        matches = list(re.finditer(r"\S+", text))
        if len(matches) != len(grouped_words):
            raise ValueError

        words = []
        for (token, geometries), match in zip(
            grouped_words,
            matches,
            strict=True,
        ):
            if token != match.group():
                raise ValueError
            if geometries is None:
                polygon, bbox = _proportional_word_geometry(
                    source_polygon,
                    line_polygon,
                    match.start() / len(text),
                    match.end() / len(text),
                    width,
                    height,
                    scale,
                )
            else:
                polygon, bbox = _combined_word_geometry(
                    geometries,
                    uses_side_edges=_line_uses_side_edges(source_polygon),
                )
            words.append(
                _fallback_word(
                    token,
                    polygon,
                    bbox,
                    confidence,
                    language,
                )
            )
        return words
    except (TypeError, ValueError):
        return _fallback_words(
            text,
            source_polygon,
            line_polygon,
            line_bbox,
            confidence,
            language,
            width,
            height,
            scale,
        )


def _region_from_geometry(
    value: Any,
    width: int,
    height: int,
) -> _LayoutRegion | None:
    geometry = _polygon_geometry(
        _word_polygon(value),
        width,
        height,
    )
    if geometry is None:
        return None
    _polygon, bbox = geometry
    left = max(0, min(width, math.floor(bbox.left)))
    top = max(0, min(height, math.floor(bbox.top)))
    right = max(0, min(width, math.ceil(bbox.right)))
    bottom = max(0, min(height, math.ceil(bbox.bottom)))
    if right - left < 2 or bottom - top < 2:
        return None
    return _LayoutRegion(left, top, right, bottom)


def _result_text_region_sections(
    result: Any,
    width: int,
    height: int,
) -> list[list[_LayoutRegion]]:
    texts, _scores, polygons, _boxes = _parallel_line_data(result)
    word_data = _optional_word_data(result, len(texts))
    word_regions = word_data[1] if word_data is not None else [()] * len(texts)
    lines = []
    fallback_regions = []
    for polygon, line_regions in zip(polygons, word_regions, strict=True):
        line_region = _region_from_geometry(polygon, width, height)
        if line_region is None:
            continue
        fallback_regions.append(line_region)
        try:
            values = list(line_regions)
        except TypeError:
            values = []
        regions = []
        for value in values:
            region = _region_from_geometry(value, width, height)
            if region is not None:
                regions.append(region)
        lines.append((line_region, regions or [line_region]))
    if lines:
        sections: list[list[_LayoutRegion]] = [[]]
        for line_region, regions in sorted(
            lines,
            key=lambda item: (
                item[0].top,
                item[0].left,
                item[0].bottom,
                item[0].right,
            ),
        ):
            if (
                line_region.right - line_region.left
                >= width * _SPANNING_LINE_WIDTH_RATIO
            ):
                if sections[-1]:
                    sections.append([])
                continue
            sections[-1].extend(regions)
        if any(sections):
            return [section for section in sections if section]

    return [fallback_regions]


def _column_regions(
    content_regions: list[_LayoutRegion],
    width: int,
    height: int,
) -> list[_LayoutRegion]:
    if len(content_regions) < 4:
        return [_LayoutRegion(0, 0, width, height)]

    intervals = sorted((region.left, region.right) for region in content_regions)
    merged: list[list[float]] = []
    for left, right in intervals:
        if merged and left <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([left, right])

    minimum_gap = max(12, round(width * 0.04))
    minimum_span = width * 0.15
    candidates = []
    for first, second in zip(merged, merged[1:]):
        gap = second[0] - first[1]
        if gap < minimum_gap:
            continue
        split = (first[1] + second[0]) // 2
        left_regions = [
            region
            for region in content_regions
            if (region.left + region.right) / 2 < split
        ]
        right_regions = [
            region
            for region in content_regions
            if (region.left + region.right) / 2 >= split
        ]
        if len(left_regions) < 2 or len(right_regions) < 2:
            continue
        candidates.append((gap, split))

    if not candidates:
        return [_LayoutRegion(0, 0, width, height)]

    largest_gap = max(gap for gap, _split in candidates)
    separators = [split for gap, split in candidates if gap >= largest_gap * 0.7]

    boundaries = [0, *sorted(separators), width]
    columns = [
        _LayoutRegion(left, 0, right, height)
        for left, right in zip(boundaries, boundaries[1:])
        if right > left
    ]
    if len(columns) <= 1:
        return [_LayoutRegion(0, 0, width, height)]

    for column in columns:
        matches = [
            region
            for region in content_regions
            if column.left <= (region.left + region.right) / 2 < column.right
        ]
        if len(matches) < 2:
            return [_LayoutRegion(0, 0, width, height)]
        content_span = max(region.right for region in matches) - min(
            region.left for region in matches
        )
        if content_span < minimum_span:
            return [_LayoutRegion(0, 0, width, height)]
    return columns


def _line_column_index(
    line: OcrElement,
    columns: list[_LayoutRegion],
) -> int:
    if line.bbox is None:
        return 0
    center = (line.bbox.left + line.bbox.right) / 2
    for index, column in enumerate(columns):
        if column.left <= center < column.right:
            return index
    return min(
        range(len(columns)),
        key=lambda index: abs(
            center - (columns[index].left + columns[index].right) / 2
        ),
    )


def _line_spans_columns(
    line: OcrElement,
    columns: list[_LayoutRegion],
) -> bool:
    if line.bbox is None:
        return False
    for left_column, right_column in zip(columns, columns[1:]):
        boundary = left_column.right
        minimum_overlap = (
            min(
                left_column.right - left_column.left,
                right_column.right - right_column.left,
            )
            * 0.1
        )
        if (
            line.bbox.left <= boundary - minimum_overlap
            and line.bbox.right >= boundary + minimum_overlap
        ):
            return True
    return False


def _section_has_unambiguous_rtl_text(
    lines: list[OcrElement],
    columns: list[_LayoutRegion],
) -> bool:
    has_ltr = False
    has_rtl = False
    for line in lines:
        if line.bbox is None or _line_spans_columns(line, columns):
            continue
        for character in line.text:
            bidi_class = unicodedata.bidirectional(character)
            if bidi_class in {"R", "AL"}:
                has_rtl = True
            elif bidi_class == "L":
                has_ltr = True
            if has_ltr and has_rtl:
                return False
    return has_rtl


def _sort_lines(
    lines: list[OcrElement],
    columns: list[_LayoutRegion],
) -> list[OcrElement]:
    def position_key(line: OcrElement) -> tuple[float, float]:
        return (
            line.bbox.top if line.bbox is not None else math.inf,
            line.bbox.left if line.bbox is not None else math.inf,
        )

    rtl_columns = _section_has_unambiguous_rtl_text(lines, columns)

    def sort_key(line: OcrElement) -> tuple[float, float, float]:
        column_index = _line_column_index(line, columns)
        if rtl_columns:
            column_index = len(columns) - column_index - 1
        return (column_index, *position_key(line))

    spanning_lines = [line for line in lines if _line_spans_columns(line, columns)]

    spanning_lines.sort(key=position_key)
    if not spanning_lines:
        return sorted(lines, key=sort_key)

    spanning_ids = {id(line) for line in spanning_lines}
    remaining = [line for line in lines if id(line) not in spanning_ids]
    ordered = []
    for spanning_line in spanning_lines:
        before = [
            line
            for line in remaining
            if position_key(line)[0] < position_key(spanning_line)[0]
        ]
        ordered.extend(sorted(before, key=sort_key))
        before_ids = {id(line) for line in before}
        remaining = [line for line in remaining if id(line) not in before_ids]
        ordered.append(spanning_line)
    ordered.extend(sorted(remaining, key=sort_key))
    return ordered


def _sort_lines_by_sections(
    lines: list[OcrElement],
    sections: list[tuple[list[_LayoutRegion], list[_LayoutRegion]]],
    fallback_columns: list[_LayoutRegion],
) -> list[OcrElement]:
    bounds: list[tuple[float, float] | None] = []
    for regions, _columns in sections:
        if regions:
            bounds.append(
                (
                    min(region.top for region in regions),
                    max(region.bottom for region in regions),
                )
            )
        else:
            bounds.append(None)
    if not any(bound is not None for bound in bounds):
        return _sort_lines(lines, fallback_columns)

    section_lines: list[list[OcrElement]] = [[] for _section in sections]
    unassigned: list[tuple[int, OcrElement]] = []
    for line_index, line in enumerate(lines):
        if line.bbox is None:
            unassigned.append((line_index, line))
            continue
        center = (line.bbox.top + line.bbox.bottom) / 2
        candidates = []
        for section_index, bound in enumerate(bounds):
            if bound is None:
                continue
            top, bottom = bound
            overlap = min(line.bbox.bottom, bottom) - max(line.bbox.top, top)
            if overlap > 0 or top <= center <= bottom:
                candidates.append(
                    (
                        -max(0.0, overlap),
                        abs(center - (top + bottom) / 2),
                        section_index,
                    )
                )
        if candidates:
            section_lines[min(candidates)[2]].append(line)
        else:
            unassigned.append((line_index, line))

    events: list[tuple[tuple[float, float, int, int], list[OcrElement]]] = []
    source_indexes = {id(line): index for index, line in enumerate(lines)}
    for (_, columns), assigned in zip(sections, section_lines, strict=True):
        if not assigned:
            continue
        ordered = _sort_lines(assigned, columns)
        positions = [line.bbox for line in assigned if line.bbox is not None]
        top = min(position.top for position in positions)
        left = min(position.left for position in positions)
        first_index = min(source_indexes[id(line)] for line in assigned)
        events.append(((top, left, 1, first_index), ordered))

    for line_index, line in unassigned:
        top = line.bbox.top if line.bbox is not None else math.inf
        left = line.bbox.left if line.bbox is not None else math.inf
        events.append(((top, left, 0, line_index), [line]))

    return [line for _key, group in sorted(events) for line in group]


def _manifest_bbox(value: BoundingBox | _LayoutRegion) -> dict[str, float]:
    return {
        "left": float(value.left),
        "top": float(value.top),
        "right": float(value.right),
        "bottom": float(value.bottom),
    }


def _manifest_region(
    region: _LayoutRegion,
    scale: float,
) -> dict[str, float]:
    return {
        "left": float(region.left * scale),
        "top": float(region.top * scale),
        "right": float(region.right * scale),
        "bottom": float(region.bottom * scale),
    }


def _manifest_element(
    element: OcrElement,
    *,
    index: int,
    mcid: int | None = None,
) -> dict[str, Any]:
    baseline = (
        {
            "slope": float(element.baseline.slope),
            "intercept": float(element.baseline.intercept),
        }
        if element.baseline is not None
        else None
    )
    value: dict[str, Any] = {
        "ocr_class": str(element.ocr_class),
        "text": element.text,
        "confidence": (
            float(element.confidence) if element.confidence is not None else None
        ),
        "bbox": _manifest_bbox(element.bbox) if element.bbox is not None else None,
        "polygon": (
            [[float(x), float(y)] for x, y in element.poly]
            if element.poly is not None
            else None
        ),
        "language": element.language,
        "direction": element.direction,
        "baseline": baseline,
        "text_angle": (
            float(element.textangle) if element.textangle is not None else None
        ),
    }
    if mcid is None:
        value["index"] = index
    else:
        value["mcid"] = mcid
        value["words"] = [
            _manifest_element(word, index=word_index)
            for word_index, word in enumerate(
                word
                for word in element.children
                if word.ocr_class == OcrClass.WORD and word.text
            )
        ]
    return value


def _image_properties(input_file: Path) -> tuple[int, int, float]:
    try:
        with Image.open(input_file) as image:
            width, height = image.size
            dpi_value = image.info.get("dpi", (300.0, 300.0))
    except Exception as exc:
        raise OCRError(f"Could not inspect OCR page image {input_file}: {exc}") from exc

    if isinstance(dpi_value, tuple):
        dpi = float(dpi_value[0])
    else:
        dpi = float(dpi_value)
    if not math.isfinite(dpi) or dpi <= 0:
        dpi = 300.0
    else:
        dpi = float(round(dpi))
    return width, height, dpi


def _take_coordinate_scale(input_file: Path, raster_dpi: float) -> tuple[float, float]:
    key = input_file.resolve()
    with _coordinate_dpi_lock:
        coordinate_dpi = _coordinate_dpi_by_image.pop(key, raster_dpi)
    if not math.isfinite(coordinate_dpi) or coordinate_dpi <= 0:
        coordinate_dpi = raster_dpi
    return coordinate_dpi, coordinate_dpi / raster_dpi


def _language_metadata(options: OcrOptions) -> str:
    return "+".join(options.languages)


def _lines_from_result(
    result: Any,
    width: int,
    height: int,
    scale: float,
    language: str,
) -> list[OcrElement]:
    texts, scores, polygons, _boxes = _parallel_line_data(result)
    word_data = _optional_word_data(result, len(texts))
    lines = []
    for index in range(len(texts)):
        text = texts[index]
        if not isinstance(text, str):
            raise OCRError(
                f"PaddleOCR result field rec_texts[{index}] must be a string"
            )
        source_geometry = _polygon_geometry(
            polygons[index],
            width,
            height,
            clip=False,
        )
        geometry = _polygon_geometry(
            polygons[index],
            width,
            height,
            scale=scale,
        )
        if not text or source_geometry is None or geometry is None:
            continue

        source_polygon, _source_bbox = source_geometry
        polygon, bbox = geometry
        scaled_source_polygon = [(x * scale, y * scale) for x, y in source_polygon]
        textangle, baseline = _text_layer_geometry(
            scaled_source_polygon,
            polygon,
            text,
        )
        confidence = _confidence(scores[index])
        if word_data is None:
            words = _fallback_words(
                text,
                source_polygon,
                polygon,
                bbox,
                confidence,
                language,
                width,
                height,
                scale,
            )
        else:
            word_texts, word_regions = word_data
            words = _words_for_line(
                text,
                source_polygon,
                polygon,
                bbox,
                confidence,
                language,
                word_texts[index],
                word_regions[index],
                width,
                height,
                scale,
            )

        lines.append(
            OcrElement(
                ocr_class=OcrClass.LINE,
                bbox=bbox,
                poly=polygon,
                text=text,
                confidence=confidence,
                children=words,
                direction=_text_direction(text),
                language=language,
                baseline=baseline,
                textangle=textangle,
            )
        )
    return lines


class PaddleOcrEngine(OcrEngine):
    """OCRmyPDF engine backed by offline PP-OCRv6 Medium ONNX models."""

    @staticmethod
    def version() -> str:
        return version("paddleocr")

    @staticmethod
    def creator_tag(options: OcrOptions) -> str:
        return f"PaddleOCR {PaddleOcrEngine.version()} (PP-OCRv6 Medium)"

    def __str__(self) -> str:
        return f"PaddleOCR {self.version()} (PP-OCRv6 Medium)"

    @staticmethod
    def languages(options: OcrOptions) -> set[str]:
        return set(PADDLE_OCR_LANGUAGES)

    @staticmethod
    def get_orientation(
        input_file: Path,
        options: OcrOptions,
    ) -> OrientationConfidence:
        return OrientationConfidence(angle=0, confidence=0.0)

    @staticmethod
    def get_deskew(input_file: Path, options: OcrOptions) -> float:
        page_key = _page_cache_key(input_file)
        with _prediction_lock:
            _discard_stale_prediction_results()
            if page_key is not None:
                _pending_deskew_results.pop(page_key, None)

        width, height, _dpi = _image_properties(input_file)
        latin_only = _latin_only(options)
        result = _predict(input_file, options, latin_only=latin_only)
        _texts, _scores, polygons, _boxes = _parallel_line_data(result)
        minimum_length = max(20.0, min(width, height) * 0.05)
        angles = []
        for value in polygons:
            geometry = _polygon_geometry(value, width, height)
            if geometry is None:
                continue
            polygon, _bbox = geometry
            first, second = polygon[:2]
            edge_length = math.hypot(
                second[0] - first[0],
                second[1] - first[1],
            )
            angle = -_line_angle(polygon)
            if edge_length >= minimum_length and abs(angle) <= _MAX_DESKEW_ANGLE:
                angles.append(angle)
        correction = statistics.median(angles) if len(angles) >= 2 else 0.0
        if abs(correction) < _MIN_DESKEW_ANGLE:
            correction = 0.0
        model_pair = _model_pair_for_cache(options)
        if correction == 0.0 and page_key is not None and model_pair is not None:
            with _prediction_lock:
                _pending_deskew_results[page_key] = _CachedPrediction(
                    result=result,
                    model_pair=model_pair,
                    image_size=(width, height),
                    latin_only=latin_only,
                )
        return correction

    @staticmethod
    def supports_generate_ocr() -> bool:
        return True

    @staticmethod
    def generate_ocr(
        input_file: Path,
        options: OcrOptions,
        page_number: int = 0,
    ) -> tuple[OcrElement, str]:
        width, height, raster_dpi = _image_properties(input_file)
        coordinate_dpi, scale = _take_coordinate_scale(input_file, raster_dpi)
        language = _language_metadata(options)
        layout = bool(getattr(options.paddle, "layout", False))
        manifest_dir = getattr(options.paddle, "manifest_dir", None)
        level_a = manifest_dir is not None
        result = _predict(input_file, options, latin_only=_latin_only(options))
        lines = _lines_from_result(
            result,
            width,
            height,
            scale,
            language,
        )
        columns = [_LayoutRegion(0, 0, width, height)]
        sections: list[tuple[list[_LayoutRegion], list[_LayoutRegion]]] = []
        if layout or level_a:
            largest_section = 0
            for content_regions in _result_text_region_sections(
                result,
                width,
                height,
            ):
                candidate = _column_regions(content_regions, width, height)
                sections.append((content_regions, candidate))
                if len(candidate) > 1 and len(content_regions) > largest_section:
                    columns = candidate
                    largest_section = len(content_regions)
            scaled_columns = [
                _LayoutRegion(
                    column.left * scale,
                    column.top * scale,
                    column.right * scale,
                    column.bottom * scale,
                )
                for column in columns
            ]
            scaled_sections = [
                (
                    [
                        _LayoutRegion(
                            region.left * scale,
                            region.top * scale,
                            region.right * scale,
                            region.bottom * scale,
                        )
                        for region in content_regions
                    ],
                    [
                        _LayoutRegion(
                            column.left * scale,
                            column.top * scale,
                            column.right * scale,
                            column.bottom * scale,
                        )
                        for column in section_columns
                    ],
                )
                for content_regions, section_columns in sections
            ]
            lines = _sort_lines_by_sections(
                lines,
                scaled_sections,
                scaled_columns,
            )

        if level_a:
            if (
                isinstance(page_number, bool)
                or not isinstance(page_number, int)
                or page_number < 0
            ):
                raise OCRError(
                    "OCR manifest page number must be a non-negative integer"
                )
            for mcid, line in enumerate(lines):
                line._pdftopdfa_mcid = mcid

        page = OcrElement(
            ocr_class=OcrClass.PAGE,
            bbox=BoundingBox(
                left=0,
                top=0,
                right=width * scale,
                bottom=height * scale,
            ),
            children=lines,
            direction=_text_direction(" ".join(line.text for line in lines)),
            language=language,
            dpi=coordinate_dpi,
            page_number=page_number,
        )
        if level_a:
            page_manifest = {
                "schema_version": _OCR_MANIFEST_SCHEMA_VERSION,
                "type": _OCR_PAGE_MANIFEST_TYPE,
                "page_index": page_number,
                "raster": {
                    "width": width,
                    "height": height,
                    "dpi": raster_dpi,
                },
                "coordinates": {
                    "width": float(width * scale),
                    "height": float(height * scale),
                    "dpi": coordinate_dpi,
                    "scale_from_raster": scale,
                },
                "languages": list(options.languages),
                "layout": {
                    "reading_order_applied": True,
                    "sections": [
                        {
                            "regions": [
                                _manifest_region(region, scale) for region in regions
                            ],
                            "columns": [
                                _manifest_region(column, scale)
                                for column in section_columns
                            ],
                        }
                        for regions, section_columns in sections
                    ],
                    "selected_columns": [
                        _manifest_region(column, scale) for column in columns
                    ],
                },
                "lines": [
                    _manifest_element(line, index=mcid, mcid=mcid)
                    for mcid, line in enumerate(lines)
                ],
            }
            _validate_ocr_page_manifest(
                page_manifest,
                f"page {page_number}",
            )
            try:
                _write_json_atomic(
                    Path(manifest_dir) / f"page-{page_number:06d}.json",
                    page_manifest,
                )
            except (OSError, TypeError, ValueError) as exc:
                raise OCRError(
                    f"Could not write OCR manifest page {page_number}: {exc}"
                ) from exc
        return page, "\n".join(line.text for line in lines)

    @staticmethod
    def generate_hocr(
        input_file: Path,
        output_hocr: Path,
        output_text: Path,
        options: OcrOptions,
    ) -> None:
        raise NotImplementedError("PaddleOCR uses OCRmyPDF's direct OcrElement API")

    @staticmethod
    def generate_pdf(
        input_file: Path,
        output_pdf: Path,
        output_text: Path,
        options: OcrOptions,
    ) -> None:
        raise NotImplementedError("PaddleOCR requires the fpdf2 renderer")


def _release_model_cache() -> None:
    """Close and clear cached PaddleOCR state."""
    global _cached_execution_provider, _cached_fingerprint, _cached_model, _cached_pair
    with _prediction_lock, _model_lock:
        if _cached_model is not None:
            close = getattr(_cached_model, "close", None)
            if callable(close):
                close()
        _cached_model = None
        _cached_pair = None
        _cached_fingerprint = None
        _cached_execution_provider = None
        _pending_deskew_results.clear()
        _prediction_result_by_image.clear()
    with _coordinate_dpi_lock:
        _coordinate_dpi_by_image.clear()


@ocrmypdf.hookimpl(tryfirst=True)
def initialize(plugin_manager: pluggy.PluginManager) -> None:
    """Block OCRmyPDF's built-in Tesseract plugin before dependency checks."""
    plugin_manager.set_blocked(_TESSERACT_PLUGIN)


@ocrmypdf.hookimpl
def register_options() -> dict[str, type[BaseModel]]:
    """Register private model paths and OCRmyPDF's compatibility namespace."""
    return {
        "paddle": _PaddleOptions,
        "tesseract": _TesseractCompatibilityOptions,
    }


@ocrmypdf.hookimpl
def add_options(parser: Any) -> None:
    """Add hidden API-only arguments that carry model paths to worker options."""
    parser.add_argument(
        "--paddle-detection-model-dir",
        type=Path,
        help=SUPPRESS,
    )
    parser.add_argument(
        "--paddle-recognition-model-dir",
        type=Path,
        help=SUPPRESS,
    )
    parser.add_argument(
        "--paddle-execution-provider",
        default="cpu",
        help=SUPPRESS,
    )
    parser.add_argument(
        "--paddle-layout",
        action="store_true",
        help=SUPPRESS,
    )
    parser.add_argument(
        "--paddle-manifest-dir",
        type=Path,
        help=SUPPRESS,
    )
    parser.add_argument(
        "--paddle-mask-all-text",
        action="store_true",
        help=SUPPRESS,
    )


def _physical_page_dimensions(input_file: Path, pageno: int) -> tuple[float, float]:
    """Return MediaBox dimensions in physical PDF points."""
    with pikepdf.open(input_file) as pdf:
        page = pdf.pages[pageno - 1]
        media_box = [float(value) for value in page.mediabox]
        user_unit = float(page.obj.get("/UserUnit", 1.0))
    return (
        (media_box[2] - media_box[0]) * user_unit,
        (media_box[3] - media_box[1]) * user_unit,
    )


@ocrmypdf.hookimpl(tryfirst=True)
def rasterize_pdf_page(
    input_file: Path,
    output_file: Path,
    raster_device: str,
    raster_dpi: Resolution,
    pageno: int,
    page_dpi: Resolution | None,
    rotation: int | None,
    filter_vector: bool,
    stop_on_soft_error: bool,
    options: OcrOptions | None,
    use_cropbox: bool,
) -> Path | None:
    """Cap native DPI inflation before the OCR page raster is allocated."""
    if (
        options is None
        or options.rasterizer != "pypdfium"
        or options.ocr_engine != "paddle"
    ):
        return None

    requested_dpi = max(float(raster_dpi.x), float(raster_dpi.y))
    capped_dpi = float(options.oversample)
    if requested_dpi > capped_dpi > 0:
        dimensions = _physical_page_dimensions(input_file, pageno)
        requested_pixels = _ocr_raster_pixel_count(dimensions, requested_dpi)
        if requested_pixels > _OCR_MAX_PAGE_RASTER_PIXELS:
            capped_pixels = _ocr_raster_pixel_count(dimensions, capped_dpi)
            if capped_pixels > _OCR_MAX_PAGE_RASTER_PIXELS:
                raise OCRError(
                    f"OCR page {pageno} would require {capped_pixels:,} pixels "
                    f"at {capped_dpi:g} dpi; the safety limit is "
                    f"{_OCR_MAX_PAGE_RASTER_PIXELS:,} pixels"
                )
            scale = capped_dpi / requested_dpi
            raster_dpi = Resolution(capped_dpi, capped_dpi)
            if page_dpi is not None:
                page_dpi = Resolution(
                    float(page_dpi.x) * scale,
                    float(page_dpi.y) * scale,
                )

    return pypdfium_rasterizer.rasterize_pdf_page(
        input_file=input_file,
        output_file=output_file,
        raster_device=raster_device,
        raster_dpi=raster_dpi,
        pageno=pageno,
        page_dpi=page_dpi,
        rotation=rotation,
        filter_vector=filter_vector,
        stop_on_soft_error=stop_on_soft_error,
        options=options,
        use_cropbox=use_cropbox,
    )


@functools.cache
def _symbolic_standard_widths(basefont: str) -> dict[int, float]:
    """Return the code-keyed built-in widths of Symbol or ZapfDingbats.

    Both fonts select glyphs through their own built-in encodings, which
    pdfminer's ``EncodingDB`` lacks. pdfminer keys its Symbol metrics by the
    Unicode value of each glyph name and its ZapfDingbats metrics by the number
    in each ``aN`` glyph name, so the ``a32`` entry hides the space width.
    """
    metrics = FONT_METRICS[basefont][1]
    if basefont == "Symbol":
        encoding, metric_key = SYMBOL_ENCODING, name2unicode
    else:
        encoding = ZAPFDINGBATS_ENCODING

        def metric_key(glyph_name: str) -> str:
            return chr(int(glyph_name.removeprefix("a")))

    widths: dict[int, float] = {}
    for code, glyph_name in encoding.items():
        if glyph_name == "space":
            widths[code] = _SYMBOLIC_STANDARD_SPACE_WIDTHS[basefont]
            continue
        try:
            width = metrics.get(metric_key(glyph_name))
        except (KeyError, ValueError):
            continue
        if width is not None:
            widths[code] = float(width)
    return widths


def _explicit_widths(spec: Mapping[str, object]) -> dict[int, float]:
    """Return the /Widths advances that PDFium uses instead of built-in ones."""
    first_char = resolve1(spec.get("FirstChar", 0))
    widths = resolve1(spec.get("Widths"))
    if not isinstance(first_char, int) or not isinstance(widths, list):
        return {}
    explicit: dict[int, float] = {}
    for code, width in enumerate(widths, start=first_char):
        width = resolve1(width)
        if 0 <= code <= 255 and isinstance(width, int | float):
            explicit[code] = float(width)
    return explicit


def _pdfium_encoding_name(spec: Mapping[str, object]) -> str:
    """Return the encoding PDFium renders a font without /Encoding through.

    PDFium uses StandardEncoding for the non-symbolic standard Type1 fonts and
    for TrueType fonts flagged non-symbolic. For other TrueType fonts it maps
    codes through its substitute font's own tables, which no encoding matches;
    those keep pdfminer's WinAnsiEncoding default.
    """
    if literal_name(resolve1(spec.get("Subtype"))) != "TrueType":
        return "StandardEncoding"
    descriptor = resolve1(spec.get("FontDescriptor"))
    flags = resolve1(descriptor.get("Flags")) if isinstance(descriptor, dict) else None
    if isinstance(flags, int) and flags & _NONSYMBOLIC_FONT_FLAG:
        return "StandardEncoding"
    return "WinAnsiEncoding"


class _StandardFontResourceManager(PDFResourceManager):
    """Give text masking the glyph widths that OCRmyPDF's pdfminer patch drops.

    On import, OCRmyPDF replaces ``PDFSimpleFont.__init__`` process-wide so that
    simple fonts with neither /Encoding nor /ToUnicode map no character codes.
    pdfminer takes the widths of the standard 14 fonts and of its Arial,
    CourierNew and TimesNewRoman aliases from built-in tables keyed by
    character, ignoring /Widths. Without a character map those glyphs get zero
    width, form no text box, and OCRmyPDF never blanks them. This private
    manager gives exactly those fonts the advances PDFium renders with and
    records them; the process-wide patch and OCRmyPDF's own analysis stay
    untouched.
    """

    def __init__(self) -> None:
        super().__init__(caching=True)
        # Maps each font's id to the font and the advances PDFium uses instead
        # of the built-in widths. Holding the fonts keeps their ids unique
        # while the page is analyzed.
        self.repaired_fonts: dict[int, tuple[PDFFont, dict[int, float]]] = {}

    def get_font(self, objid: object, spec: Mapping[str, object]) -> PDFFont:
        font = super().get_font(objid, spec)
        basefont = getattr(font, "basefont", None)
        if (
            isinstance(font, PDFSimpleFont)
            and not font.cid2unicode
            and not font.unicode_map
            and "Encoding" not in spec
            and basefont in FONT_METRICS
        ):
            # char_width tries integer codes before characters. New dicts keep
            # pdfminer's shared metrics table unchanged.
            advances: dict[int, float] = {}
            encoding_name = None
            if basefont in _SYMBOLIC_STANDARD_SPACE_WIDTHS:
                font.widths = font.widths | _symbolic_standard_widths(basefont)
            else:
                encoding_name = _pdfium_encoding_name(spec)
                font.cid2unicode = EncodingDB.get_encoding(encoding_name)
            if encoding_name == "StandardEncoding":
                # PDFium draws a code StandardEncoding leaves undefined with the
                # glyph of the same Latin-1 code point, advanced by the space.
                encoding = font.cid2unicode
                undefined = [code for code in range(256) if code not in encoding]
                space_width = font.widths.get(" ")
                font.widths = font.widths | {
                    code: font.widths[chr(code)]
                    for code in undefined
                    if chr(code) in font.widths
                }
                if space_width is not None:
                    advances = dict.fromkeys(undefined, space_width * font.hscale)
            advances |= {
                code: width * font.hscale
                for code, width in _explicit_widths(spec).items()
            }
            self.repaired_fonts[id(font)] = (font, advances)
        return font


class _RepairedGlyphDevice(PDFTextDevice):
    """Collect page-space boxes of glyphs drawn with repaired standard fonts."""

    def __init__(self, rsrcmgr: _StandardFontResourceManager) -> None:
        super().__init__(rsrcmgr)
        self._repaired_fonts = rsrcmgr.repaired_fonts
        self._render_mode = 0
        self.glyphs: list[tuple[_TextArea, bool]] = []

    def render_string(
        self,
        textstate: PDFTextState,
        seq: PDFTextSeq,
        ncs: PDFColorSpace,
        graphicstate: PDFGraphicState,
    ) -> None:
        self._render_mode = textstate.render
        super().render_string(textstate, seq, ncs, graphicstate)

    def render_char(
        self,
        matrix: Matrix,
        font: PDFFont,
        fontsize: float,
        scaling: float,
        rise: float,
        cid: int,
        ncs: PDFColorSpace,
        graphicstate: PDFGraphicState,
    ) -> float:
        glyph_width = font.char_width(cid)
        repaired = self._repaired_fonts.get(id(font))
        advance = repaired[1].get(cid, glyph_width) if repaired else glyph_width
        # Same glyph geometry as pdfminer's PDFLayoutAnalyzer.render_char.
        # PDFium advances these glyphs by /Widths but draws each one at its
        # built-in width, so the box spans the wider of the two.
        glyph = LTChar(
            matrix,
            font,
            fontsize,
            scaling,
            rise,
            "",
            max(glyph_width, advance),
            font.char_disp(cid),
            ncs,
            graphicstate,
        )
        if repaired is not None:
            # OCRmyPDF treats every render mode except 3 as visible text.
            self.glyphs.append((glyph.bbox, self._render_mode != 3))
        return advance * fontsize * scaling


def _may_need_font_repair(font: object) -> bool:
    """Return whether pdfminer could treat a font as an unencoded standard font.

    This is a superset of the fonts ``_StandardFontResourceManager`` repairs.
    """
    if not isinstance(font, pikepdf.Dictionary):
        return False
    subtype = font.get("/Subtype")
    base_font = font.get("/BaseFont")
    return (
        subtype not in _NON_REPAIRABLE_FONT_SUBTYPES
        and "/Encoding" not in font
        and "/ToUnicode" not in font
        and isinstance(base_font, pikepdf.Name)
        and str(base_font).removeprefix("/") in FONT_METRICS
    )


def _inherited_page_attribute(page: pikepdf.Object, key: str) -> object:
    """Return a page attribute, inherited from the page tree if needed."""
    node: object = page
    seen: set[tuple[int, int]] = set()
    while isinstance(node, pikepdf.Dictionary):
        if key in node:
            return node[key]
        if node.is_indirect:
            if node.objgen in seen:
                break
            seen.add(node.objgen)
        node = node.get("/Parent")
    return None


def _page_may_need_font_repair(page: pikepdf.Object) -> bool:
    """Return whether a page or its Form XObjects use a font needing repair."""
    pending = [_inherited_page_attribute(page, "/Resources")]
    seen: set[tuple[int, int]] = set()
    while pending:
        resources = pending.pop()
        if not isinstance(resources, pikepdf.Dictionary):
            continue
        fonts = resources.get("/Font")
        if isinstance(fonts, pikepdf.Dictionary) and any(
            _may_need_font_repair(font) for font in fonts.values()
        ):
            return True
        xobjects = resources.get("/XObject")
        if not isinstance(xobjects, pikepdf.Dictionary):
            continue
        for xobject in xobjects.values():
            if not isinstance(xobject, pikepdf.Stream) or xobject.objgen in seen:
                continue
            seen.add(xobject.objgen)
            if xobject.get("/Subtype") == pikepdf.Name.Form:
                pending.append(xobject.get("/Resources"))
    return False


def _pdfminer_page(document: PDFDocument, objid: int) -> PDFPage | None:
    """Return a page by object number without walking the page tree."""
    attrs = resolve1(document.getobj(objid))
    if not isinstance(attrs, dict) or attrs.get("Type") is not LITERAL_PAGE:
        return None
    attrs = dict(attrs)
    node = attrs
    visited = {objid}
    while (parent := node.get("Parent")) is not None:
        if isinstance(parent, PDFObjRef):
            if parent.objid in visited:
                break
            visited.add(parent.objid)
        node = resolve1(parent)
        if not isinstance(node, dict):
            break
        for key in PDFPage.INHERITABLE_ATTRS:
            if key in node:
                attrs.setdefault(key, node[key])
    return PDFPage(document, objid, attrs, None)


def _repaired_font_glyphs(page: PageContext) -> list[tuple[_TextArea, bool]]:
    """Return boxes and visibility of glyphs missing from OCRmyPDF's text areas.

    The boxes use pdfminer's page frame, like ``PageInfo.get_textareas``.
    """
    page_index = int(page.pageinfo.pageno)
    rsrcmgr = _StandardFontResourceManager()
    device = _RepairedGlyphDevice(rsrcmgr)
    try:
        # A pikepdf check keeps pdfminer off pages without affected fonts, and
        # the object number spares a page tree walk per page.
        with pikepdf.open(page.origin) as pdf:
            if page_index >= len(pdf.pages):
                raise OCRError(f"OCR page {page_index + 1} is missing for text masking")
            page_object = pdf.pages[page_index].obj
            if not _page_may_need_font_repair(page_object):
                return []
            objid = page_object.objgen[0]
        with Path(page.origin).open("rb") as file:
            document = PDFDocument(PDFParser(file))
            pdf_page = _pdfminer_page(document, objid) if objid else None
            if pdf_page is None:
                pages = PDFPage.create_pages(document)
                pdf_page = next(itertools.islice(pages, page_index, None), None)
            if pdf_page is None:
                raise OCRError(f"OCR page {page_index + 1} is missing for text masking")
            PDFPageInterpreter(rsrcmgr, device).process_page(pdf_page)
    except OCRError:
        raise
    except Exception as exc:
        raise OCRError(
            f"Could not locate existing text on OCR page {page_index + 1}: {exc}"
        ) from exc
    return device.glyphs


def _text_areas(areas: Iterable[Iterable[object]] | None) -> list[_TextArea]:
    boxes = []
    for area in areas or ():
        x0, y0, x1, y1 = (float(value) for value in area)
        boxes.append((x0, y0, x1, y1))
    return boxes


def _ocrmypdf_mode(page: PageContext) -> str:
    # ProcessingMode is a StrEnum, so its values compare equal to plain strings.
    return str(getattr(getattr(page, "options", None), "mode", "") or "")


def _ocrmypdf_masked_areas(page: PageContext) -> list[_TextArea]:
    """Return the text areas OCRmyPDF blanked before ``filter_ocr_image`` ran.

    This mirrors ``create_ocr_image`` in OCRmyPDF 17.8.1.
    """
    mode = _ocrmypdf_mode(page)
    if mode == "force":
        return []
    visible = True if mode == "redo" else None
    return _text_areas(page.pageinfo.get_textareas(visible=visible, corrupt=None))


def _page_raster_scale(
    page: PageContext,
    image: Image.Image,
) -> tuple[float, float, float, float]:
    """Return raster pixels per PDF unit and the page size in pdfminer's frame.

    pdfminer reports text areas relative to the MediaBox origin with /Rotate
    applied, which is the frame of OCRmyPDF's MediaBox raster. Redo and
    supplementary runs disable orientation correction and deskew, so only
    scaling and the y-axis flip remain. The scale comes from the raster size:
    the raster ignores /UserUnit, but the DPI that OCRmyPDF records on it can
    include /UserUnit.
    """
    try:
        x_min, y_min, x_max, y_max = (float(value) for value in page.pageinfo.mediabox)
        rotation = int(page.pageinfo.rotation) % 360
    except (TypeError, ValueError) as exc:
        raise OCRError("OCR page has no MediaBox for text masking") from exc
    page_width, page_height = x_max - x_min, y_max - y_min
    if rotation in (90, 270):
        page_width, page_height = page_height, page_width
    if not all(math.isfinite(size) and size > 0 for size in (page_width, page_height)):
        raise OCRError("OCR page has an invalid MediaBox for text masking")
    return (
        image.width / page_width,
        image.height / page_height,
        page_width,
        page_height,
    )


def _ocrmypdf_mask_is_misplaced(
    image: Image.Image,
    scale: tuple[float, float, float, float],
) -> bool:
    """Return whether OCRmyPDF's DPI-based blanks missed the real text position.

    OCRmyPDF scales text areas by the DPI recorded on the raster. That DPI
    includes /UserUnit when the page DPI exceeds the rendering DPI, so its
    blanks can land on scanned content instead of on the existing text.
    """
    scale_x, scale_y, page_width, page_height = scale
    try:
        dpi_x, dpi_y = (float(value) for value in image.info["dpi"])
    except (KeyError, TypeError, ValueError) as exc:
        raise OCRError("OCR image has no usable DPI for text masking") from exc
    return (
        abs(dpi_x / 72.0 - scale_x) * page_width > _TEXT_MASK_TOLERANCE_PIXELS
        or abs(dpi_y / 72.0 - scale_y) * page_height > _TEXT_MASK_TOLERANCE_PIXELS
    )


def _blank_like_ocrmypdf(
    image: Image.Image,
    areas: list[_TextArea],
    dpi: tuple[float, float],
) -> None:
    """Replay the text blanking of ``create_ocr_image`` in OCRmyPDF 17.8.1."""
    draw = ImageDraw.ImageDraw(image)
    xyscale = tuple(float(coord) / 72.0 for coord in dpi)
    for bbox in areas:
        draw.rectangle(
            (
                bbox[0] * xyscale[0],
                image.height - bbox[3] * xyscale[1],
                bbox[2] * xyscale[0],
                image.height - bbox[1] * xyscale[1],
            ),
            fill="white",
        )


def _same_pixels(first: Image.Image, second: Image.Image) -> bool:
    if first.size != second.size or first.mode != second.mode:
        return False
    for top in range(0, first.height, _PIXEL_COMPARISON_ROWS):
        box = (0, top, first.width, min(first.height, top + _PIXEL_COMPARISON_ROWS))
        if first.crop(box).tobytes() != second.crop(box).tobytes():
            return False
    return True


def _restore_unmasked_raster(
    page: PageContext,
    image: Image.Image,
    masked_areas: list[_TextArea],
) -> None:
    """Undo OCRmyPDF's text blanks by copying back the unmasked page raster.

    OCRmyPDF opens the OCR image from this raster and blanks text areas in
    memory; redo runs use no preprocessing that would change it otherwise.
    The raster is used only if replaying OCRmyPDF's blanks on it reproduces
    the OCR image exactly, so an unexpected pipeline fails instead of
    recognizing a page with blanked scan content.
    """
    raster_path = page.get_path(_OCRMYPDF_PAGE_RASTER)
    try:
        with Image.open(raster_path) as raster:
            raster.load()
            unmasked = raster.copy()
    except OSError as exc:
        raise OCRError(
            f"Could not read the OCR page raster for text masking: {exc}"
        ) from exc
    replay = unmasked.copy()
    _blank_like_ocrmypdf(replay, masked_areas, image.info["dpi"])
    if not _same_pixels(replay, image):
        raise OCRError(
            "Cannot correct OCR text masking: the OCR image does not match its "
            "page raster"
        )
    image.paste(unmasked)


def _blank_text_areas(
    image: Image.Image,
    areas: list[_TextArea],
    scale: tuple[float, float, float, float],
) -> None:
    scale_x, scale_y, _page_width, _page_height = scale
    draw = ImageDraw.Draw(image)
    for x0, y0, x1, y1 in areas:
        draw.rectangle(
            (
                x0 * scale_x,
                image.height - y1 * scale_y,
                x1 * scale_x,
                image.height - y0 * scale_y,
            ),
            fill="white",
        )


def _mask_existing_text(
    page: PageContext,
    image: Image.Image,
    *,
    include_invisible: bool,
) -> None:
    """Blank existing text areas in the OCR image, in place.

    Redo runs must not recognize text that the page already contains, but
    OCRmyPDF's own blanking misses two cases. Its pdfminer patch removes the
    widths of standard fonts without /Encoding, so their text is not blanked
    at all, and its DPI-based scale misplaces the blanks on some /UserUnit
    pages. This function undoes misplaced OCRmyPDF blanks and then blanks the
    visible text areas, plus the glyphs of the affected standard fonts, at
    their real raster position. Supplementary runs also blank invisible text
    so that existing text layers are not recognized twice.
    """
    scale = _page_raster_scale(page, image)
    masked_areas = _ocrmypdf_masked_areas(page)
    areas = _text_areas(
        page.pageinfo.get_textareas(
            visible=None if include_invisible else True,
            corrupt=None,
        )
    )
    areas.extend(
        box
        for box, visible in _repaired_font_glyphs(page)
        if visible or include_invisible
    )
    if masked_areas and _ocrmypdf_mask_is_misplaced(image, scale):
        _restore_unmasked_raster(page, image, masked_areas)
    _blank_text_areas(image, areas, scale)


@ocrmypdf.hookimpl
def filter_ocr_image(page: PageContext, image: Image.Image) -> None:
    """Record OCRmyPDF's coordinate DPI and complete existing-text masking."""
    paddle_options = getattr(getattr(page, "options", None), "paddle", None)
    mask_all_text = bool(getattr(paddle_options, "mask_all_text", False))
    if mask_all_text or _ocrmypdf_mode(page) == "redo":
        _mask_existing_text(page, image, include_invisible=mask_all_text)

    coordinate_dpi = float(page.pageinfo.dpi.to_scalar())
    if not math.isfinite(coordinate_dpi) or coordinate_dpi <= 0:
        image_dpi = image.info.get("dpi", (600.0, 600.0))
        if isinstance(image_dpi, tuple):
            raster_dpi = float(image_dpi[0])
        else:
            raster_dpi = float(image_dpi)
        if not math.isfinite(raster_dpi) or raster_dpi <= 0:
            raster_dpi = 600.0
        coordinate_dpi = float(round(raster_dpi))
        # OCRmyPDF 17.8.1 reports zero DPI for vector-only pages and has no
        # public setter, but its fpdf2 grafter requires a positive PageInfo DPI.
        page.pageinfo._dpi = Resolution(coordinate_dpi, coordinate_dpi)

    key = page.get_path("ocr.png").resolve()
    with _prediction_lock:
        _discard_stale_prediction_results()
        _prediction_result_by_image.pop(key, None)
        page_key = _page_cache_key(key)
        pending = (
            _pending_deskew_results.pop(page_key, None)
            if page_key is not None
            else None
        )
        options = getattr(page, "options", None)
        expected_page = getattr(page, "pageno", None)
        page_number_matches = page_key is not None and (
            expected_page is None
            or isinstance(expected_page, int)
            and page_key[1] == expected_page + 1
        )
        if (
            pending is not None
            and options is not None
            and bool(getattr(options, "deskew", False))
            and not bool(getattr(options, "clean", False))
            and not bool(getattr(options, "remove_background", False))
            and pending.model_pair == _model_pair_for_cache(options)
            and pending.image_size == image.size
            and page_number_matches
            and not _ocr_image_masks_text(page)
        ):
            _prediction_result_by_image[key] = pending
    with _coordinate_dpi_lock:
        _coordinate_dpi_by_image[key] = coordinate_dpi


@ocrmypdf.hookimpl(tryfirst=True)
def get_ocr_engine(options: OcrOptions | None) -> PaddleOcrEngine | None:
    """Select PaddleOCR only when OCRmyPDF requests the paddle engine."""
    if options is not None and options.ocr_engine != "paddle":
        return None
    return PaddleOcrEngine()
