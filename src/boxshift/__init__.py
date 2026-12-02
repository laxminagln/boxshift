from __future__ import annotations
from pathlib import Path
from .detect import detect_format
from .formats import READERS, WRITERS
from .ir import Annotation, BBox, DatasetStream, ImageRecord

__all__ = ["load", "convert", "DatasetStream", "ImageRecord", "Annotation", "BBox"]


def load(source: str | Path, fmt: str | None = None, images_dir: str | Path | None = None) -> DatasetStream:
    src_path = Path(source)
    detected = fmt or detect_format(src_path)
    if detected not in READERS:
        raise ValueError(f"Unsupported input format: {detected}")
    img_path = Path(images_dir) if images_dir else None
    return READERS[detected](src_path, img_path)


def convert(
    source: str | Path,
    output: str | Path,
    to: str,
    src_fmt: str | None = None,
    images_dir: str | Path | None = None,
) -> Path:
    if to not in WRITERS:
        raise ValueError(f"Unsupported target format: {to}. Choose from: {list(WRITERS)}")
    stream = load(source, fmt=src_fmt, images_dir=images_dir)
    return WRITERS[to](stream, Path(output))