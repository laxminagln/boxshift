from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator


@dataclass(slots=True)
class BBox:
    """Normalized top-left bounding box in [0.0, 1.0]."""
    x_min: float
    y_min: float
    width: float
    height: float

    @classmethod
    def from_xyxy_abs(cls, x1: float, y1: float, x2: float, y2: float, img_w: int, img_h: int) -> BBox:
        return cls(
            x_min=x1 / img_w,
            y_min=y1 / img_h,
            width=(x2 - x1) / img_w,
            height=(y2 - y1) / img_h,
        )

    @classmethod
    def from_xywh_abs(cls, x: float, y: float, w: float, h: float, img_w: int, img_h: int) -> BBox:
        return cls(x_min=x / img_w, y_min=y / img_h, width=w / img_w, height=h / img_h)

    @classmethod
    def from_yolo(cls, xc: float, yc: float, w: float, h: float) -> BBox:
        return cls(x_min=xc - (w / 2.0), y_min=yc - (h / 2.0), width=w, height=h)

    def to_xyxy_abs(self, img_w: int, img_h: int) -> tuple[float, float, float, float]:
        x1 = self.x_min * img_w
        y1 = self.y_min * img_h
        x2 = (self.x_min + self.width) * img_w
        y2 = (self.y_min + self.height) * img_h
        return (x1, y1, x2, y2)

    def to_xywh_abs(self, img_w: int, img_h: int) -> tuple[float, float, float, float]:
        return (self.x_min * img_w, self.y_min * img_h, self.width * img_w, self.height * img_h)

    def to_yolo(self) -> tuple[float, float, float, float]:
        xc = self.x_min + (self.width / 2.0)
        yc = self.y_min + (self.height / 2.0)
        return (xc, yc, self.width, self.height)

    def is_valid(self, tol: float = 1e-4) -> bool:
        return (
            self.width > 0
            and self.height > 0
            and self.x_min >= -tol
            and self.y_min >= -tol
            and (self.x_min + self.width) <= 1.0 + tol
            and (self.y_min + self.height) <= 1.0 + tol
        )


@dataclass(slots=True)
class Annotation:
    class_id: int
    class_name: str
    bbox: BBox
    confidence: float | None = None
    polygon: list[tuple[float, float]] | None = None  # Normalized (x, y) pairs


@dataclass(slots=True)
class ImageRecord:
    file_name: str
    width: int
    height: int
    annotations: list[Annotation] = field(default_factory=list)
    image_path: Path | None = None


@dataclass
class DatasetStream:
    """Streaming dataset wrapper."""
    records: Iterator[ImageRecord]
    classes: dict[int, str]