from __future__ import annotations
import struct
from pathlib import Path


def get_image_size(path: Path) -> tuple[int, int]:
    """Read (width, height) from PNG, JPEG, GIF, BMP, or WebP headers using stdlib only."""
    with path.open("rb") as f:
        head = f.read(32)
        if len(head) < 24:
            raise ValueError(f"File too small to be a valid image: {path}")

        # PNG
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = struct.unpack(">II", head[16:24])
            return int(w), int(h)

        # GIF
        if head[:6] in (b"GIF87a", b"GIF89a"):
            w, h = struct.unpack("<HH", head[6:10])
            return int(w), int(h)

        # BMP
        if head[:2] == b"BM":
            w, h = struct.unpack("<ii", head[18:26])
            return abs(int(w)), abs(int(h))

        # WebP
        if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
            chunk = head[12:16]
            if chunk == b"VP8X":
                w = 1 + int.from_bytes(head[24:27], "little")
                h = 1 + int.from_bytes(head[27:30], "little")
                return w, h
            if chunk == b"VP8 ":
                w, h = struct.unpack("<HH", head[26:30])
                return int(w & 0x3FFF), int(h & 0x3FFF)

        # JPEG
        if head[:2] == b"\xff\xd8":
            f.seek(2)
            while True:
                marker_bytes = f.read(2)
                if len(marker_bytes) < 2:
                    break
                while marker_bytes[0] == 0xFF and marker_bytes[1] == 0xFF:
                    marker_bytes = b"\xff" + f.read(1)
                marker = marker_bytes[1]
                if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB):
                    f.read(3)  # length + precision
                    h, w = struct.unpack(">HH", f.read(4))
                    return int(w), int(h)
                if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                    continue
                seg_len_bytes = f.read(2)
                if len(seg_len_bytes) < 2:
                    break
                seg_len = struct.unpack(">H", seg_len_bytes)[0]
                f.seek(seg_len - 2, 1)

    raise ValueError(f"Unsupported or unreadable image header: {path}")


def detect_format(source: Path) -> str:
    """Infer dataset format ('coco', 'yolo', 'voc', 'cvat', 'parquet')."""
    if source.is_file():
        suffix = source.suffix.lower()
        if suffix == ".json":
            return "coco"
        if suffix == ".parquet":
            return "parquet"
        if suffix == ".xml":
            snippet = source.read_text(encoding="utf-8", errors="ignore")[:500]
            return "cvat" if "<annotations" in snippet else "voc"
        if suffix == ".txt":
            return "yolo"

    if source.is_dir():
        if any(source.glob("*.xml")):
            sample = next(source.glob("*.xml")).read_text(encoding="utf-8", errors="ignore")[:500]
            return "cvat" if "<annotations" in sample else "voc"
        if any(source.glob("*.txt")) or (source / "labels").is_dir():
            return "yolo"
        if any(source.glob("*.json")):
            return "coco"
        if any(source.glob("*.parquet")):
            return "parquet"

    raise ValueError(f"Could not auto-detect annotation format for: {source}")