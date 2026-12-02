from __future__ import annotations
import re
from pathlib import Path
from ..detect import get_image_size
from ..ir import Annotation, BBox, DatasetStream, ImageRecord

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def _parse_classes(root: Path) -> dict[int, str]:
    classes_txt = root / "classes.txt"
    if classes_txt.exists():
        lines = [ln.strip() for ln in classes_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return {i: name for i, name in enumerate(lines)}

    for yaml_name in ("data.yaml", "dataset.yaml"):
        ypath = root / yaml_name
        if ypath.exists():
            text = ypath.read_text(encoding="utf-8")
            m = re.search(r"names:\s*\[([^\]]+)\]", text)
            if m:
                items = [x.strip().strip("'\"") for x in m.group(1).split(",")]
                return {i: name for i, name in enumerate(items) if name}
            block = re.findall(r"^\s*(\d+)\s*:\s*['\"]?([^'\"\n]+)['\"]?", text, re.MULTILINE)
            if block:
                return {int(k): v.strip() for k, v in block}
    return {}


def read_yolo(source: Path, images_dir: Path | None = None) -> DatasetStream:
    labels_dir = source / "labels" if (source / "labels").is_dir() else source
    img_dir = images_dir or (source / "images" if (source / "images").is_dir() else source)
    classes = _parse_classes(source)

    txt_files = sorted(labels_dir.glob("*.txt")) if labels_dir.is_dir() else [source]
    txt_files = [f for f in txt_files if f.name != "classes.txt"]

    def _iter_records():
        for txt in txt_files:
            img_path = None
            for ext in IMAGE_EXTS:
                cand = img_dir / f"{txt.stem}{ext}"
                if cand.exists():
                    img_path = cand
                    break

            w, h = get_image_size(img_path) if img_path else (1000, 1000)
            fname = img_path.name if img_path else f"{txt.stem}.jpg"
            anns: list[Annotation] = []

            for line in txt.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cid = int(parts[0])
                cname = classes.setdefault(cid, f"class_{cid}")
                vals = list(map(float, parts[1:]))

                if len(vals) == 4 or len(vals) == 5:
                    bbox = BBox.from_yolo(vals[0], vals[1], vals[2], vals[3])
                    conf = vals[4] if len(vals) == 5 else None
                    anns.append(Annotation(class_id=cid, class_name=cname, bbox=bbox, confidence=conf))
                elif len(vals) >= 6 and len(vals) % 2 == 0:
                    # YOLO segmentation polygon
                    pts = [(vals[i], vals[i + 1]) for i in range(0, len(vals), 2)]
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    bbox = BBox(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
                    anns.append(Annotation(class_id=cid, class_name=cname, bbox=bbox, polygon=pts))

            yield ImageRecord(file_name=fname, width=w, height=h, annotations=anns, image_path=img_path)

    return DatasetStream(records=_iter_records(), classes=classes)


def write_yolo(stream: DatasetStream, output: Path) -> Path:
    labels_out = output / "labels"
    labels_out.mkdir(parents=True, exist_ok=True)

    for rec in stream.records:
        stem = Path(rec.file_name).stem
        lines = []
        for ann in rec.annotations:
            xc, yc, w, h = ann.bbox.to_yolo()
            lines.append(f"{ann.class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")
        (labels_out / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

    ordered = [stream.classes[i] for i in sorted(stream.classes)]
    (output / "classes.txt").write_text("\n".join(ordered) + "\n", encoding="utf-8")
    yaml_lines = [f"nc: {len(ordered)}", "names:"] + [f"  {i}: {name}" for i, name in sorted(stream.classes.items())]
    (output / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    return output