from __future__ import annotations
from collections import defaultdict
from pathlib import Path
from ..ir import Annotation, BBox, DatasetStream, ImageRecord


def _require_pyarrow():
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        return pa, pq
    except ImportError as exc:
        raise RuntimeError(
            "Parquet support requires optional dependency 'pyarrow'. Install with: pip install boxshift[parquet]"
        ) from exc


def read_parquet(source: Path, images_dir: Path | None = None) -> DatasetStream:
    _, pq = _require_pyarrow()
    pq_file = source if source.is_file() else next(source.glob("*.parquet"))
    table = pq.read_table(pq_file)
    rows = table.to_pylist()

    grouped: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        grouped[r["file_name"]].append(r)

    classes: dict[int, str] = {}
    img_root = images_dir or pq_file.parent

    def _iter_records():
        for fname, items in grouped.items():
            w = int(items[0]["width"])
            h = int(items[0]["height"])
            anns: list[Annotation] = []
            for r in items:
                if r.get("class_id") is None:
                    continue
                cid = int(r["class_id"])
                cname = str(r.get("class_name") or f"class_{cid}")
                classes[cid] = cname
                bbox = BBox(float(r["x_min"]), float(r["y_min"]), float(r["bbox_width"]), float(r["bbox_height"]))
                anns.append(Annotation(class_id=cid, class_name=cname, bbox=bbox, confidence=r.get("confidence")))
            cand = img_root / fname
            yield ImageRecord(file_name=fname, width=w, height=h, annotations=anns, image_path=cand if cand.exists() else None)

    return DatasetStream(records=_iter_records(), classes=classes)


def write_parquet(stream: DatasetStream, output: Path) -> Path:
    pa, pq = _require_pyarrow()
    out_file = output if output.suffix.lower() == ".parquet" else output / "annotations.parquet"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for rec in stream.records:
        if not rec.annotations:
            rows.append({
                "file_name": rec.file_name,
                "width": rec.width,
                "height": rec.height,
                "class_id": None,
                "class_name": None,
                "x_min": None,
                "y_min": None,
                "bbox_width": None,
                "bbox_height": None,
                "confidence": None,
            })
        for ann in rec.annotations:
            rows.append({
                "file_name": rec.file_name,
                "width": rec.width,
                "height": rec.height,
                "class_id": ann.class_id,
                "class_name": ann.class_name,
                "x_min": ann.bbox.x_min,
                "y_min": ann.bbox.y_min,
                "bbox_width": ann.bbox.width,
                "bbox_height": ann.bbox.height,
                "confidence": ann.confidence,
            })

    table = pa.Table.from_pylist(rows)
    pq.write_table(table, out_file)
    return out_file