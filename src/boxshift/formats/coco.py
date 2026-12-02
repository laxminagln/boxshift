from __future__ import annotations
import json
from collections import defaultdict
from pathlib import Path
from ..ir import Annotation, BBox, DatasetStream, ImageRecord


def read_coco(source: Path, images_dir: Path | None = None) -> DatasetStream:
    json_path = source if source.is_file() else next(source.glob("*.json"))
    data = json.loads(json_path.read_text(encoding="utf-8"))

    classes: dict[int, str] = {}
    cat_id_to_idx: dict[int, int] = {}
    for idx, cat in enumerate(sorted(data.get("categories", []), key=lambda c: c["id"])):
        classes[idx] = cat["name"]
        cat_id_to_idx[cat["id"]] = idx

    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for ann in data.get("annotations", []):
        anns_by_img[ann["image_id"]].append(ann)

    img_root = images_dir or (json_path.parent / "images" if (json_path.parent / "images").is_dir() else json_path.parent)

    def _iter_records():
        for img in data.get("images", []):
            w, h = int(img["width"]), int(img["height"])
            fname = img["file_name"]
            candidate = img_root / fname
            record_anns: list[Annotation] = []

            for a in anns_by_img.get(img["id"], []):
                if "bbox" not in a or len(a["bbox"]) != 4:
                    continue
                bx, by, bw, bh = map(float, a["bbox"])
                c_idx = cat_id_to_idx.get(a["category_id"], 0)
                c_name = classes.get(c_idx, str(a["category_id"]))

                poly = None
                seg = a.get("segmentation")
                if isinstance(seg, list) and seg and isinstance(seg[0], list):
                    pts = seg[0]
                    poly = [(pts[i] / w, pts[i + 1] / h) for i in range(0, len(pts) - 1, 2)]

                record_anns.append(
                    Annotation(
                        class_id=c_idx,
                        class_name=c_name,
                        bbox=BBox.from_xywh_abs(bx, by, bw, bh, w, h),
                        confidence=a.get("score"),
                        polygon=poly,
                    )
                )

            yield ImageRecord(
                file_name=fname,
                width=w,
                height=h,
                annotations=record_anns,
                image_path=candidate if candidate.exists() else None,
            )

    return DatasetStream(records=_iter_records(), classes=classes)


def write_coco(stream: DatasetStream, output: Path) -> Path:
    out_file = output if output.suffix.lower() == ".json" else output / "annotations.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)

    categories = [{"id": cid + 1, "name": name, "supercategory": "object"} for cid, name in sorted(stream.classes.items())]
    images_out = []
    annotations_out = []
    ann_id = 1

    for img_id, rec in enumerate(stream.records, start=1):
        images_out.append({
            "id": img_id,
            "file_name": rec.file_name,
            "width": rec.width,
            "height": rec.height,
        })
        for ann in rec.annotations:
            x, y, w, h = ann.bbox.to_xywh_abs(rec.width, rec.height)
            entry = {
                "id": ann_id,
                "image_id": img_id,
                "category_id": ann.class_id + 1,
                "bbox": [round(x, 3), round(y, 3), round(w, 3), round(h, 3)],
                "area": round(w * h, 3),
                "iscrowd": 0,
            }
            if ann.polygon:
                flat = []
                for px, py in ann.polygon:
                    flat.extend([round(px * rec.width, 2), round(py * rec.height, 2)])
                entry["segmentation"] = [flat]
            annotations_out.append(entry)
            ann_id += 1

    payload = {"images": images_out, "annotations": annotations_out, "categories": categories}
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_file