from __future__ import annotations
import xml.etree.ElementTree as ET
from pathlib import Path
from ..ir import Annotation, BBox, DatasetStream, ImageRecord


def read_cvat(source: Path, images_dir: Path | None = None) -> DatasetStream:
    xml_path = source if source.is_file() else next(source.glob("*.xml"))
    root = ET.parse(xml_path).getroot()
    img_root = images_dir or xml_path.parent

    classes: dict[int, str] = {}
    name_to_id: dict[str, int] = {}
    for idx, lbl in enumerate(root.findall(".//meta//labels/label")):
        name = (lbl.findtext("name") or f"class_{idx}").strip()
        classes[idx] = name
        name_to_id[name] = idx

    def _iter_records():
        for img_el in root.findall("image"):
            fname = img_el.attrib["name"]
            w = int(float(img_el.attrib["width"]))
            h = int(float(img_el.attrib["height"]))
            anns: list[Annotation] = []

            for box in img_el.findall("box"):
                cname = box.attrib.get("label", "object")
                if cname not in name_to_id:
                    cid = len(name_to_id)
                    name_to_id[cname] = cid
                    classes[cid] = cname
                cid = name_to_id[cname]
                x1, y1 = float(box.attrib["xtl"]), float(box.attrib["ytl"])
                x2, y2 = float(box.attrib["xbr"]), float(box.attrib["ybr"])
                anns.append(Annotation(class_id=cid, class_name=cname, bbox=BBox.from_xyxy_abs(x1, y1, x2, y2, w, h)))

            cand = img_root / fname
            yield ImageRecord(file_name=fname, width=w, height=h, annotations=anns, image_path=cand if cand.exists() else None)

    return DatasetStream(records=_iter_records(), classes=classes)


def write_cvat(stream: DatasetStream, output: Path) -> Path:
    out_xml = output if output.suffix.lower() == ".xml" else output / "annotations.xml"
    out_xml.parent.mkdir(parents=True, exist_ok=True)

    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    labels_el = ET.SubElement(task, "labels")
    for _, name in sorted(stream.classes.items()):
        lbl = ET.SubElement(labels_el, "label")
        ET.SubElement(lbl, "name").text = name

    for idx, rec in enumerate(stream.records):
        img_el = ET.SubElement(root, "image", id=str(idx), name=rec.file_name, width=str(rec.width), height=str(rec.height))
        for ann in rec.annotations:
            x1, y1, x2, y2 = ann.bbox.to_xyxy_abs(rec.width, rec.height)
            ET.SubElement(
                img_el,
                "box",
                label=ann.class_name,
                occluded="0",
                xtl=f"{x1:.2f}",
                ytl=f"{y1:.2f}",
                xbr=f"{x2:.2f}",
                ybr=f"{y2:.2f}",
            )

    ET.indent(root, space="  ")
    ET.ElementTree(root).write(out_xml, encoding="utf-8", xml_declaration=True)
    return out_xml