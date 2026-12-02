from __future__ import annotations
import xml.etree.ElementTree as ET
from pathlib import Path
from ..ir import Annotation, BBox, DatasetStream, ImageRecord


def read_voc(source: Path, images_dir: Path | None = None) -> DatasetStream:
    xml_files = [source] if source.is_file() else sorted(source.glob("*.xml"))
    img_root = images_dir or (source.parent if source.is_file() else source)
    classes: dict[int, str] = {}
    name_to_id: dict[str, int] = {}

    def _iter_records():
        for xf in xml_files:
            root = ET.parse(xf).getroot()
            fname = root.findtext("filename") or f"{xf.stem}.jpg"
            size_el = root.find("size")
            w = int(float(size_el.findtext("width", "1000"))) if size_el is not None else 1000
            h = int(float(size_el.findtext("height", "1000"))) if size_el is not None else 1000

            anns: list[Annotation] = []
            for obj in root.findall("object"):
                cname = (obj.findtext("name") or "object").strip()
                if cname not in name_to_id:
                    cid = len(name_to_id)
                    name_to_id[cname] = cid
                    classes[cid] = cname
                cid = name_to_id[cname]

                box = obj.find("bndbox")
                if box is None:
                    continue
                x1 = float(box.findtext("xmin", "0"))
                y1 = float(box.findtext("ymin", "0"))
                x2 = float(box.findtext("xmax", "0"))
                y2 = float(box.findtext("ymax", "0"))
                anns.append(Annotation(class_id=cid, class_name=cname, bbox=BBox.from_xyxy_abs(x1, y1, x2, y2, w, h)))

            cand = img_root / fname
            yield ImageRecord(file_name=fname, width=w, height=h, annotations=anns, image_path=cand if cand.exists() else None)

    return DatasetStream(records=_iter_records(), classes=classes)


def write_voc(stream: DatasetStream, output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    for rec in stream.records:
        ann_el = ET.Element("annotation")
        ET.SubElement(ann_el, "filename").text = rec.file_name
        size_el = ET.SubElement(ann_el, "size")
        ET.SubElement(size_el, "width").text = str(rec.width)
        ET.SubElement(size_el, "height").text = str(rec.height)
        ET.SubElement(size_el, "depth").text = "3"

        for ann in rec.annotations:
            obj_el = ET.SubElement(ann_el, "object")
            ET.SubElement(obj_el, "name").text = ann.class_name
            ET.SubElement(obj_el, "difficult").text = "0"
            x1, y1, x2, y2 = ann.bbox.to_xyxy_abs(rec.width, rec.height)
            box_el = ET.SubElement(obj_el, "bndbox")
            ET.SubElement(box_el, "xmin").text = f"{x1:.2f}"
            ET.SubElement(box_el, "ymin").text = f"{y1:.2f}"
            ET.SubElement(box_el, "xmax").text = f"{x2:.2f}"
            ET.SubElement(box_el, "ymax").text = f"{y2:.2f}"

        ET.indent(ann_el, space="  ")
        out_xml = output / f"{Path(rec.file_name).stem}.xml"
        ET.ElementTree(ann_el).write(out_xml, encoding="utf-8", xml_declaration=True)
    return output