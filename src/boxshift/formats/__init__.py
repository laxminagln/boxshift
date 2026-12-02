from .coco import read_coco, write_coco
from .cvat import read_cvat, write_cvat
from .parquet import read_parquet, write_parquet
from .voc import read_voc, write_voc
from .yolo import read_yolo, write_yolo

READERS = {
    "coco": read_coco,
    "yolo": read_yolo,
    "voc": read_voc,
    "cvat": read_cvat,
    "parquet": read_parquet,
}

WRITERS = {
    "coco": write_coco,
    "yolo": write_yolo,
    "voc": write_voc,
    "cvat": write_cvat,
    "parquet": write_parquet,
}