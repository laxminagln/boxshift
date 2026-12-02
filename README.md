# BoxShift

**Zero-dependency, streaming computer vision annotation converter, dataset auditor, and visualizer.**

Convert between **COCO JSON**, **YOLO `.txt`**, **Pascal VOC XML**, **CVAT XML**, and **Apache Parquet** using a single CLI or Python API—with instant 24-bit ANSI terminal previews and a built-in local browser inspector.

[![PyPI version](https://img.shields.io/pypi/v/boxshift.svg)](https://pypi.org/project/boxshift/)
[![Python versions](https://img.shields.io/pypi/pyversions/boxshift.svg)](https://pypi.org/project/boxshift/)
[![Dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](https://pypi.org/project/boxshift/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

---

## Why BoxShift?

* **Zero Required Dependencies:** Runs purely on the Python 3.9+ standard library. Installs in milliseconds with zero version conflicts.
* **Streaming Architecture:** Processes datasets via Python iterators (`DatasetStream`), keeping memory usage flat even on hundreds of thousands of images.
* **Hub-and-Spoke Canonical IR:** Normalizes all bounding boxes and polygons into a single validated intermediate representation (`[x_min, y_min, width, height]` in `[0.0, 1.0]`), preventing coordinate drift across conversions.
* **Terminal & Browser Inspection:** Preview bounding boxes directly over SSH/tmux with Unicode half-blocks (`▀`), or spin up a local web gallery with class filtering—no OpenCV, Node.js, or X11 forwarding required.

---

## Installation

```bash
pip install boxshift
```

Or run directly without installing via `uvx` / `pipx`:

```bash
uvx boxshift --help
```

### Optional Extras

BoxShift works out of the box with zero dependencies, including reading image dimensions directly from PNG, JPEG, WebP, BMP, and GIF binary headers. Install optional extras if you need full pixel rendering in the terminal or Parquet export:

```bash
pip install "boxshift[image]"    # Renders actual image pixels under boxes in `boxshift view` (Pillow)
pip install "boxshift[parquet]"  # Adds Apache Parquet read/write support (PyArrow)
pip install "boxshift[all]"      # Installs both Pillow and PyArrow
```

---

## Supported Formats

| Format | Read | Write | Notes |
| :--- | :---: | :---: | :--- |
| **COCO JSON** | ✅ | ✅ | Bounding boxes & polygon segmentations |
| **YOLO `.txt`** | ✅ | ✅ | Boxes, segmentation polygons, auto-reads/writes `classes.txt` & `data.yaml` |
| **Pascal VOC XML** | ✅ | ✅ | Standard `<annotation>` per-image XML files |
| **CVAT XML** | ✅ | ✅ | CVAT for Images 1.1 `<annotations>` XML |
| **Apache Parquet** | ✅ | ✅ | Requires `boxshift[parquet]` |

---

## CLI Quickstart

### 1. Convert Between Any Supported Formats
Input format is auto-detected from files or directories (or specify explicitly with `--from`):

```bash
# COCO JSON -> YOLO directory (creates labels/, classes.txt, data.yaml)
boxshift convert annotations.json ./yolo_dataset --to yolo

# YOLO directory -> Pascal VOC XML
boxshift convert ./yolo_dataset ./voc_xmls --to voc

# Pascal VOC -> CVAT XML
boxshift convert ./voc_xmls ./cvat_export.xml --to cvat

# CVAT XML -> Parquet
boxshift convert ./cvat_export.xml ./dataset.parquet --to parquet
```

### 2. Preview Annotations Directly in Your Terminal
Inspect bounding boxes over SSH or in any truecolor terminal without launching a GUI:

```bash
boxshift view ./yolo_dataset --index 0
```

![Terminal Preview](assets/terminal-preview.png)

### 3. Launch the Local Browser Inspector
Browse images, filter by class, and inspect normalized coordinates in a zero-dependency local web UI:

```bash
boxshift serve ./yolo_dataset --port 8765
```

![Web Inspector](assets/web-inspector.png)

### 4. Audit Dataset Health Before Training
Catch out-of-bounds boxes, missing image files, and severe class skew in one command:

```bash
boxshift doctor ./yolo_dataset
```

Example output:
```text
Images scanned : 1240
Total boxes    : 4812
Missing images : 0
Invalid boxes  : 0
Class breakdown:
  - car: 3104
  - person: 1708
```

---

## Python API

Use `load()` and `convert()` directly in your data preparation or training scripts:

```python
import boxshift

# One-line conversion
boxshift.convert("instances_val2017.json", "./yolo_out", to="yolo")

# Stream records without loading the entire dataset into memory
stream = boxshift.load("./yolo_out")
print("Classes:", stream.classes)

for record in stream.records:
    for ann in record.annotations:
        if not ann.bbox.is_valid():
            print(f"Out-of-bounds box in {record.file_name}: {ann.bbox}")
```

---

## Ecosystem

Building end-to-end computer vision pipelines? Check out **[VisiMac](https://pypi.org/project/visimac/)** for high-performance deep learning dataset preparation and vision workflows.

---

## License

MIT License. See [LICENSE](LICENSE) for details.