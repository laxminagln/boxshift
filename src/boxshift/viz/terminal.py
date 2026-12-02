from __future__ import annotations
import shutil
from ..ir import ImageRecord

PALETTE = [
    (255, 89, 94),
    (25, 130, 196),
    (138, 201, 38),
    (255, 202, 58),
    (106, 76, 147),
    (255, 146, 76),
    (0, 187, 249),
]


def render_terminal_preview(record: ImageRecord, max_width: int | None = None) -> str:
    term_cols = shutil.get_terminal_size((80, 24)).columns
    grid_w = min(max_width or (term_cols - 2), 120)
    aspect = record.height / max(record.width, 1)
    # Half-blocks give 2 vertical pixels per character row; terminal chars are ~2:1 tall
    grid_h = max(12, int(grid_w * aspect))
    if grid_h % 2 != 0:
        grid_h += 1

    # Build RGB pixel buffer (grid_h x grid_w)
    pixels: list[list[tuple[int, int, int]]] = []
    loaded_pil = False
    if record.image_path and record.image_path.exists():
        try:
            from PIL import Image
            with Image.open(record.image_path) as im:
                im = im.convert("RGB").resize((grid_w, grid_h))
                raw = list(im.getdata())
                pixels = [raw[y * grid_w : (y + 1) * grid_w] for y in range(grid_h)]
                loaded_pil = True
        except ImportError:
            pass

    if not loaded_pil:
        pixels = [
            [(34, 38, 46) if ((x // 4 + y // 4) % 2 == 0) else (26, 29, 36) for x in range(grid_w)]
            for y in range(grid_h)
        ]

    # Rasterize bounding box outlines onto pixel grid
    for ann in record.annotations:
        color = PALETTE[ann.class_id % len(PALETTE)]
        x1 = max(0, min(grid_w - 1, int(round(ann.bbox.x_min * (grid_w - 1)))))
        y1 = max(0, min(grid_h - 1, int(round(ann.bbox.y_min * (grid_h - 1)))))
        x2 = max(0, min(grid_w - 1, int(round((ann.bbox.x_min + ann.bbox.width) * (grid_w - 1)))))
        y2 = max(0, min(grid_h - 1, int(round((ann.bbox.y_min + ann.bbox.height) * (grid_h - 1)))))

        for x in range(x1, x2 + 1):
            pixels[y1][x] = color
            pixels[y2][x] = color
        for y in range(y1, y2 + 1):
            pixels[y][x1] = color
            pixels[y][x2] = color

    # Encode 2 rows per terminal line using Unicode upper half-block '▀'
    lines = [f"\033[1m{record.file_name}\033[0m ({record.width}x{record.height}) | {len(record.annotations)} boxes"]
    for y in range(0, grid_h, 2):
        row_chars = []
        for x in range(grid_w):
            r1, g1, b1 = pixels[y][x]
            r2, g2, b2 = pixels[y + 1][x]
            row_chars.append(f"\033[38;2;{r1};{g1};{b1}m\033[48;2;{r2};{g2};{b2}m▀")
        lines.append("".join(row_chars) + "\033[0m")

    # Legend
    legend_parts = []
    seen: dict[int, str] = {}
    for ann in record.annotations:
        seen[ann.class_id] = ann.class_name
    for cid, cname in sorted(seen.items()):
        r, g, b = PALETTE[cid % len(PALETTE)]
        legend_parts.append(f"\033[38;2;{r};{g};{b}m■\033[0m {cname} ({cid})")
    if legend_parts:
        lines.append("  ".join(legend_parts))

    return "\n".join(lines)