from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
from . import convert, load
from .formats import READERS, WRITERS
from .viz.terminal import render_terminal_preview
from .viz.web import serve_gallery


def main() -> None:
    parser = argparse.ArgumentParser(prog="boxshift", description="Universal vision annotation converter & visualizer")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # convert
    p_conv = sub.add_parser("convert", help="Convert annotations between formats")
    p_conv.add_argument("source", type=Path, help="Input file or directory")
    p_conv.add_argument("output", type=Path, help="Output file or directory")
    p_conv.add_argument("--to", required=True, choices=list(WRITERS), help="Target format")
    p_conv.add_argument("--from", dest="src_fmt", choices=list(READERS), default=None, help="Force input format")
    p_conv.add_argument("--images", type=Path, default=None, help="Optional images directory")

    # view (terminal)
    p_view = sub.add_parser("view", help="Preview annotations directly in the terminal")
    p_view.add_argument("source", type=Path, help="Input annotation file or directory")
    p_view.add_argument("--index", type=int, default=0, help="Record index to preview (default: 0)")
    p_view.add_argument("--width", type=int, default=None, help="Max character width")
    p_view.add_argument("--images", type=Path, default=None, help="Optional images directory")

    # serve (web UI)
    p_srv = sub.add_parser("serve", help="Launch local browser annotation inspector")
    p_srv.add_argument("source", type=Path, help="Input annotation file or directory")
    p_srv.add_argument("--port", type=int, default=8765, help="Local server port")
    p_srv.add_argument("--images", type=Path, default=None, help="Optional images directory")
    p_srv.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")

    # doctor (audit)
    p_doc = sub.add_parser("doctor", help="Audit dataset for out-of-bounds boxes, missing images, and class skew")
    p_doc.add_argument("source", type=Path, help="Input annotation file or directory")
    p_doc.add_argument("--images", type=Path, default=None, help="Optional images directory")

    args = parser.parse_args()

    if args.cmd == "convert":
        out = convert(args.source, args.output, to=args.to, src_fmt=args.src_fmt, images_dir=args.images)
        print(f"Converted {args.source} -> {out} ({args.to})")

    elif args.cmd == "view":
        stream = load(args.source, images_dir=args.images)
        for idx, rec in enumerate(stream.records):
            if idx == args.index:
                print(render_terminal_preview(rec, max_width=args.width))
                return
        print(f"Index {args.index} out of range.")

    elif args.cmd == "serve":
        stream = load(args.source, images_dir=args.images)
        serve_gallery(stream, port=args.port, open_browser=not args.no_browser)

    elif args.cmd == "doctor":
        stream = load(args.source, images_dir=args.images)
        total_imgs = 0
        total_boxes = 0
        invalid_boxes = 0
        missing_imgs = 0
        class_counts: Counter[str] = Counter()

        for rec in stream.records:
            total_imgs += 1
            if not rec.image_path or not rec.image_path.exists():
                missing_imgs += 1
            for ann in rec.annotations:
                total_boxes += 1
                class_counts[ann.class_name] += 1
                if not ann.bbox.is_valid():
                    invalid_boxes += 1

        print(f"Images scanned : {total_imgs}")
        print(f"Total boxes    : {total_boxes}")
        print(f"Missing images : {missing_imgs}")
        print(f"Invalid boxes  : {invalid_boxes}")
        print("Class breakdown:")
        for cname, cnt in class_counts.most_common():
            print(f"  - {cname}: {cnt}")