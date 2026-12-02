from __future__ import annotations
import json
import mimetypes
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from ..ir import DatasetStream

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>BoxShift Inspector</title>
<style>
  body { margin: 0; font-family: system-ui, sans-serif; background: #111318; color: #e6e8ee; display: flex; height: 100vh; }
  aside { width: 280px; border-right: 1px solid #262a34; padding: 16px; display: flex; flex-direction: column; gap: 12px; overflow-y: auto; }
  main { flex: 1; display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 20px; position: relative; }
  canvas { max-width: 100%; max-height: 82vh; border: 1px solid #2e3440; border-radius: 6px; background: #1a1d24; }
  button, select { background: #1e222b; color: #e6e8ee; border: 1px solid #323846; padding: 8px 12px; border-radius: 6px; cursor: pointer; }
  button:hover { background: #292f3d; }
  .nav { display: flex; gap: 8px; align-items: center; margin-top: 12px; }
  .badge { font-size: 12px; padding: 3px 8px; border-radius: 999px; background: #232834; }
  .ann-item { font-size: 13px; padding: 6px 8px; border-radius: 4px; background: #181b22; border-left: 3px solid #3b82f6; }
</style>
</head>
<body>
<aside>
  <h2 style="margin:0;font-size:18px;">BoxShift Inspector</h2>
  <div id="stats" class="badge">Loading...</div>
  <label style="font-size:13px;">Filter Class:
    <select id="classFilter" style="width:100%;margin-top:4px;"><option value="all">All Classes</option></select>
  </label>
  <div id="annList" style="display:flex;flex-direction:column;gap:6px;"></div>
</aside>
<main>
  <canvas id="canvas"></canvas>
  <div class="nav">
    <button id="prevBtn">← Prev</button>
    <span id="counter">0 / 0</span>
    <button id="nextBtn">Next →</button>
  </div>
</main>
<script>
const COLORS = ["#ff595e","#1982c4","#8ac926","#ffca3a","#6a4c93","#ff924c","#00bbf9"];
let records = [], idx = 0;
const canvas = document.getElementById("canvas"), ctx = canvas.getContext("2d");

async function init() {
  const res = await fetch("/api/records");
  const data = await res.json();
  records = data.records;
  document.getElementById("stats").textContent = `${records.length} images`;
  const sel = document.getElementById("classFilter");
  Object.entries(data.classes).forEach(([id, name]) => {
    const opt = document.createElement("option");
    opt.value = id; opt.textContent = `${name} (${id})`;
    sel.appendChild(opt);
  });
  sel.onchange = () => render();
  render();
}

function render() {
  if (!records.length) return;
  const rec = records[idx];
  const filter = document.getElementById("classFilter").value;
  document.getElementById("counter").textContent = `${idx + 1} / ${records.length} — ${rec.file_name}`;

  const anns = rec.annotations.filter(a => filter === "all" || String(a.class_id) === filter);
  const list = document.getElementById("annList");
  list.innerHTML = anns.map(a =>
    `<div class="ann-item" style="border-color:${COLORS[a.class_id % COLORS.length]}">
      <strong>${a.class_name}</strong><br/>
      <span style="color:#9aa3b2">x:${a.bbox[0].toFixed(3)} y:${a.bbox[1].toFixed(3)} w:${a.bbox[2].toFixed(3)} h:${a.bbox[3].toFixed(3)}</span>
    </div>`
  ).join("");

  const drawBoxes = () => {
    anns.forEach(a => {
      const col = COLORS[a.class_id % COLORS.length];
      const [nx, ny, nw, nh] = a.bbox;
      const x = nx * canvas.width, y = ny * canvas.height, w = nw * canvas.width, h = nh * canvas.height;
      ctx.strokeStyle = col; ctx.lineWidth = Math.max(2, canvas.width / 400);
      ctx.strokeRect(x, y, w, h);
      ctx.fillStyle = col;
      ctx.font = `bold ${Math.max(12, Math.round(canvas.width / 55))}px system-ui`;
      const pad = 4, tw = ctx.measureText(a.class_name).width;
      ctx.fillRect(x, Math.max(0, y - 20), tw + pad * 2, 20);
      ctx.fillStyle = "#111";
      ctx.fillText(a.class_name, x + pad, Math.max(14, y - 5));
    });
  };

  if (rec.has_image) {
    const img = new Image();
    img.onload = () => { canvas.width = img.width; canvas.height = img.height; ctx.drawImage(img, 0, 0); drawBoxes(); };
    img.src = `/api/image?i=${idx}`;
  } else {
    canvas.width = rec.width; canvas.height = rec.height;
    ctx.fillStyle = "#1d212b"; ctx.fillRect(0, 0, canvas.width, canvas.height);
    drawBoxes();
  }
}

document.getElementById("prevBtn").onclick = () => { idx = (idx - 1 + records.length) % records.length; render(); };
document.getElementById("nextBtn").onclick = () => { idx = (idx + 1) % records.length; render(); };
window.addEventListener("keydown", e => {
  if (e.key === "ArrowRight") document.getElementById("nextBtn").click();
  if (e.key === "ArrowLeft") document.getElementById("prevBtn").click();
});
init();
</script>
</body>
</html>
"""


def serve_gallery(stream: DatasetStream, port: int = 8765, open_browser: bool = True) -> None:
    records_list = list(stream.records)
    serialized = [
        {
            "file_name": r.file_name,
            "width": r.width,
            "height": r.height,
            "has_image": bool(r.image_path and r.image_path.exists()),
            "annotations": [
                {
                    "class_id": a.class_id,
                    "class_name": a.class_name,
                    "bbox": [a.bbox.x_min, a.bbox.y_min, a.bbox.width, a.bbox.height],
                }
                for a in r.annotations
            ],
        }
        for r in records_list
    ]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/records":
                body = json.dumps({"classes": stream.classes, "records": serialized}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/image":
                qs = parse_qs(parsed.query)
                i = int(qs.get("i", ["0"])[0])
                img_path: Path | None = records_list[i].image_path
                if img_path and img_path.exists():
                    mime, _ = mimetypes.guess_type(str(img_path))
                    data = img_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", mime or "application/octet-stream")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_error(404)
            else:
                self.send_error(404)

    server = HTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f"Serving {len(records_list)} records at {url} (Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")