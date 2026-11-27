"""检查点网页查看器 (仅依赖标准库)。

启动::

    python -m shardckpt.webviewer /path/to/ckpt_dir --port 8000

页面展示:
1. 检查点里每个张量的完整形状、dtype、保存时的切法和块数;
2. 每一块存在哪个分片文件的什么字节区间, 覆盖全局张量的哪个区域;
3. 指定新的进程数和切法后, 每个进程要从哪些文件读取哪些区域、
   读取字节数与需要的数据量是否对得上 (纯读规划, 不读张量数据)。
"""

from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from .load import build_load_plan
from .manifest import manifest_path, read_manifest
from .spec import Spec


def _axis_label(axis):
    return {0: "按行 (axis=0)", 1: "按列 (axis=1)", None: "整份复制"}[axis]


def manifest_summary(ckpt_dir: str) -> dict:
    manifest = read_manifest(manifest_path(ckpt_dir))
    total_bytes = 0
    tensors = {}
    for name, meta in sorted(manifest.tensors.items()):
        chunks = []
        for c in sorted(meta.chunks, key=lambda x: x.source_rank):
            chunks.append(
                {
                    "source_rank": c.source_rank,
                    "file": c.file,
                    "offset": c.offset,
                    "nbytes": c.nbytes,
                    "end": c.offset + c.nbytes,
                    "shape": list(c.shape),
                    "global_slice": [
                        [s.start, s.stop] for s in c.global_slice
                    ],
                }
            )
        tensors[name] = {
            "shape": list(meta.shape),
            "dtype": meta.dtype,
            "itemsize": meta.itemsize,
            "nbytes": meta.nbytes,
            "axis": meta.axis,
            "axis_label": _axis_label(meta.axis),
            "num_chunks": len(meta.chunks),
            "chunks": chunks,
        }
        total_bytes += meta.nbytes
    files = sorted(
        {c["file"] for t in tensors.values() for c in t["chunks"]}
    )
    return {
        "ckpt_dir": os.path.abspath(ckpt_dir),
        "version": manifest.version,
        "save_world_size": manifest.save_world_size,
        "training_state": manifest.training_state,
        "tensors": tensors,
        "files": files,
        "logical_nbytes": total_bytes,
    }


def plan_preview(ckpt_dir: str, world_size: int, axes: dict[str, int | None]) -> dict:
    """为一组新进程布局生成所有进程的读规划 (不读张量字节)。"""
    if not isinstance(world_size, int) or world_size <= 0:
        raise ValueError(f"进程数必须是正整数, 得到 {world_size!r}")
    manifest = read_manifest(manifest_path(ckpt_dir))
    unknown = set(axes) - set(manifest.tensors)
    if unknown:
        raise ValueError(f"切分表里有清单中不存在的张量: {sorted(unknown)}")
    ranks = []
    for rank in range(world_size):
        specs = {
            name: Spec(axis=axes.get(name, meta.axis), rank=rank, world_size=world_size)
            for name, meta in manifest.tensors.items()
        }
        plan = build_load_plan(manifest, specs, rank, world_size, ckpt_dir)
        d = plan.to_dict()
        d["ok"] = d["total_read_nbytes"] == d["total_need_nbytes"]
        ranks.append(d)
    return {
        "world_size": world_size,
        "axes": axes,
        "ranks": ranks,
        "total_read_nbytes": sum(r["total_read_nbytes"] for r in ranks),
        "total_need_nbytes": sum(r["total_need_nbytes"] for r in ranks),
    }


_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>shardckpt 检查点查看器</title>
<style>
  body { font-family: -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif;
         margin: 24px; color: #1f2933; background: #f7f8fa; }
  h1 { font-size: 20px; } h2 { font-size: 16px; margin-top: 28px; }
  .card { background: #fff; border: 1px solid #e4e7eb; border-radius: 8px;
          padding: 16px; margin-bottom: 16px; }
  table { border-collapse: collapse; width: 100%; font-size: 13px; }
  th, td { border: 1px solid #d9dee3; padding: 6px 8px; text-align: left;
           font-family: ui-monospace, Menlo, monospace; }
  th { background: #f0f2f5; }
  .muted { color: #667; } .ok { color: #0a7d2c; font-weight: 600; }
  .bad { color: #c02d1d; font-weight: 600; }
  .pill { display: inline-block; padding: 1px 8px; border-radius: 10px;
          background: #e8f0fe; font-size: 12px; }
  select, input { font-size: 13px; padding: 3px 6px; }
  button { padding: 6px 14px; font-size: 13px; border-radius: 6px;
           border: 1px solid #2b6cb0; background: #2b6cb0; color: #fff;
           cursor: pointer; }
  .rank-block { margin: 10px 0; border-left: 3px solid #2b6cb0;
                padding-left: 12px; }
  code { background: #f0f2f5; padding: 1px 4px; border-radius: 4px; }
</style>
</head>
<body>
<h1>shardckpt 检查点查看器</h1>
<div class="card" id="meta"></div>
<h2>① 张量与分片布局 (保存时)</h2>
<div id="tensors"></div>
<h2>② 模拟加载到新的进程布局</h2>
<div class="card">
  <label>新进程数 <input id="ws" type="number" min="1" max="64" value="6" style="width:70px"></label>
  <span style="margin-left:16px">每个张量的新切法:</span>
  <span id="axis-pickers"></span>
  <button id="plan-btn" style="margin-left:16px">生成读规划</button>
  <p class="muted">只做读规划, 不读取任何张量数据。复制张量固定从 rank 0 的副本读取。</p>
</div>
<div id="plans"></div>

<script>
const AXES = [[0, "按行"], [1, "按列"], ["null", "复制"]];
let summary = null;

function fmtBytes(n) {
  if (n < 1024) return n + " B";
  if (n < 1048576) return (n/1024).toFixed(1) + " KiB";
  return (n/1048576).toFixed(2) + " MiB";
}
function sliceText(s) { return "[" + s.map(x => x[0] + ":" + x[1]).join(", ") + "]"; }

async function loadSummary() {
  summary = await (await fetch("/api/manifest")).json();
  document.getElementById("meta").innerHTML =
    `<b>${summary.ckpt_dir}</b><br>
     保存进程数: <span class="pill">${summary.save_world_size}</span>
     分片文件: <span class="pill">${summary.files.length}</span>
     逻辑数据量: <span class="pill">${fmtBytes(summary.logical_nbytes)}</span>
     训练状态: <code>${JSON.stringify(summary.training_state)}</code>`;
  const pickers = document.getElementById("axis-pickers");
  pickers.innerHTML = "";
  for (const [name, t] of Object.entries(summary.tensors)) {
    const sel = document.createElement("select");
    sel.id = "axis-" + name;
    for (const [v, label] of AXES) {
      const o = document.createElement("option");
      o.value = String(v); o.textContent = label;
      if (v === t.axis) o.selected = true;
      sel.appendChild(o);
    }
    const wrap = document.createElement("label");
    wrap.style.marginRight = "14px";
    wrap.appendChild(document.createTextNode(name + " "));
    wrap.appendChild(sel);
    pickers.appendChild(wrap);
  }
  const root = document.getElementById("tensors");
  root.innerHTML = "";
  for (const [name, t] of Object.entries(summary.tensors)) {
    const card = document.createElement("div");
    card.className = "card";
    let rows = t.chunks.map(c => `<tr>
      <td>${c.source_rank}</td><td>${c.file}</td>
      <td>${c.offset} .. ${c.end}</td><td>${c.nbytes}</td>
      <td>${JSON.stringify(c.shape)}</td><td>${sliceText(c.global_slice)}</td>
    </tr>`).join("");
    card.innerHTML = `<b>${name}</b>
      <span class="pill">形状 ${JSON.stringify(t.shape)}</span>
      <span class="pill">${t.dtype}</span>
      <span class="pill">${t.axis_label}</span>
      <span class="pill">切成 ${t.num_chunks} 块</span>
      <span class="pill">完整张量 ${fmtBytes(t.nbytes)}</span>
      <table><thead><tr><th>块 (源 rank)</th><th>文件</th><th>字节区间</th>
        <th>字节数</th><th>块形状</th><th>覆盖的全局区域</th></tr></thead>
      <tbody>${rows}</tbody></table>`;
    root.appendChild(card);
  }
}

document.getElementById("plan-btn").onclick = async () => {
  const ws = parseInt(document.getElementById("ws").value, 10);
  const axes = {};
  for (const name of Object.keys(summary.tensors)) {
    const v = document.getElementById("axis-" + name).value;
    axes[name] = v === "null" ? null : parseInt(v, 10);
  }
  const res = await fetch("/api/plan?ws=" + ws + "&axes=" + encodeURIComponent(JSON.stringify(axes)));
  if (!res.ok) {
    document.getElementById("plans").innerHTML =
      `<div class="card bad">生成失败: ${await res.text()}</div>`;
    return;
  }
  const data = await res.json();
  const root = document.getElementById("plans");
  root.innerHTML = "";
  const head = document.createElement("div");
  head.className = "card";
  head.innerHTML = `新布局 ${data.world_size} 进程 — 全组实际读取
    <b>${fmtBytes(data.total_read_nbytes)}</b>,
    需要 <b>${fmtBytes(data.total_need_nbytes)}</b>,
    校验: <span class="${data.total_read_nbytes===data.total_need_nbytes?'ok':'bad'}">
    ${data.total_read_nbytes===data.total_need_nbytes?'字节数对得上':'字节数不一致'}</span>`;
  root.appendChild(head);
  for (const [ri, r] of data.ranks.entries()) {
    const div = document.createElement("div");
    div.className = "card rank-block";
    let trows = "";
    for (const [name, tp] of Object.entries(r.tensors)) {
      const segs = tp.segments.map(s =>
        `<tr><td>${s.file}</td><td>${s.file_offset}</td><td>${s.nbytes}</td>
         <td>${JSON.stringify(s.target_slice.map(x => x[0]+":"+x[1]))}</td></tr>`).join("");
      trows += `<tr><td>${name}</td><td>${JSON.stringify(tp.local_shape)}</td>
        <td>${tp.need_nbytes}</td><td>${tp.read_nbytes}</td>
        <td><table><thead><tr><th>源文件</th><th>偏移</th><th>字节</th><th>本地落点</th></tr></thead>
        <tbody>${segs}</tbody></table></td></tr>`;
    }
    div.innerHTML = `<b>进程 rank ${ri}</b>
      <span class="pill">读 ${fmtBytes(r.total_read_nbytes)}</span>
      <span class="pill">需 ${fmtBytes(r.total_need_nbytes)}</span>
      <span class="${r.ok?'ok':'bad'}">${r.ok?'✓ 对得上':'✗ 不一致'}</span>
      ${r.skipped.length ? '<span class="muted">跳过: '+r.skipped.join(', ')+'</span>' : ''}
      <table><thead><tr><th>张量</th><th>本地形状</th><th>需要字节</th>
      <th>读取字节</th><th>读取明细 (文件/偏移/字节/本地落点)</th></tr></thead>
      <tbody>${trows}</tbody></table>`;
    root.appendChild(div);
  }
};

loadSummary();
</script>
</body>
</html>"""


class _Handler(BaseHTTPRequestHandler):
    ckpt_dir = ""

    def _send(self, code, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urlparse(self.path)
        try:
            if parsed.path in ("/", "/index.html"):
                self._send(200, _PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif parsed.path == "/api/manifest":
                self._send(
                    200,
                    json.dumps(manifest_summary(self.ckpt_dir)).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
            elif parsed.path == "/api/plan":
                q = parse_qs(parsed.query)
                ws = int(q["ws"][0])
                axes = {k: (None if v is None else int(v))
                        for k, v in json.loads(q["axes"][0]).items()}
                self._send(
                    200,
                    json.dumps(plan_preview(self.ckpt_dir, ws, axes)).encode("utf-8"),
                    "application/json; charset=utf-8",
                )
            else:
                self._send(404, b"not found", "text/plain; charset=utf-8")
        except Exception as exc:  # 页面上直接展示错误原因
            self._send(500, str(exc).encode("utf-8"), "text/plain; charset=utf-8")

    def log_message(self, fmt, *args):
        pass  # 静默访问日志


def serve(ckpt_dir: str, port: int = 8000, host: str = "127.0.0.1") -> None:
    if not os.path.exists(manifest_path(ckpt_dir)):
        raise FileNotFoundError(f"{ckpt_dir} 下找不到 manifest.json")
    _Handler.ckpt_dir = ckpt_dir
    httpd = ThreadingHTTPServer((host, port), _Handler)
    print(f"检查点查看器已启动: http://{host}:{port}/  (Ctrl-C 退出)")
    print(f"查看的检查点: {os.path.abspath(ckpt_dir)}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main() -> None:
    ap = argparse.ArgumentParser(description="shardckpt 检查点网页查看器")
    ap.add_argument("ckpt_dir", help="检查点目录 (含 manifest.json)")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args()
    serve(args.ckpt_dir, port=args.port, host=args.host)


if __name__ == "__main__":
    main()
