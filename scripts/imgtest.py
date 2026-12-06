#!/usr/bin/env python3
"""Image regression test: a multi-turn agent conversation ending in a screenshot (tool text + user image), thinking on
with a 512-token budget. Needs start.sh's image fix (IMAGE_FIX=1, the default); without it the "<image>" case gets HTTP 400.
Usage: QWEN_URL=http://127.0.0.1:8000 QWEN_MODEL=qwen4-35b-a3b-nvfp4 [API_KEY=...] python3 scripts/imgtest.py"""
import base64, json, os, struct, sys, urllib.request, zlib
url = os.environ.get("QWEN_URL", "http://127.0.0.1:8000").rstrip("/") + "/v1/chat/completions"
MODEL = os.environ.get("QWEN_MODEL", "qwen4-35b-a3b-nvfp4")
headers = {"Content-Type": "application/json"}
if os.environ.get("API_KEY"):
    headers["Authorization"] = "Bearer " + os.environ["API_KEY"]

def png(w, h):
    c = lambda k, d: struct.pack('>I', len(d)) + k + d + struct.pack('>I', zlib.crc32(k + d))
    rows = b"".join(b"\0" + b"".join(bytes((0, 0, 0) if (x - w // 2) ** 2 + (y - h // 2) ** 2 < (w // 4) ** 2 else (255, 140, 0)) for x in range(w)) for y in range(h))
    return "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + c(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + c(b"IDAT", zlib.compress(rows)) + c(b"IEND", b"")).decode()
IMG = png(800, 800)

def fn(name, **p):
    return dict(type="function", function=dict(name=name, description=name, parameters=dict(type="object", properties={k: dict(type="string") for k in p}, required=list(p))))
TOOLS = [fn("read", path=1), fn("write", path=1, content=1), fn("bash", command=1)]

def call(i, name, args):
    return dict(role="assistant", content="", tool_calls=[dict(id=f"c{i}", type="function", function=dict(name=name, arguments=json.dumps(args)))])
def res(i, text):
    return dict(role="tool", tool_call_id=f"c{i}", content=text)

def conversation(svg_extra):
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="800" height="800"><rect width="800" height="800" fill="#000"/><circle cx="400" cy="400" r="120" fill="#000" stroke="orange" stroke-width="20"/>{svg_extra}</svg>'
    return [
        dict(role="system", content="You are a coding agent. Use tools, then answer briefly."),
        dict(role="user", content="Read TASK.md and do the task."),
        call(1, "read", {"path": "TASK.md"}), res(1, "Draw a black hole as bh.svg with an accretion disk, render it to PNG and check it visually."),
        call(2, "write", {"path": "gen.py", "content": "print('svg')"}), res(2, "ok"),
        call(3, "write", {"path": "bh.svg", "content": svg}), res(3, "ok"),
        call(4, "bash", {"command": "qlmanage -t -s 800 -o . bh.svg"}), res(4, "Testing Quick Look thumbnails with files:\n\tbh.svg\n* bh.svg produced one thumbnail"),
        call(5, "read", {"path": "bh.svg.png"}), res(5, "Read image file [image/png]"),
        dict(role="user", content=[dict(type="text", text="Attached image(s) from tool result:"), dict(type="image_url", image_url=dict(url=IMG))]),
    ]

CASES = [
    ("plain", ""),
    ("literal <image> in svg text", "<!-- fallback: <image> raster --><image href='disk.png'/>"),
]
fails = 0
for name, extra in CASES:
    body = dict(model=MODEL, messages=conversation(extra), tools=TOOLS, max_tokens=1500, temperature=0.6, top_p=0.95, top_k=20,
                chat_template_kwargs=dict(enable_thinking=True), custom_params=dict(thinking_budget=512))
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode(), headers), timeout=600))
        m = r["choices"][0]["message"]
        out = (m.get("content") or "") + json.dumps([t["function"]["name"] for t in m.get("tool_calls") or []])
        print(f"PASS {name}: prompt_tokens={r['usage']['prompt_tokens']} reply={out[:90]!r}")
    except urllib.error.HTTPError as e:
        fails += 1; print(f"FAIL {name}: HTTP {e.code} {e.read()[:160]!r}")
sys.exit(1 if fails else 0)
