#!/usr/bin/env python3
"""Runs inside the SGLang container before the server starts (see start.sh, IMAGE_FIX=1).

Bug in this SGLang build: the Qwen VL processor also treats the literal text "<image>" as an image placeholder. An agent
conversation that ever contains "<image>" (SVG, HTML, docs) then has more placeholders than images, and the next request
that carries a real image fails with HTTP 400. This drops that legacy alias; real images use Qwen's vision tokens.
Idempotent: does nothing if the line is already fixed (or changed upstream)."""
import importlib.util, pathlib

path = pathlib.Path("/sgl-workspace/sglang/python/sglang/srt/multimodal/processors/qwen_vl.py")  # lmsysorg/sglang images
if not path.exists():
    path = pathlib.Path(importlib.util.find_spec("sglang.srt.multimodal.processors.qwen_vl").origin)
src = path.read_text()
old = '<\\|vision_end\\|>|<image>"'
if old in src:
    path.write_text(src.replace(old, '<\\|vision_end\\|>"'))
    print(f"image fix: applied to {path}", flush=True)
else:
    print("image fix: nothing to change (already applied or fixed upstream)", flush=True)
assert old not in path.read_text()
