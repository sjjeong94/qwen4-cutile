"""Image embeddings of the HF transformers vision encoder (CPU, f32), for tests/test_qwen4_vision.py.

Needs an environment of its own, as torch and transformers are no dependencies of this repository:
  uv venv /tmp/hf && uv pip install --python /tmp/hf/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cpu
  uv pip install --python /tmp/hf/bin/python pillow safetensors https://github.com/huggingface/transformers/archive/refs/heads/main.zip
  /tmp/hf/bin/python bench/qwen4_vision_golden.py          # -> bench/results/qwen4-vision-golden.npz

Per image: the pixels (uint8, [height, width, 3]), HF's embeddings in f32, and those of the same model in bf16, which show
how much rounding alone changes."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from safetensors import safe_open
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel

PREFIX = "model.visual."


def picture(height, width, seed):
    """Shapes and text on a gradient: smooth, sharp and noisy parts."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:height, 0:width]
    base = np.stack([255 * x / width, 255 * y / height, 127 + 120 * np.sin((x + y) / 37)], -1)
    im = Image.fromarray(base.astype(np.uint8))
    d = ImageDraw.Draw(im)
    for _ in range(12):
        a, b = sorted(rng.integers(0, width, 2).tolist()), sorted(rng.integers(0, height, 2).tolist())
        color = tuple(rng.integers(0, 256, 3).tolist())
        (d.ellipse if rng.random() < 0.5 else d.rectangle)((a[0], b[0], a[1], b[1]), fill=color)
    for k in range(4):
        d.text((8, height * k // 4 + 4), f"Qwen4 vision {seed} line {k}: 3.14159", fill="white", font_size=24)
    out = np.array(im)
    h, w = height // 4, width // 4
    out[-h:, -w:] = rng.integers(0, 256, (h, w, 3))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="models/Qwen4-35B-A3B")
    p.add_argument("--out", default="bench/results/qwen4-vision-golden.npz")
    args = p.parse_args()
    model_dir = Path(args.model)
    cfg = Qwen4MoeVisionConfig(**json.loads((model_dir / "config.json").read_text())["vision_config"])
    print("rope", cfg.rope_parameters)
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    names = [n for n in index if n.startswith(PREFIX)]
    state = {}
    for f in sorted({index[n] for n in names}):
        with safe_open(model_dir / f, "pt") as st:
            state |= {n[len(PREFIX):]: st.get_tensor(n).float() for n in names if index[n] == f}
    model = Qwen4MoeVisionModel._from_config(cfg, dtype=torch.float32).eval()
    model.load_state_dict(state)
    proc = Qwen2VLImageProcessor(patch_size=16, temporal_patch_size=2, merge_size=2, image_mean=[0.5] * 3, image_std=[0.5] * 3)
    sizes = [(256, 256), (448, 672), (1024, 96), (1024, 1024)]
    images = [picture(*s, seed) for seed, s in enumerate(sizes)]
    out = {}
    with torch.no_grad():
        for dtype, name in (torch.float32, "embeds"), (torch.bfloat16, "bf16"):
            model = model.to(dtype)
            for n, im in enumerate(images):
                x = proc(Image.fromarray(im), do_resize=False, return_tensors="pt")
                e = model(x["pixel_values"].to(dtype), x["image_grid_thw"]).pooler_output.float().numpy()
                out |= {f"pixels{n}": im, f"{name}{n}": e}
                print(name, im.shape, e.shape, flush=True)
    for n in range(len(images)):
        a, b = out[f"embeds{n}"], out[f"bf16{n}"]
        c = (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
        print(f"image {n}: bf16 against f32: cosine min {c.min():.5f} median {np.median(c):.5f}")
    np.savez(args.out, **out)


if __name__ == "__main__":
    main()
