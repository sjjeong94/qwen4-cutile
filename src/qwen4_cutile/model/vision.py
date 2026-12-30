"""The vision encoder of Qwen4 on the GPU: an image to one embedding per 32 x 32 pixels.

A ViT of 27 blocks (pre-norm, attention among all patches of the image, 2D RoPE, GELU MLP) over patches of 16 x 16 pixels, with
learned position embeddings that are interpolated to the image's grid; then every 2 x 2 patches are merged into one token
of the text model (HF Qwen4MoeVisionModel; there are no DeepStack outputs in this checkpoint).

The weights (0.89 GB of bf16) stay in pinned host memory and cross PCIe for each group of images, block by block: on the GPU they would
take the place of 7% of the cached experts all the time. Each block is copied while the one before it is computed.
"""

import json
from pathlib import Path

import numpy as np
from cuda.core import Buffer

from qwen4_cutile.kernels import vision as V
from qwen4_cutile.model.qwen4 import pinned
from qwen4_cutile.runtime import device as dev
from qwen4_cutile.runtime.safetensors_io import SafetensorsDir, bf16_to_f32, f32_to_bf16
from qwen4_cutile.runtime.tensor import DeviceTensor as DT

PREFIX = "model.visual."
ALIGN = 256
ROPE_THETA = 10000.0        # (transformers' default: the checkpoint's config does not name it)


class HostLayer:
    """Tensors in one pinned buffer, which goes to the GPU in one copy."""

    def __init__(self, tensors: dict[str, np.ndarray]):
        """tensors: name -> bf16 bits."""
        self.layout, size = {}, 0
        for name, a in tensors.items():
            self.layout[name] = size // 2, a.shape
            size += -(-a.nbytes // ALIGN) * ALIGN
        self.buf, self.host, _ = pinned((size // 2,), np.uint16)
        for name, (at, shape) in self.layout.items():
            self.host[at : at + tensors[name].size] = tensors[name].reshape(-1)

    def start(self, stream) -> "Upload":
        """Begin the copy on a stream of its own."""
        return Upload(self, stream)


class Upload:
    """A HostLayer on its way to the GPU. Its memory may be freed only after `get`, or after the process stream has waited for
    the copy in another way: whoever gets the memory next relies on that stream's order."""

    def __init__(self, layer: HostLayer, stream):
        self.layout, self.t = layer.layout, DT.empty(layer.host.shape, "bf16")
        stream.wait(dev.stream().record())      # kernels before this may still use the memory
        Buffer.from_handle(self.t.ptr, self.t.nbytes).copy_from(
            Buffer.from_handle(layer.host.ctypes.data, layer.host.nbytes), stream=stream)
        self.copied = stream.record()

    def get(self) -> dict[str, DT]:
        """The tensors, for kernels on the process stream."""
        dev.stream().wait(self.copied)
        strides = lambda s: (1,) if len(s) == 1 else (s[1], 1)
        return {name: self.t.as_strided(shape, strides(shape), at) for name, (at, shape) in self.layout.items()}


class VisionEncoder:
    def __init__(self, model_dir, st: SafetensorsDir | None = None):
        dev.init()
        c = json.loads((Path(model_dir) / "config.json").read_text())["vision_config"]
        assert not c["deepstack_visual_indexes"] and c["hidden_act"] == "gelu_pytorch_tanh"
        self.hidden, self.heads, self.patch, self.merge = c["hidden_size"], c["num_heads"], c["patch_size"], c["spatial_merge_size"]
        self.out_hidden = c["out_hidden_size"]
        st = st or SafetensorsDir(model_dir)
        get = lambda name: st.get(PREFIX + name)
        # The patch embedding is a convolution over two frames. An image is the same frame twice, so the sum of
        # their weights does (rounded once more, to bf16).
        w = bf16_to_f32(get("patch_embed.proj.weight")).sum(2).reshape(self.hidden, -1)
        self.front = HostLayer({"positions": get("pos_embed.weight"), "embed.weight": f32_to_bf16(w),
                                "embed.bias": get("patch_embed.proj.bias")})
        names = [f"{a}.{b}" for a in ("norm1", "attn.qkv", "attn.proj", "norm2", "mlp.linear_fc1", "mlp.linear_fc2")
                 for b in ("weight", "bias")]
        self.blocks = [HostLayer({n: get(f"blocks.{i}.{n}") for n in names}) for i in range(c["depth"])]
        self.merger = HostLayer({f"{a}.{b}": get(f"merger.{a}.{b}") for a in ("norm", "linear_fc1", "linear_fc2")
                                 for b in ("weight", "bias")})
        self.copy_stream = dev.device().create_stream()
        D = self.hidden // self.heads
        self.inv_freq = (1.0 / ROPE_THETA ** (np.arange(0, D // 2, 2) / (D // 2))).astype(np.float32)

    def _by_blocks(self, a: np.ndarray) -> np.ndarray:
        """[h, w, ...] in the order of the patches: the merge x merge patches of a token follow each other."""
        h, w, m = *a.shape[:2], self.merge
        a = a.reshape(h // m, m, w // m, m, *a.shape[2:])
        return a.swapaxes(1, 2).reshape(h * w, *a.shape[4:])

    @staticmethod
    def workspace(tokens: int) -> int:
        """GPU memory that `forward` takes for images of so many tokens together, at most: 19 KB per patch for the residual, qkv, and q, k
        and v, and the weights of the last block and the merger."""
        return 80_000 * tokens + 100 * 10**6

    def grid(self, height: int, width: int) -> tuple[int, int]:
        """Rows and columns of tokens."""
        n = self.patch * self.merge
        if height < n or width < n or height % n or width % n:
            raise ValueError(f"an image of {height} x {width} pixels: both have to be multiples of {n}")
        return height // n, width // n

    def forward(self, images: list[np.ndarray], between=None) -> list[DT]:
        """bf16 [tokens, out_hidden], row by row, of each uint8 RGB image [height, width, 3]. They go through the blocks together,
        so that the weights cross PCIe once. between: called when the GPU is done with a block, after each but the last (other
        work may go on there)."""
        for pixels in images:
            self.grid(*pixels.shape[:2])
        try:
            return self._forward(images, between)
        finally:                    # (if it failed, a copy may be on its way to memory that is free now)
            dev.stream().wait(self.copy_stream.record())

    def _embed(self, pixels, L) -> tuple[DT, DT, int]:
        """(the residual (f32), the patches' rows and columns, the number of patches)"""
        h, w = (n // self.patch for n in pixels.shape[:2])
        n = h * w
        N = -(-n // 64) * 64       # with these rows of zeros patches and tokens are multiples of 16: one kernel for all sizes
        hw = np.zeros((N, 2), np.int32)
        hw[:n] = self._by_blocks(np.stack(np.mgrid[:h, :w], -1))
        hw = DT.from_numpy(hw, sync=False)
        x = V.positions(L["positions"], hw, h, w, n)
        V.linear(V.patches(DT.from_numpy(pixels, sync=False), hw, n, self.patch), L["embed.weight"], L["embed.bias"], add_to=x)
        return x, hw, n

    def _block(self, L, inv_freq, x, hw, n):
        of = lambda name: (L[name + ".weight"], L[name + ".bias"])
        qkv = V.linear(V.layernorm(x, *of("norm1")), *of("attn.qkv"))
        q, k, v = V.split_rope(qkv, hw, inv_freq, self.heads)
        del qkv
        y = V.attention(q, k, v, self.hidden // self.heads, n)
        del q, k, v
        V.linear(y, *of("attn.proj"), add_to=x)
        del y
        y = V.linear(V.layernorm(x, *of("norm2")), *of("mlp.linear_fc1"), V.GELU_TANH)
        V.linear(y, *of("mlp.linear_fc2"), add_to=x)

    def _merge(self, L, x, n) -> DT:
        y = V.layernorm(x, L["norm.weight"], L["norm.bias"]).view(x.shape[0] // self.merge**2, -1)
        y = V.linear(y, L["linear_fc1.weight"], L["linear_fc1.bias"], V.GELU)
        return V.linear(y, L["linear_fc2.weight"], L["linear_fc2.bias"])[: n // self.merge**2]

    def _forward(self, images, between) -> list[DT]:
        front, ahead = self.front.start(self.copy_stream), self.blocks[0].start(self.copy_stream)
        L = front.get()
        states = [self._embed(pixels, L) for pixels in images]
        del L, front
        inv_freq = DT.from_numpy(self.inv_freq, sync=False)
        for i, after in enumerate([*self.blocks[1:], self.merger]):
            L, ahead = ahead.get(), after.start(self.copy_stream)
            for x, hw, n in states:
                self._block(L, inv_freq, x, hw, n)
            del L
            if between is not None and i + 1 < len(self.blocks):
                dev.sync()          # (or all blocks would be queued at once, and other work behind them)
                between()
        L = ahead.get()
        return [self._merge(L, x, n) for x, _, n in states]

    def encode(self, images: list[np.ndarray], between=None) -> list[np.ndarray]:
        """forward, as bf16 bits in host memory."""
        return [t.numpy(raw=True) for t in self.forward(images, between)]

    # Kernels have variants for ranges of patches and tokens: images of so many tokens (rows, columns) need all of them
    WARMUP_GRIDS = (8, 8), (8, 16), (16, 16), (32, 36)

    def warmup(self):
        n = self.patch * self.merge
        for rows, cols in self.WARMUP_GRIDS:
            self.encode([np.zeros((rows * n, cols * n, 3), np.uint8)])
