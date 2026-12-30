"""Qwen4 text config (config.json -> dataclass)."""

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Qwen4Config:
    """Qwen4-35B-A3B text config (text_config of config.json). See model/qwen4.py for the layout."""
    hidden_size: int
    num_hidden_layers: int
    layer_types: tuple[str, ...]
    vocab_size: int
    rms_norm_eps: float
    eos_token_id: int
    hc_count: int
    hc_lowrank: int
    # full attention ("Qwen Sparse Attention")
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    indexer_n_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_group: int
    # gated deltanet
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    # MoE
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    # PLE (hashed n-gram embedding)
    ple_layer_ids: tuple[int, ...]
    ngram_size: int
    heads_per_ngram: int
    split_ngram_parts: int
    ple_conv_kernel_size: int
    mrope_section: tuple[int, int, int] = (11, 11, 10)
    eos_token_ids: tuple[int, ...] = ()
    model_type: str = "qwen4_moe"
    tie_word_embeddings: bool = False
    image_token_id: int | None = None    # stands for an image in the prompt (None: a checkpoint without vision encoder)
    max_position_embeddings: int = 262144

    @property
    def full_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "full_attention"]

    @property
    def linear_layers(self) -> list[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]

    @property
    def linear_key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def linear_value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def linear_conv_dim(self) -> int:
        return 2 * self.linear_key_dim + self.linear_value_dim

    @property
    def ple_layers(self) -> list[int]:
        """Layers that add the PLE term first (config ids are 1-based)."""
        return [i for i in range(self.num_hidden_layers) if i + 1 in self.ple_layer_ids]

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> "Qwen4Config":
        raw = json.loads((Path(model_dir) / "config.json").read_text())
        c = raw["text_config"]
        rp = c["rope_parameters"]
        gen = Path(model_dir) / "generation_config.json"
        eos = json.loads(gen.read_text()).get("eos_token_id", []) if gen.exists() else []
        eos = tuple(eos) if isinstance(eos, list) else (eos,)
        return cls(
            hidden_size=c["hidden_size"], num_hidden_layers=c["num_hidden_layers"],
            layer_types=tuple(c["layer_types"]), vocab_size=c["vocab_size"], rms_norm_eps=c["rms_norm_eps"],
            eos_token_id=c["eos_token_id"], hc_count=c["hc_count"], hc_lowrank=c["hc_lowrank"],
            num_attention_heads=c["num_attention_heads"], num_key_value_heads=c["num_key_value_heads"],
            head_dim=c["head_dim"], rotary_dim=int(c["head_dim"] * rp["partial_rotary_factor"]),
            rope_theta=float(rp["rope_theta"]), indexer_n_heads=c["indexer_n_heads"],
            indexer_head_dim=c["indexer_head_dim"], indexer_budget=c["indexer_budget"],
            indexer_group=c["indexer_compress_ratio"],
            linear_num_key_heads=c["linear_num_key_heads"], linear_num_value_heads=c["linear_num_value_heads"],
            linear_key_head_dim=c["linear_key_head_dim"], linear_value_head_dim=c["linear_value_head_dim"],
            linear_conv_kernel_dim=c["linear_conv_kernel_dim"],
            num_experts=c["num_experts"], num_experts_per_tok=c["num_experts_per_tok"],
            moe_intermediate_size=c["moe_intermediate_size"],
            shared_expert_intermediate_size=c["shared_expert_intermediate_size"],
            ple_layer_ids=tuple(c["ple_layer_ids"]), ngram_size=c["ngram_size"],
            heads_per_ngram=c["heads_per_ngram"], split_ngram_parts=c["split_ngram_parts"],
            ple_conv_kernel_size=c["ple_conv_kernel_size"],
            mrope_section=tuple(rp.get("mrope_section", (11, 11, 10))),
            eos_token_ids=tuple(sorted(set(eos) | {c["eos_token_id"]})),
            max_position_embeddings=c.get("max_position_embeddings", 262144),
            image_token_id=raw.get("image_token_id") if raw.get("vision_config") else None,
        )
