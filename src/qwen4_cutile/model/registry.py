"""Model directory helpers: config, model classes and tokenizer location (Qwen4 only)."""

import json
from pathlib import Path


def model_type(model_dir) -> str:
    return json.loads((Path(model_dir) / "config.json").read_text()).get("model_type", "")


def tokenizer_dir(model_dir) -> Path:
    """Directory with tokenizer.json and chat_template.jinja. Qwen4 ships its own tokenizer code
    (not run here) and puts a `tokenizers`-compatible copy in tokenizer-compat/."""
    d = Path(model_dir)
    if not (d / "tokenizer.json").exists() and (d / "tokenizer-compat" / "tokenizer.json").exists():
        return d / "tokenizer-compat"
    return d


def load_config(model_dir):
    mt = model_type(model_dir)
    if mt != "qwen4_moe":
        raise ValueError(f"{model_dir}: model_type {mt!r} is not supported (qwen4-cutile serves qwen4_moe only)")
    from qwen4_cutile.model.config import Qwen4Config
    return Qwen4Config.from_model_dir(model_dir)


def model_classes(cfg):
    """(model class, cache class) for a config from load_config."""
    from qwen4_cutile.model.qwen4 import Qwen4Cache, Qwen4Model
    return Qwen4Model, Qwen4Cache
