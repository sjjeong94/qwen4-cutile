"""Render Hugging Face chat templates (chat_template.jinja) without transformers.

Mirrors the jinja2 environment transformers uses in `apply_chat_template`, so the
rendered prompt is identical to what the model saw during training.
"""

import json
from functools import cache
from pathlib import Path
from typing import Any

from jinja2 import Template, nodes
from jinja2.exceptions import TemplateError
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment


def _raise_exception(message: str):
    raise TemplateError(message)


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    # jinja2's built-in tojson is HTML-safe (escapes <>&', sorts keys, ASCII-only);
    # HF templates expect plain json.dumps.
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent,
                      separators=separators, sort_keys=sort_keys)


class _Generation(Extension):
    """{% generation %} ... {% endgeneration %}: transformers marks the assistant tokens with it
    (return_assistant_tokens_mask); rendering only needs the body."""
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.Scope(body, lineno=lineno)


@cache
def _environment() -> ImmutableSandboxedEnvironment:
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols", _Generation],
    )
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise_exception
    return env


class ChatTemplate:
    def __init__(self, source: str, special_tokens: dict[str, str] | None = None):
        self.template: Template = _environment().from_string(source)
        self.special_tokens = special_tokens or {}

    @classmethod
    def from_file(cls, path: str | Path) -> "ChatTemplate":
        """Load from a chat_template.jinja file, or a model dir containing one. The special tokens
        named in the dir's tokenizer_config.json (bos_token, eos_token) are template variables, as
        in transformers (Gemma's template starts with {{ bos_token }})."""
        path = Path(path)
        if path.is_dir():
            path = path / "chat_template.jinja"
        special = {}
        tc = path.parent / "tokenizer_config.json"
        if tc.exists():
            conf = json.loads(tc.read_text(encoding="utf-8"))
            special = {k: conf[k] for k in ("bos_token", "eos_token") if isinstance(conf.get(k), str)}
        return cls(path.read_text(encoding="utf-8"), special)

    def render(
        self,
        messages: list[dict[str, Any]],
        *,
        add_generation_prompt: bool = True,
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> str:
        """Render messages into a prompt string.

        Extra kwargs are passed to the template as variables
        (e.g. enable_thinking=False for Qwen3.5).
        """
        return self.template.render(
            **self.special_tokens,
            messages=messages,
            add_generation_prompt=add_generation_prompt,
            tools=tools,
            **kwargs,
        )
