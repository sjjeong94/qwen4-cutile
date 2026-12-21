"""Host-side logic: output parsing, tool calls, incremental detokenization (no GPU)."""

import json
import os
import unittest

from qwen4_cutile.server.openai_api import ChatOutputParser, parse_tool_calls

MODEL = os.environ.get("SERVE_QWEN4_MODEL", "models/Qwen4-35B-A3B")
TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
    "s": {"type": "string"}, "n": {"type": "integer"}, "o": {"type": "object"}}}}}]


def run(parser, pieces):
    out = []
    for p in pieces:
        out += parser.feed(p)
    tail, calls = parser.finish()
    out += tail
    join = lambda k: "".join(d.get(k, "") for d in out)
    return join("reasoning_content"), join("content"), calls


class ParserTest(unittest.TestCase):
    def test_reasoning_split_across_chunks(self):
        text = "let me think</think>\n\nThe answer."
        for size in (1, 3, 100):
            pieces = [text[i:i + size] for i in range(0, len(text), size)]
            r, c, _ = run(ChatOutputParser(True, None), pieces)
            self.assertEqual((r, c), ("let me think", "The answer."))

    def test_no_reasoning(self):
        self.assertEqual(run(ChatOutputParser(False, None), ["a</think>b"])[1], "a</think>b")

    def test_tool_call(self):
        text = ("Sure.\n<tool_call>\n<function=f>\n<parameter=s>\n12\n</parameter>\n<parameter=n>\n3\n</parameter>\n"
                "<parameter=o>\n{\"a\": [1]}\n</parameter>\n</function>\n</tool_call>")
        for size in (1, 7, 1000):
            pieces = [text[i:i + size] for i in range(0, len(text), size)]
            _, c, calls = run(ChatOutputParser(False, TOOLS), pieces)
            self.assertEqual(c, "Sure.")
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["function"]["name"], "f")
            self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"s": "12", "n": 3, "o": {"a": [1]}})

    def test_two_tool_calls_and_multiline_string(self):
        text = ("<tool_call>\n<function=f>\n<parameter=s>\nline1\nline2\n</parameter>\n</function>\n</tool_call>\n"
                "<tool_call>\n<function=g>\n<parameter=x>\ntrue\n</parameter>\n</function>\n</tool_call>")
        calls = parse_tool_calls(text, {t["function"]["name"]: t["function"] for t in TOOLS})
        self.assertEqual([c["function"]["name"] for c in calls], ["f", "g"])
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"s": "line1\nline2"})
        self.assertEqual(json.loads(calls[1]["function"]["arguments"]), {"x": True})

    def test_tool_tag_without_tools_is_content(self):
        _, c, calls = run(ChatOutputParser(False, None), ["x <tool_call>y"])
        self.assertEqual((c, calls), ("x <tool_call>y", []))


class SamplingDefaultsTest(unittest.TestCase):
    def defaults(self, conf):
        import tempfile
        from pathlib import Path

        from qwen4_cutile.server.openai_api import generation_defaults
        with tempfile.TemporaryDirectory() as d:
            if conf is not None:
                (Path(d) / "generation_config.json").write_text(json.dumps(conf))
            return generation_defaults(d)

    def test_generation_config(self):
        self.assertEqual(self.defaults({"do_sample": True, "temperature": 1.0, "top_k": 20, "top_p": 0.95,
                                        "eos_token_id": [1, 2]}),
                         {"temperature": 1.0, "top_p": 0.95, "top_k": 20})
        self.assertEqual(self.defaults({"do_sample": False, "temperature": 0.7}), {})
        self.assertEqual(self.defaults(None), {})

    def test_request_overrides_defaults(self):
        from qwen4_cutile.server.openai_api import sampling_params
        d = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
        p = sampling_params({}, 5, 100, defaults=d)
        self.assertEqual((p.temperature, p.top_p, p.top_k), (0.6, 0.95, 20))
        p = sampling_params({"temperature": 0, "top_k": 0}, 5, 100, defaults=d)
        self.assertEqual((p.temperature, p.top_p, p.top_k), (0.0, 0.95, 0))
        p = sampling_params({}, 5, 100)
        self.assertEqual((p.temperature, p.top_p, p.top_k), (1.0, 1.0, 0))


@unittest.skipUnless(os.path.isdir(MODEL), "model not downloaded")
class DetokenizerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer

        from qwen4_cutile.model.registry import tokenizer_dir
        cls.tok = Tokenizer.from_file(str(tokenizer_dir(MODEL) / "tokenizer.json"))

    def stream(self, text, stop=()):
        from qwen4_cutile.engine.detokenizer import IncrementalDetokenizer
        d = IncrementalDetokenizer(self.tok, list(stop))
        out = ""
        for i in self.tok.encode(text, add_special_tokens=False).ids:
            out += d.add([i])
            if d.stopped:
                return out, True
        return out + d.flush(), d.stopped

    def test_roundtrip_multibyte(self):
        text = "안녕하세요 🌊 emoji, 漢字 and ascii."
        self.assertEqual(self.stream(text), (text, False))

    def test_stop_string_spanning_tokens(self):
        out, stopped = self.stream("alpha beta gamma delta", stop=["a gam"])
        self.assertTrue(stopped)
        self.assertEqual(out, "alpha bet")

    def test_partial_stop_released_at_end(self):
        self.assertEqual(self.stream("ends with ST", stop=["STOP"]), ("ends with ST", False))


class KVLimitTest(unittest.TestCase):
    def test_context_capped_to_pool(self):
        from qwen4_cutile.engine.memory import fit_max_model_len
        self.assertEqual(fit_max_model_len(32768, 16, 64), 1024)        # pool floor: 16 blocks
        self.assertEqual(fit_max_model_len(32768, 2594, 64), 32768)     # pool larger than the context

    def test_hints_follow_config(self):
        from types import SimpleNamespace
        from qwen4_cutile.engine.memory import kv_room_hints
        default = SimpleNamespace(gpu_memory_utilization=0.90, kv_cache_dtype="bf16",
                                  max_num_seqs=16, prefix_cache_slots=8)
        hints = kv_room_hints(default)
        self.assertEqual(hints[0], "--gpu-memory-utilization 0.95")
        lean = SimpleNamespace(gpu_memory_utilization=0.95, kv_cache_dtype="fp8",
                               max_num_seqs=2, prefix_cache_slots=1)
        self.assertEqual(kv_room_hints(lean), ["a smaller model"])

    def test_context_error_carries_note(self):
        from qwen4_cutile.server.http import HTTPError
        from qwen4_cutile.server.openai_api import sampling_params
        with self.assertRaises(HTTPError) as cm:
            sampling_params({}, 1500, 1024, limit_note=" (capped)")
        self.assertIn("maximum context length is 1024 (capped)", cm.exception.message)
        self.assertEqual(cm.exception.code, "context_length_exceeded")
        p = sampling_params({}, 1000, 1024)
        self.assertEqual(p.max_tokens, 24)


if __name__ == "__main__":
    unittest.main()
