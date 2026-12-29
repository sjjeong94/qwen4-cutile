"""The tokens of --output-vocab ko-en (engine/output_vocab.py)."""

import os
import unittest

import numpy as np

from qwen4_cutile.engine.draft_head import select_tokens
from qwen4_cutile.engine.output_vocab import FREE, ROWS, SINGLE, OutputVocab, _byte_of, keeps

MODEL = os.environ.get("SERVE_QWEN4_MODEL", "models/Qwen4-35B-A3B")


class KeepsTest(unittest.TestCase):
    def test_whole_characters(self):
        for text in ("the", " return", "한국", " 다", "ㅋㅋ", "é", " π", "’s", "“The", "→", "😀", "❤️", "\n\n", "「", "m²", "µs"):
            self.assertTrue(keeps(text.encode()), text)
        for text in ("的", "中国", " 漢", "の", "カ", "ー", "привет", "и", "ción", "của", "αι", "ال", "ไ", "。", "，", "a的"):
            self.assertFalse(keeps(text.encode()), text)

    def test_pieces_of_characters(self):
        for piece in ("한".encode()[:1], "한".encode()[:2], b" \xed", "한".encode()[1:], b"\x80", "😀".encode()[:3], b"\xe3",
                      "한".encode()[2:] + b"a"):
            self.assertTrue(keeps(piece), piece)
        for piece in ("中".encode()[:1], "中".encode()[:2], b" \xe4", b"\xe9", "の".encode()[:2], "и".encode()[:1],
                      "한".encode()[2:] + "中".encode()[:1], b"\xff"):
            self.assertFalse(keeps(piece), piece)


@unittest.skipUnless(os.path.isdir(MODEL), "model not downloaded")
class SelectTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tokenizers import Tokenizer

        from qwen4_cutile.model.registry import tokenizer_dir
        cls.tok = Tokenizer.from_file(str(tokenizer_dir(MODEL) / "tokenizer.json"))
        cls.vocab = OutputVocab.select(cls.tok, "ko-en", 248320)
        of = _byte_of()
        special = cls.tok.get_added_tokens_decoder()
        cls.bytes = {int(t): bytes(of[c] for c in cls.tok.id_to_token(int(t))) for t in cls.vocab.ids
                     if t < cls.tok.get_vocab_size() and t not in special}

    def test_no_chinese_character_can_be_spelled(self):
        self.assertFalse([t for t, b in self.bytes.items() if any(0xE4 <= x <= 0xE9 for x in b)])

    def test_everything_that_stays_can_be_spelled(self):
        single = {b[0] for b in self.bytes.values() if len(b) == 1}
        need = {x for a, z in FREE + SINGLE for c in range(a, z + 1) for x in chr(c).encode()}
        self.assertEqual(need - single, set())

    def test_rows(self):
        ids, column = self.vocab.ids, self.vocab.column
        self.assertEqual(len(ids) % ROWS, 0)
        np.testing.assert_array_equal(column[ids], np.arange(len(ids)))
        self.assertEqual((column >= 0).sum(), len(ids))
        self.assertTrue((column[sorted(self.tok.get_added_tokens_decoder())] >= 0).all())
        self.assertIsNone(OutputVocab.select(self.tok, "all", 248320))
        with self.assertRaises(ValueError):
            OutputVocab.select(self.tok, "fr", 248320)

    def test_korean_english_and_code_lose_no_token(self):
        text = "안녕하세요! 오늘 날씨가 좋네요 ㅎㅎ. It’s 25°C — “great”.\ndef f(x: int) -> str:\n\treturn f'{x}'  # 주석 😀\n"
        self.assertTrue((self.vocab.column[self.tok.encode(text).ids] >= 0).all())

    def test_draft_tokens_first(self):
        draft = select_tokens(self.tok, column=self.vocab.column)
        self.assertTrue((self.vocab.column[draft] >= 0).all())
        v = self.vocab.with_front(draft)
        self.assertEqual(v.front, len(draft))
        np.testing.assert_array_equal(v.ids[: v.front], draft)
        np.testing.assert_array_equal(np.sort(v.ids), self.vocab.ids)
        np.testing.assert_array_equal(v.column[v.ids], np.arange(len(v.ids)))


if __name__ == "__main__":
    unittest.main()
