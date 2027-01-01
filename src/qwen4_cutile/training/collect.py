"""Training data from serving's engine: prompts that the main model writes, and its answers with their hidden states."""

import itertools
import json
import logging
import random
import re
import threading
import time
from pathlib import Path

import numpy as np

from qwen4_cutile.chat_template import ChatTemplate
from qwen4_cutile.engine.engine import Engine, EngineConfig
from qwen4_cutile.engine.request import Request, SamplingParams
from qwen4_cutile.model.registry import tokenizer_dir
from qwen4_cutile.runtime.safetensors_io import f32_to_bf16
from qwen4_cutile.training.data import SAMPLING, TOP, Writer

log = logging.getLogger(__name__)
REQUESTS = 8        # at once

TOPICS = """한국사, 세계사, 물리학, 화학, 생물과 진화, 우주와 천문, 수학 개념, 의학과 건강, 운동과 체력, 영양과 식단, 한식 요리, 양식과 제과,
국내 여행, 해외 여행, 부동산과 임대차, 세금과 연말정산, 저축과 투자, 경제 원리, 창업과 자영업, 마케팅, 회사 생활, 이직과 면접, 법률 상식, 소비자 권리,
육아, 초중등 교육, 대학 생활, 외국어 학습, 한국어 맞춤법과 표현, 글쓰기, 한국 문학, 세계 문학, 영화와 드라마, 음악, 미술과 디자인, 사진, 게임, 스포츠,
반려동물, 식물 가꾸기, 집 정리와 청소, 집수리와 공구, 자동차, 대중교통, 환경과 기후, 에너지, 농업과 어업, 정치 제도, 사회 문제, 철학과 윤리, 심리와 감정,
연애와 결혼, 가족 관계, 친구와 대인 관계, 종교와 신화, 지리와 지역 문화, 날씨와 재난 대비, 컴퓨터와 스마트폰, 인공지능, 프로그래밍 개념, 데이터 분석,
인터넷 보안, 노후와 복지, 전통 문화와 명절, 패션과 미용""".replace("\n", " ").split(", ")
KINDS = ["개념이나 원리를 설명해 달라는 질문", "방법을 단계별로 알려 달라는 요청", "둘 이상의 대상을 비교해 달라는 요청", "상황을 구체적으로 적은 고민 상담이나 조언 요청",
         "이메일, 공지, 안내문, 후기 같은 실용적인 글을 써 달라는 요청", "이야기, 시, 대본 같은 창작 요청", "짧은 글(두세 문장)을 붙여 주고 요약하거나 고쳐 달라는 요청",
         "영어 문장이나 짧은 영어 글을 붙여 주고 번역하거나 설명해 달라는 요청", "계획이나 목록, 표를 만들어 달라는 요청", "짧고 일상적인 말투로 가볍게 묻는 질문",
         "찬반이나 장단점을 논해 달라는 요청", "전문적이고 까다로운 질문"]
OTHERS = ["everyday questions in English on varied subjects", "requests in English to write something (emails, stories, essays)",
          "requests in English to write or fix a program, in varied languages", "maths and logic problems in English with numbers",
          "한국어로 쓴 프로그램 작성 요청(여러 프로그래밍 언어)", "한국어로 쓴 수학 문제"]


BROKEN = re.compile("[가-힣][A-Za-z]{2,}|\ufffd")       # a slip into another language in the middle of a word


def _grams(text: str) -> set:
    text = re.sub(r"\W+", "", text.lower())
    return {text[i : i + 3] for i in range(max(1, len(text) - 2))}


class Filter:
    """Lets a prompt through unless one like it, or like a held-out one, came before."""

    def __init__(self, held_out):
        self.held_out, self.seen = [_grams(x) for x in held_out], set()

    def __call__(self, prompt: str) -> bool:
        g, key = _grams(prompt), re.sub(r"\W+", "", prompt.lower())
        if key in self.seen or any(len(g & h) > 0.4 * min(len(g), len(h)) for h in self.held_out):
            return False
        self.seen.add(key)
        return True


def held_out(path) -> list[str]:
    """Prompts of a JSON file: a list, or lists by name."""
    x = json.loads(Path(path).read_text())
    return [p for v in x.values() for p in v] if isinstance(x, dict) else x


class Source:
    """The engine with DFlash2, whose context is what the draft model learns from."""

    def __init__(self, model_dir, draft_dir=None):
        self.engine = Engine(EngineConfig(model_dir, draft="dflash2", draft_model_dir=draft_dir, prefix_cache_slots=0, vision=False,
                                          max_num_seqs=REQUESTS, output_vocab="ko-en"))       # (as the server does by default)
        self.engine.start()
        self.template = ChatTemplate.from_file(tokenizer_dir(model_dir))
        self.hidden = {}                # request id -> [(first position, rows)]
        self.keep, self.engine._keep_context = self.engine._keep_context, self._context

    def _context(self, plan, res, starts):
        """In place of Engine._keep_context, on its thread: also keep the projected hidden states of the tokens committed."""
        self.keep(plan, res, starts)
        if not any(r.id in self.hidden for r, _ in plan):
            return
        x, row = f32_to_bf16(res.context.numpy()), 0
        for r, n in plan:
            start, end = starts[id(r)], r.num_cached
            if r.id in self.hidden and end > start:
                self.hidden[r.id].append((start, x[row : row + end - start].copy()))
            row += n

    def run(self, jobs, done, **params):
        """jobs: (prompt, reasoning effort). Calls done(prompt, request, logprobs, hidden) for each answer, in order of their end.
        done returns whether to go on; hidden is None unless logprobs are asked for."""
        slots, lock, ended = threading.Semaphore(REQUESTS + 2), threading.Lock(), []
        stop, errors, count = False, [], itertools.count(1)

        def finish():
            nonlocal stop
            while True:
                with lock:
                    if not ended:
                        return
                    job = ended.pop(0)
                stop = not done(*job) or stop

        for prompt, effort in jobs:
            finish()
            if stop or errors:
                break
            slots.acquire()
            text = self.template.render([{"role": "user", "content": prompt}], reasoning_effort=effort)
            lps, request = [], []

            def callback(o, prompt=prompt, lps=lps, request=request):
                lps.extend(o.logprobs or [])
                if o.error:
                    errors.append(o.error)
                if o.finished:
                    with lock:
                        ended.append((prompt, request[0], lps, self.hidden.pop(request[0].id, None)))
                    slots.release()
            r = Request(self.engine.tokenizer.encode(text, add_special_tokens=False).ids,
                        SamplingParams(**{"seed": next(count), **SAMPLING, **params}), callback)
            request.append(r)
            if params.get("logprobs") is not None:
                self.hidden[r.id] = []
            self.engine.add_request(r)
        for _ in range(REQUESTS + 2):
            slots.acquire()             # all have ended
        finish()
        if errors:
            raise RuntimeError(errors[0])

    def close(self):
        self.engine.shutdown()


def write_prompts(source: Source, out, count: int, exclude: list[str], seed: int = 0, others: float = 0.15):
    """Adds prompts to the file `out` (a JSON string per line) until it has `count`, a share `others` of them not Korean prose."""
    out, rng = Path(out), random.Random(seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    have = [json.loads(x) for x in out.read_text().splitlines()] if out.exists() else []
    new = Filter(exclude)
    have = [p for p in have if new(p)]
    grid = [(t, k) for t in TOPICS for k in KINDS]
    rng.shuffle(grid)

    def jobs():
        for topic, kind in itertools.cycle(grid):
            about = rng.choice(OTHERS) if rng.random() < others else f"주제는 '{topic}', 종류는 '{kind}'"
            yield (f"AI 비서에게 사용자가 보낼 법한 메시지 12개를 지어내 줘. {about}. 서로 소재가 겹치지 않게 해. "
                   "절반은 '~를 설명해줘', '~를 써줘'처럼 요구가 분명한 완결된 문장으로, 나머지는 사정을 덧붙인 두세 문장이나 편한 말투로 써. "
                   "종류를 꼭 지키고, 붙여 줄 글이 필요하면 메시지 안에 직접 써 넣어. 맞춤법에 맞게 써. 다른 말 없이 문자열 12개의 JSON 배열만 출력해."), "off"

    with open(out, "a") as f:
        def done(_, r, *rest):
            text = source.engine.tokenizer.decode(r.output_ids)
            try:
                found = json.loads(text[text.index("[") : text.rindex("]") + 1])
            except ValueError:
                found = []              # (cut short, or not JSON)
            for p in found:
                if isinstance(p, str) and 4 < len(p) < 1500 and not BROKEN.search(p) and len(have) < count and new(p):
                    have.append(p)
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")
            f.flush()
            return len(have) < count
        if len(have) < count:
            source.run(jobs(), done, max_tokens=2500, temperature=0.8)
    log.info("%d prompts in %s", len(have), out)


def collect(source: Source, prompts, out, tokens: int, max_tokens: int, exclude: list[str], reasoning: float = 0.0):
    """Answers to the prompts of a file, added to the data in `out` until it has this many tokens of answers. Prompts that are
    there already, or are like the excluded ones, are left out. reasoning: share of the answers with reasoning."""
    w, new = Writer(out, source.engine.model_cfg.hidden_size), Filter(exclude)
    for s in w.samples:
        new(s["prompt"])
    todo = [p for p in map(json.loads, Path(prompts).read_text().splitlines()) if new(p)]
    have, begin = sum(s["tokens"] - s["prompt_tokens"] for s in w.samples), time.perf_counter()
    first, rng, shown = have, random.Random(len(w.samples)), 0.0

    def done(prompt, r, lps, hidden):
        nonlocal have, shown
        P, H = len(r.prompt_ids), w.arrays["context"][1][0]
        ids = r.prompt_ids + [e[0] for e in lps]         # (without the end of the answer, which has no entry)
        context, known = np.zeros((len(ids), H), np.uint16), 0
        for start, x in hidden:
            assert start == known, "a gap in the hidden states"
            x = x[: len(ids) - start]
            context[start : start + len(x)] = x
            known = start + len(x)
        top_ids, top_lp = np.zeros((len(ids), TOP), np.int32), np.full((len(ids), TOP), -100, np.float32)
        for k, e in enumerate(lps):
            top_ids[P + k], top_lp[P + k] = zip(*e[2])
        if len(lps) >= 16:
            w.add(prompt, P, known, tokens=ids, context=context, top_ids=top_ids, top_lp=top_lp)
            have += len(lps)
        seconds = time.perf_counter() - begin
        if seconds > shown + 30:
            shown = seconds
            log.info("%d tokens in %d answers, %.0f tok/s", have, len(w.samples), (have - first) / seconds)
        return have < tokens
    try:
        if have < tokens:
            source.run(((p, "high" if rng.random() < reasoning else "off") for p in todo), done, max_tokens=max_tokens, logprobs=TOP)
    finally:
        w.close()
    seconds = time.perf_counter() - begin
    log.info("%d tokens in %d answers in %s, %.0f tok/s, %.0f s", have, len(w.samples), out, (have - first) / seconds, seconds)
    if have < tokens:
        log.warning("the prompts have run out")
