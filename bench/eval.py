"""How often the served model answers questions right, and its programs pass their tests. Needs a running server:

    uv run qwen4-cutile --max-model-len 65536
    uv run python bench/eval.py gpqa [--limit 20] [--repeats 4] [--effort high] [--tag bf16]
    uv run python bench/eval.py --report bench/results/eval-gpqa-high.jsonl
    uv run python bench/eval.py --compare bench/results/eval-gpqa-high.jsonl bench/results/eval-gpqa-high-bf16.jsonl

Sets of questions:
  gpqa       GPQA Diamond, 198 questions of graduate level (the copy of OpenAI's simple-evals). The model card has 86.9
  kmmlu      KMMLU, 35,030 questions of Korean exams. Old, public and with some wrong keys: for comparisons
  kmmlu-pro  KMMLU-Pro, Korean licensure exams: accept its terms on Hugging Face and log in (hf auth login) first
  mmmu-pro   MMMU-Pro, 1,730 questions of college level about pictures, most with 10 choices, which stay in the order of the
             set. It reads parquet: uv run --with pyarrow python bench/eval.py mmmu-pro (downloads 0.7 GB)
  livecodebench  the newest 175 problems of LiveCodeBench, of contests from January to April 2025: a Python program that has to
             pass all tests. It runs locked up, see bench/coding.py. "seconds" in the file are without the tests

Sampling is the model's recommended one (the server's default), with a seed per question and repeat. --limit takes the first
questions of a fixed random order, so that a longer run contains a shorter one. The choices (but those of MMMU-Pro) are in
another order in each repeat, but in the same one in every run.

Every answer is appended to bench/results/eval-<set>-<effort>[-<tag>].jsonl as it comes, and a run that was stopped goes on
from there. The server does not tell its settings: name them in --tag. The file has the model's output, which may quote the
questions; the authors of GPQA ask not to put them online.

An answer that was cut off at --max-tokens, or that names no choice, counts as wrong, and is counted apart as well.
"""

import argparse
import ast
import base64
import csv
import hashlib
import io
import json
import math
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import coding

ROOT = Path(__file__).resolve().parent.parent
CACHE = Path.home() / ".cache" / "qwen4-cutile-eval"
GPQA_URL = "https://openaipublic.blob.core.windows.net/simple-evals/gpqa_diamond.csv"
GPQA_SHA256 = "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305"
KMMLU = ("HAERAE-HUB/KMMLU", "d61b3f19e552c576bf5960dd24289763edc36a88")
KMMLU_PRO = ("LGAI-EXAONE/KMMLU-Pro", "e1567939724a369e428e66f15472562c55a5d181")
MMMU_PRO = ("MMMU/MMMU_Pro", "0d7426df4ccb3d8704a992fe6850abee7c262127", "standard (10 options)")
DISCIPLINES = {         # of MMMU's subjects
    "Art & Design": "Art Art_Theory Design Music",
    "Business": "Accounting Economics Finance Manage Marketing",
    "Science": "Biology Chemistry Geography Math Physics",
    "Health & Medicine": "Basic_Medical_Science Clinical_Medicine Diagnostics_and_Laboratory_Medicine Pharmacy Public_Health",
    "Humanities & Social Science": "History Literature Psychology Sociology",
    "Tech & Engineering": "Agriculture Architecture_and_Engineering Computer_Science Electronics Energy_and_Power Materials "
                          "Mechanical_Engineering"}
LETTERS = "ABCDEFGHIJKL"
ENGLISH = ("Answer the following multiple choice question. The last line of your response should be of the following format: "
           "'Answer: X' (without quotes), where X is one of {letters}.\n\n{question}\n\n{choices}")
KOREAN = ("다음 객관식 문제에 답하세요. 응답의 마지막 줄은 따옴표 없이 '정답: X' 형식이어야 하며, X는 {letters} 중 하나입니다."
          "\n\n{question}\n\n{choices}")


@dataclass
class Question:
    id: str
    text: str
    choices: list[str]
    right: int                  # index in choices
    group: str                  # subject
    images: dict[int, bytes] = field(default_factory=dict, repr=False)      # PNG files, which "<image n>" in the text stands for
    shuffle: bool = True        # the choices


# ---------------------------------------------------------------- questions
def load_gpqa() -> list[Question]:
    path = CACHE / "gpqa_diamond.csv"
    if not path.exists():
        with urllib.request.urlopen(GPQA_URL, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != GPQA_SHA256:
            raise SystemExit(f"{GPQA_URL} is not the file it was")
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    rows = csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"), newline=""))
    return [Question(r["Record ID"], r["Question"].strip(),
                     [r[k].strip() for k in ("Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3")],
                     0, r["High-level domain"]) for r in rows]


def load_kmmlu() -> list[Question]:
    from huggingface_hub import snapshot_download
    root = Path(snapshot_download(KMMLU[0], repo_type="dataset", revision=KMMLU[1], allow_patterns="data/*-test.csv"))
    out = []
    for path in sorted(root.glob("data/*-test.csv")):
        with path.open(encoding="utf-8", newline="") as f:
            for i, r in enumerate(csv.DictReader(f)):
                out.append(Question(f"{path.stem.removesuffix('-test')}-{i}", r["question"].strip(),
                                    [r[k].strip() for k in "ABCD"], int(r["answer"]) - 1, r["Category"]))
    return out


def load_kmmlu_pro() -> list[Question]:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError
    try:
        path = hf_hub_download(KMMLU_PRO[0], "data/kmmlu_pro.jsonl", repo_type="dataset", revision=KMMLU_PRO[1])
    except GatedRepoError:
        raise SystemExit(f"Accept the terms at https://huggingface.co/datasets/{KMMLU_PRO[0]} and log in with "
                         "'uv run hf auth login'") from None
    out = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        r = json.loads(line)
        try:
            choices, right = [str(c).strip() for c in r["options"]], int(r["solution"]) - 1
            if not 0 <= right < len(choices):
                raise ValueError(f"solution {r['solution']} of {len(choices)} options")
            out.append(Question(str(i), r["question"].strip(), choices, right, str(r.get("license_name", ""))))
        except (KeyError, TypeError, ValueError) as e:
            raise SystemExit(f"KMMLU-Pro, line {i + 1}: not the expected format ({e!r}); its fields: {sorted(r)}") from None
    return out


def load_mmmu_pro() -> list[Question]:
    from huggingface_hub import snapshot_download
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise SystemExit("MMMU-Pro needs pyarrow: uv run --with pyarrow python bench/eval.py mmmu-pro ...") from None
    name, revision, folder = MMMU_PRO
    root = Path(snapshot_download(name, repo_type="dataset", revision=revision, allow_patterns=f"{folder}/*"))
    groups = {subject: group for group, subjects in DISCIPLINES.items() for subject in subjects.split()}
    out = []
    for path in sorted((root / folder).glob("*.parquet")):
        for r in pq.read_table(path).to_pylist():
            images = {i: r[f"image_{i}"]["bytes"] for i in range(1, 8) if r[f"image_{i}"]}
            out.append(Question(r["id"], r["question"].strip(), [c.strip() for c in ast.literal_eval(r["options"])],
                                LETTERS.index(r["answer"]), groups[r["subject"]], images, shuffle=False))
    return out


SETS = {"gpqa": (load_gpqa, ENGLISH), "kmmlu": (load_kmmlu, KOREAN), "kmmlu-pro": (load_kmmlu_pro, KOREAN),
        "mmmu-pro": (load_mmmu_pro, ENGLISH),
        "livecodebench": (coding.load, coding.PROMPT + coding.WITH_STARTER + coding.WITH_STDIN)}


def order_of(q: Question, repeat: int) -> list[int]:
    """The choices' indices in the order in which they are shown."""
    order = list(range(len(q.choices)))
    if q.shuffle:                           # (not where one may be "None of the above")
        random.Random(f"{q.id}:{repeat}").shuffle(order)
    return order


def prompt_of(q: Question, order: list[int], template: str) -> str:
    return template.format(letters=", ".join(LETTERS[: len(order)]), question=q.text,
                           choices="\n".join(f"{LETTERS[k]}) {q.choices[i]}" for k, i in enumerate(order)))


def content_of(prompt: str, images: dict[int, bytes]) -> str | list[dict]:
    """The content of the message: with images, its parts, each image where the text has its "<image n>"."""
    if not images:
        return prompt
    parts = []
    for k, piece in enumerate(re.split(r"<image (\d+)>", prompt)):
        if k % 2:
            url = "data:image/png;base64," + base64.b64encode(images[int(piece)]).decode()
            parts.append({"type": "image_url", "image_url": {"url": url}})
        elif piece:
            parts.append({"type": "text", "text": piece})
    return parts


ANSWER = re.compile(r"(?:\banswer|정답)(?:\s+is|은|는)?[\s*_`:：]*(?:\\?[$(\[]|\\boxed\{|\\text\{|\\mathbf\{|\s)*([A-L])(?![A-Za-z])",
                    re.IGNORECASE)


def answer_of(text: str, count: int) -> int | None:
    """The place of the choice that the text names last, or None."""
    found = [LETTERS.index(m.upper()) for m in ANSWER.findall(text)]
    found = [k for k in found if k < count]
    return found[-1] if found else None


# ---------------------------------------------------------------- server
def call(url: str, body: dict | None = None, timeout: float = 30) -> dict:
    req = urllib.request.Request(url, json.dumps(body).encode() if body is not None else None,
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{e.code}: {e.read().decode(errors='replace')[:500]}") from None


def grade_choice(q: Question, repeat: int, text: str) -> dict:
    order = order_of(q, repeat)
    k = answer_of(text, len(order))
    picked = None if k is None else order[k]
    return {"right": picked == q.right, "picked": picked, "key": q.right}


def grade_program(q: coding.Problem, text: str) -> dict:
    program = coding.program_of(text)
    if program is None:
        return {"right": False, "picked": None}
    wrong, passed = coding.grade(q, program)
    return {"right": wrong is None, "picked": "program", "problem": wrong, "passed": passed}


def ask(args, q: Question | coding.Problem, repeat: int, template: str, slots: threading.Semaphore) -> dict:
    program = isinstance(q, coding.Problem)
    prompt = q.prompt() if program else content_of(prompt_of(q, order_of(q, repeat), template), q.images)
    seed = int.from_bytes(hashlib.sha256(f"{q.id}:{repeat}".encode()).digest()[:4], "big") >> 1
    with slots:                             # (the tests of a program do not hold up the next request)
        start = time.time()
        r = call(f"{args.url}/v1/chat/completions",
                 {"messages": [{"role": "user", "content": prompt}], "reasoning_effort": args.effort,
                  "max_tokens": args.max_tokens, "seed": seed, **sampling(args.effort)}, args.timeout)
        seconds = time.time() - start
    choice = r["choices"][0]
    text, cut = choice["message"].get("content") or "", choice["finish_reason"] == "length"
    result = {"right": False, "picked": None} if cut else grade_program(q, text) if program else grade_choice(q, repeat, text)
    return {"id": q.id, "repeat": repeat, "group": q.group, **result, "cut": cut, "tokens": r["usage"]["completion_tokens"],
            "prompt_tokens": r["usage"]["prompt_tokens"], "start": round(start, 2), "seconds": round(seconds, 2),
            "content": text, "reasoning": choice["message"].get("reasoning_content") or ""}


def sampling(effort: str) -> dict:
    """The model card's, which differs without thinking."""
    if effort == "off":
        return {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}
    return {"temperature": 1.0, "top_p": 0.95, "top_k": 20}


# ---------------------------------------------------------------- results
def read(path: Path) -> tuple[dict, list[dict]]:
    """(settings, answers). A last line that was not written completely is left out."""
    lines = path.read_text(encoding="utf-8").split("\n")
    rows = [json.loads(line) for line in lines[:-1]]
    return rows[0], rows[1:]


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval of a share p of n."""
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n)


def per_question(rows: list[dict]) -> dict[str, float]:
    by = defaultdict(list)
    for r in rows:
        by[r["id"]].append(r["right"])
    return {k: sum(v) / len(v) for k, v in by.items()}


def report(path: Path):
    head, rows = read(path)
    if not rows:
        return print("no answers yet")
    shares = per_question(rows)
    p = sum(shares.values()) / len(shares)
    low, high = wilson(p, len(shares))      # (of the questions: repeats of one are not independent)
    print(f"\n{path.name}: {100 * p:.1f}% right (95%: {100 * low:.1f} to {100 * high:.1f}), {len(shares)} questions, "
          f"{len(rows)} answers")
    cut, none = sum(r["cut"] for r in rows), sum(r["picked"] is None and not r["cut"] for r in rows)
    print(f"  cut off at {head['max_tokens']} tokens: {cut}, without {'a program' if head['set'] == 'livecodebench' else 'a choice'}: {none}")
    problems = Counter(r["problem"].split(":")[0] for r in rows if r.get("problem"))
    if problems:
        print("  programs that failed: " + ", ".join(f"{k} {v}" for k, v in problems.most_common()))
    if len(rows) > len(shares):
        print(f"  always right: {sum(v == 1 for v in shares.values())}, sometimes: "
              f"{sum(0 < v < 1 for v in shares.values())}, never: {sum(v == 0 for v in shares.values())}")
    tokens = sorted(r["tokens"] for r in rows)
    print(f"  tokens per answer: mean {sum(tokens) / len(tokens):,.0f}, median {tokens[len(tokens) // 2]:,}, "
          f"most {tokens[-1]:,}")
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r["right"])
    if len(groups) <= 20:
        for g, v in sorted(groups.items()):
            print(f"  {g or '-'}: {sum(v)} of {len(v)}")


def compare(a: Path, b: Path):
    (head_a, rows_a), (head_b, rows_b) = read(a), read(b)
    if head_a["set"] != head_b["set"]:
        raise SystemExit("not the same set of questions")
    keys = {(r["id"], r["repeat"]) for r in rows_a} & {(r["id"], r["repeat"]) for r in rows_b}
    if not keys:
        raise SystemExit("no question in common")
    pa, pb = (per_question([r for r in rows if (r["id"], r["repeat"]) in keys]) for rows in (rows_a, rows_b))
    fixed, broken = sum(pb[k] > pa[k] for k in pa), sum(pb[k] < pa[k] for k in pa)
    n = fixed + broken                      # sign test: two-sided, over the questions that changed
    chance = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(fixed, broken) + 1)) / 2**n)
    print(f"{len(pa)} questions, {len(keys)} answers in both\n  {a.name}: {100 * sum(pa.values()) / len(pa):.1f}%\n"
          f"  {b.name}: {100 * sum(pb.values()) / len(pb):.1f}%\n"
          f"  better: {fixed}, worse: {broken} (p = {chance:.2f}{'' if chance < 0.05 else ', may be chance'})")


def git_state() -> str:
    try:
        run = lambda *a: subprocess.check_output(["git", "-C", str(ROOT), *a], text=True).strip()
        return run("rev-parse", "--short", "HEAD") + ("-dirty" if run("status", "--porcelain") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(args) -> Path:
    load, template = SETS[args.set]
    model = call(f"{args.url}/v1/models")["data"][0]
    questions = load()
    random.Random(0).shuffle(questions)
    questions = questions[: args.limit]
    path = args.out or ROOT / "bench" / "results" / f"eval-{args.set}-{args.effort}{'-' + args.tag if args.tag else ''}.jsonl"
    head = {"set": args.set, "effort": args.effort, "tag": args.tag, "max_tokens": args.max_tokens, "model": model["id"],
            "max_model_len": model.get("max_model_len"), "sampling": sampling(args.effort),
            "prompt": hashlib.sha256(template.encode()).hexdigest()[:8], "commit": git_state()}
    done = set()
    if path.exists() and "\n" in path.read_text(encoding="utf-8"):
        old, rows = read(path)
        changed = [k for k in head if k != "commit" and old.get(k) != head[k]]
        if changed:
            raise SystemExit(f"{path} was made with other settings ({', '.join(changed)}): choose a --tag, or delete it")
        if old["commit"] != head["commit"]:
            print(f"note: {path.name} was begun at commit {old['commit']}")
        done = {(r["id"], r["repeat"]) for r in rows}
        text = path.read_text(encoding="utf-8")
        if not text.endswith("\n"):         # stopped while writing
            path.write_text(text[: text.rindex("\n") + 1], encoding="utf-8")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(head) + "\n", encoding="utf-8")
    todo = [(q, r) for r in range(args.repeats) for q in questions if (q.id, r) not in done]
    print(f"{len(todo)} answers to get, {len(done)} there already -> {path}", flush=True)
    start, right, tokens, errors, stop = time.time(), 0, 0, [], threading.Event()
    slots = threading.Semaphore(args.concurrency)

    def one(q, r):
        return None if stop.is_set() else ask(args, q, r, template, slots)

    with ThreadPoolExecutor(2 * args.concurrency) as pool, path.open("a", encoding="utf-8") as f:
        futures = {pool.submit(one, q, r): (q.id, r) for q, r in todo}
        try:
            for n, future in enumerate(as_completed(futures), 1):
                try:
                    row = future.result()
                except Exception as e:      # not in the file: the next run asks again
                    errors.append(f"{futures[future]}: {e}")
                    print(f"error: {errors[-1]}", flush=True)
                    if len(errors) >= 5:
                        stop.set()
                    continue
                if row is None:
                    continue
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                right, tokens = right + row["right"], tokens + row["tokens"]
                mark = "right" if row["right"] else "cut off" if row["cut"] else "no answer" if row["picked"] is None else "wrong"
                print(f"{n:5}/{len(todo)} {mark:9} {row['tokens']:6} tokens {row['seconds']:6.0f} s | {right} right, "
                      f"{tokens / (time.time() - start):.0f} tok/s", flush=True)
        except KeyboardInterrupt:
            stop.set()
            print("stopping after the answers under way (Ctrl+C again: at once)", flush=True)
    if todo:
        print(f"{time.time() - start:.0f} s, {tokens:,} tokens")
    if errors:
        print(f"{len(errors)} errors; run the same command again for the answers that are missing")
        args.failed = True
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set", nargs="?", choices=SETS)
    p.add_argument("--report", type=Path, metavar="FILE", help="only print the results in FILE")
    p.add_argument("--compare", type=Path, nargs=2, metavar=("A", "B"), help="two runs, question by question")
    p.add_argument("--limit", type=int, help="number of questions (default: all)")
    p.add_argument("--repeats", type=int, default=1, help="answers per question")
    p.add_argument("--effort", choices=("off", "low", "high", "xhigh"), default="high", help="reasoning effort")
    p.add_argument("--max-tokens", type=int, default=32768, help="of an answer, reasoning included")
    p.add_argument("--concurrency", type=int, default=8, help="requests at once")
    p.add_argument("--timeout", type=float, default=7200, help="seconds for an answer")
    p.add_argument("--tag", default="", help="part of the file's name: the server's settings, such as bf16")
    p.add_argument("--out", type=Path, help="another file for the answers")
    p.add_argument("--url", default="http://127.0.0.1:8000")
    args = p.parse_args()
    args.failed = False
    if args.compare:
        return compare(*args.compare)
    if args.report:
        return report(args.report)
    if not args.set:
        p.error("which set of questions?")
    if args.concurrency < 1 or args.repeats < 1 or (args.limit is not None and args.limit < 1):
        p.error("--concurrency, --repeats and --limit must be at least 1")
    report(run(args))
    sys.exit(args.failed)


if __name__ == "__main__":
    main()
