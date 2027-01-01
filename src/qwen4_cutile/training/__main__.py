"""Fine-tune the DFlash2 draft model on the main model's own answers.

    uv run python -m qwen4_cutile.training prompts --count 2000 --out data/prompts.jsonl --held-out bench/draft_prompts.json
    uv run python -m qwen4_cutile.training collect --prompts data/prompts.jsonl --out data/ko --tokens 1000000 --held-out ...
    uv run python -m qwen4_cutile.training check --data data/ko
    uv run python -m qwen4_cutile.training train --data data/ko --out models/dflash2-ko

`prompts` and `collect` load the main model, `check` and `train` only the draft model. Each takes most of the GPU.
"""

import argparse
import logging

from qwen4_cutile.server import logs


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m qwen4_cutile.training", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def command(name, text):
        c = sub.add_parser(name, help=text, description=text, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        c.add_argument("--model", default="models/Qwen4-35B-A3B", help="directory of the main model")
        c.add_argument("--draft-model", default="models/Qwen4-35B-A3B-Dflash2", help="directory of the draft model to begin with")
        return c
    c = command("prompts", "let the main model write prompts, mostly in Korean")
    c.add_argument("--out", required=True, help="file to add to, a JSON string per line")
    c.add_argument("--count", type=int, default=2000, help="prompts in the file in the end")
    c.add_argument("--held-out", help="JSON file with prompts to keep away from")
    c.add_argument("--others", type=float, default=0.15, help="share of requests for English, code and maths")
    c.add_argument("--seed", type=int, default=0)
    c = command("collect", "answer prompts and store tokens, hidden states and likely tokens (4.3 KB per token)")
    c.add_argument("--prompts", required=True, help="file with a JSON string per line")
    c.add_argument("--out", required=True, help="directory to add to")
    c.add_argument("--tokens", type=int, default=1_000_000, help="tokens of answers in the directory in the end")
    c.add_argument("--max-tokens", type=int, default=1024, help="per answer")
    c.add_argument("--reasoning", type=float, default=0.0, help="share of the answers with reasoning")
    c.add_argument("--held-out", help="JSON file with prompts to leave out")
    c = command("check", "compare the training pass with serving's draft model on collected data")
    c.add_argument("--data", required=True)
    c = command("train", "train, and save the best moving average of the weights")
    c.add_argument("--data", required=True)
    c.add_argument("--out", help="directory for the trained model")
    c.add_argument("--epochs", type=float, default=1.0)
    c.add_argument("--steps", type=int, help="updates, instead of --epochs")
    c.add_argument("--lr", type=float, default=3e-5)
    c.add_argument("--table-lr", type=float, default=1e-5, help="learning rate of the selector's tables")
    c.add_argument("--blocks", type=int, default=256, help="positions per batch")
    c.add_argument("--accumulate", type=int, default=4, help="batches per update")
    c.add_argument("--warmup", type=int, default=50, help="updates")
    c.add_argument("--floor", type=float, default=0.1, help="least weight of a draft that is rarely reached")
    c.add_argument("--selector-share", type=float, default=1.0, help="weight of the selector's loss")
    c.add_argument("--pull", type=float, default=0.0, help="decay towards the weights before training")
    c.add_argument("--decay", type=float, default=0.998, help="of the moving average")
    c.add_argument("--every", type=int, default=100, help="updates between validations")
    c.add_argument("--limit", type=int, help="train on this many answers only")
    c.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    logs.setup("info")
    log = logging.getLogger("qwen4_cutile.training")

    if a.command in ("prompts", "collect"):
        from qwen4_cutile.training import collect as C
        exclude = C.held_out(a.held_out) if a.held_out else []
        source = C.Source(a.model, a.draft_model)
        try:
            if a.command == "prompts":
                C.write_prompts(source, a.out, a.count, exclude, a.seed, a.others)
            else:
                C.collect(source, a.prompts, a.out, a.tokens, a.max_tokens, exclude, a.reasoning)
        finally:
            source.close()
        return
    from qwen4_cutile.training import train as T
    from qwen4_cutile.training.data import Dataset
    model = T.load_model(a.model, a.draft_model, train=a.command == "train")
    data = Dataset(a.data, model.H, model.window)
    if a.command == "check":
        log.info("the same drafts as serving: %s", T.show(T.compare(model, data, a.draft_model, model.embed)))
        return
    samples = data.split(False)[: a.limit]
    T.train(model, data, a.out, epochs=a.epochs, steps=a.steps, lr=a.lr, table_lr=a.table_lr, blocks=a.blocks, accumulate=a.accumulate,
            warmup=a.warmup, floor=a.floor, selector_share=a.selector_share, pull=a.pull, decay=a.decay, every=a.every,
            samples=samples, seed=a.seed)


if __name__ == "__main__":
    main()
