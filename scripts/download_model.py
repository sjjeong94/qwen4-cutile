"""Download a Hugging Face model into models/<name>.

Usage:
    uv run python scripts/download_model.py                       # Qwen/Qwen4-35B-A3B
    uv run python scripts/download_model.py qwen4-35b-a3b-dflash2 # its DFlash2 draft model (the server does not use it yet)
    uv run python scripts/download_model.py --repo-id Org/Model   # other model
    uv run python scripts/download_model.py --dry-run             # list files only

Gated/private models: set HF_TOKEN or run `uv run hf auth login` first.
"""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
MODELS = {   # short name -> HF repo id
    "qwen4-35b-a3b": "Qwen/Qwen4-35B-A3B",
    "qwen4-35b-a3b-dflash2": "RadixArk/Qwen4-35B-A3B-Dflash2",
}
DEFAULT_REPO = MODELS["qwen4-35b-a3b"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", nargs="?", choices=sorted(MODELS), help="short model name (default: qwen4-35b-a3b)")
    p.add_argument("--repo-id", default=None, help=f"HF repo id (default: {DEFAULT_REPO})")
    p.add_argument("--revision", default=None, help="branch, tag or commit (default: main)")
    p.add_argument("--out", type=Path, default=None, help="target dir (default: models/<model name>)")
    p.add_argument("--dry-run", action="store_true", help="show what would be downloaded")
    args = p.parse_args()
    if args.model and args.repo_id:
        p.error("give a model name or --repo-id, not both")
    args.repo_id = args.repo_id or MODELS[args.model or "qwen4-35b-a3b"]

    out = args.out or ROOT / "models" / args.repo_id.split("/")[-1]

    result = snapshot_download(
        repo_id=args.repo_id,
        revision=args.revision,
        local_dir=out,
        dry_run=args.dry_run,
    )

    if args.dry_run:
        todo = [f for f in result if f.will_download]
        total = sum(f.file_size for f in todo)
        for f in result:
            mark = "+" if f.will_download else "="
            print(f"  {mark} {f.filename} ({f.file_size / 1e6:,.1f} MB)")
        print(f"{len(todo)}/{len(result)} files to download, {total / 1e9:.2f} GB -> {out}")
    else:
        print(f"Downloaded {args.repo_id} -> {result}")


if __name__ == "__main__":
    main()
