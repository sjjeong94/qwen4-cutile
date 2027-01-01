"""Fine-tuning of the DFlash2 draft model (model/dflash2.py), with cuTile kernels and the runtime only.

    python -m qwen4_cutile.training prompts | collect | check | train        (see __main__.py)

Serving does not import this package. It uses serving's kernels, runtime and, to collect data, its engine.
"""
