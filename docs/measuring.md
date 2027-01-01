# Measuring

How the numbers in these documents were made, and how to make comparable ones.

## The machine

RTX 5060 Ti 16 GB (448 GB/s), PCIe 4.0 x8 (12.6 GB/s host to GPU, measured), Core i5-14400F, 32 GB of RAM. All numbers are from
this one machine.

## Reading the numbers

Each compares before and after *that* change, with the code, prompts and cache state of its time, so numbers from different sections
cannot be compared or added up. Throughput depends strongly on the prompts: they decide the expert cache's hit rate and how many
drafts are accepted.

### Words

- **Simulated**: the real scheduler or expert cache with a fake model, or recorded routing. It counts tokens and misses, not time.
- **Synthetic**: GPU time with the real int4 experts but random dense weights.

## Before measuring

Look at two things that make numbers worthless without an error:

- **The PCIe link.** On December 28 it had got stuck at 2.5 instead of 16 GT/s until the next boot. While the server computes an
  answer, this has to say 4 (idle it is always 1): `nvidia-smi --query-gpu=pcie.link.gen.current --format=csv`
- **The desktop.** With 275 instead of 118 MiB of GPU memory in use before the start, one request had 124 instead of 134
  tok/s with the same code. The 100 expert slots less explain 1 of the 10; the rest is probably the desktop drawing.

## Which benchmark

Measure before and after each change. Each loads the model, so stop the server first. How to run them: [README](../README.md#benchmarks).

| Script | What it measures |
|---|---|
| `bench/run.py` | the engine: time to the first token and decode speed on fixed prompts, and whether the output is the same |
| `bench/serving.py` | documents, chats in turns, and streams next to a prompt |
| `bench/profile_decode.py` | time per kernel of a decode step |
| `bench/drafts.py` | where the DFlash2 model fails, and simulated tokens per step |
| `bench/draft_speed.py` | real speed of draft models against each other and the MTP, and against the share of accepted drafts |
| `bench/eval.py` | how often the model answers right, see [evaluation.md](evaluation.md) |
