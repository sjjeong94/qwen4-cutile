"""KV cache sizing checks (host-side, no GPU)."""


def fit_max_model_len(max_model_len: int, num_kv_blocks: int, block_size: int) -> int:
    """Longest sequence a single request can hold.

    One request may use the whole block pool (others are preempted to make room),
    so the context can never exceed the pool, whatever --max-model-len says.
    """
    return min(max_model_len, num_kv_blocks * block_size)


def kv_room_hints(config) -> list[str]:
    """Server flags that would free memory for the KV cache, most effective first."""
    hints = []
    if (config.gpu_memory_utilization or 1) < 0.95:
        hints.append("--gpu-memory-utilization 0.95")
    if config.kv_cache_dtype == "bf16":
        hints.append("--kv-cache-dtype fp8 or nvfp4 (1.8 or 2.6 times the tokens)")
    if config.max_num_seqs > 4:
        hints.append("--max-num-seqs 4")
    if config.prefix_cache_slots > 2:
        hints.append("--prefix-cache-slots 2")
    hints.append("a smaller model")
    return hints
