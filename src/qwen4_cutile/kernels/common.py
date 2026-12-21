PAD = 16  # cuTile specializes kernels on dims being 1 / multiple of 16 / other: pad to one class


def pad16(n: int) -> int:
    return max(PAD, -(-int(n) // PAD) * PAD)


def next_pow2(n: int) -> int:
    return 1 << (int(n) - 1).bit_length()
