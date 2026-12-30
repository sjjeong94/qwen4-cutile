import cuda.tile as ct

PAD = 16  # cuTile specializes kernels on dims being 1 / multiple of 16 / other: pad to one class


@ct.function
def rope_position(p3, fi, SH: ct.Constant[int], SW: ct.Constant[int]):
    """Interleaved M-RoPE: the component of p3 = (t, h, w) that frequency fi turns by: h (fi % 3 == 1, fi < SH), w
    (fi % 3 == 2, fi < SW) or t. Text tokens have t == h == w."""
    pt, ph, pw = p3
    return ct.where(((fi % 3) == 1) & (fi < SH), ph, ct.where(((fi % 3) == 2) & (fi < SW), pw, pt))


def pad16(n: int) -> int:
    return max(PAD, -(-int(n) // PAD) * PAD)


def next_pow2(n: int) -> int:
    return 1 << (int(n) - 1).bit_length()
