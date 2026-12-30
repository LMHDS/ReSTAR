"""Packed exact-block masks shared by the two CFG halves."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

DEFAULT_BLOCK = 64


@dataclass
class GroupRoutes:
    """One 32-bit word per 32 key blocks for each query block and head."""

    packed_exact: torch.Tensor
    num_kv_blocks: int
    block_size: int = DEFAULT_BLOCK
    source: str = ""

    def __post_init__(self):
        mask = self.packed_exact
        if self.block_size != DEFAULT_BLOCK:
            raise ValueError("OSR requires 64-token blocks")
        if (
            mask.dtype != torch.int32
            or mask.ndim != 3
            or mask.shape[-1] != (self.num_kv_blocks + 31) // 32
        ):
            raise ValueError("Expected int32 [query blocks, heads, ceil(key blocks / 32)]")

    @property
    def num_q_blocks(self) -> int:
        return self.packed_exact.shape[0]

    @property
    def n_groups(self) -> int:
        return self.packed_exact.shape[1]

    @property
    def density(self) -> float:
        """Choose compact or full cache staging without expanding the mask."""
        x = self.packed_exact.to(torch.int64) & 0xFFFFFFFF
        x = x - ((x >> 1) & 0x55555555)
        x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
        x = (x + (x >> 4)) & 0x0F0F0F0F
        x = x + (x >> 8)
        x = x + (x >> 16)
        return int((x & 0x3F).sum()) / max(
            self.n_groups * self.num_q_blocks * self.num_kv_blocks, 1
        )

    @property
    def kv_len(self) -> int:
        return self.num_kv_blocks * self.block_size

    def slice_queries(self, m0: int, m1: int) -> "GroupRoutes":
        return GroupRoutes(
            self.packed_exact[m0:m1].contiguous(), self.num_kv_blocks, self.block_size, self.source
        )


def concat_packed_group_routes(
    left: GroupRoutes, right: GroupRoutes, *, source: str = "visual"
) -> GroupRoutes:
    """Concatenate two packed KV-column spaces without expanding bool masks."""
    if left.packed_exact is None or right.packed_exact is None:
        raise ValueError("packed source fusion requires packed_exact routes")
    if (
        left.num_q_blocks != right.num_q_blocks
        or left.n_groups != right.n_groups
        or left.block_size != right.block_size
    ):
        raise ValueError("packed source routes have incompatible query/head/block axes")
    na, nb = left.num_kv_blocks, right.num_kv_blocks

    def concat_plane(a, b):
        total_words = (na + nb + 31) // 32
        out = torch.zeros((*a.shape[:-1], total_words), device=a.device, dtype=torch.int64)
        au = a.to(torch.int64) & 0xFFFFFFFF
        bu = b.to(torch.int64) & 0xFFFFFFFF
        wa, shift = na // 32, na % 32
        full_a_words = (na + 31) // 32
        out[..., :full_a_words] |= au
        if shift == 0:
            out[..., wa : wa + bu.shape[-1]] |= bu
        else:
            out[..., wa : wa + bu.shape[-1]] |= (bu << shift) & 0xFFFFFFFF
            spill = bu >> (32 - shift)
            nspill = min(spill.shape[-1], total_words - wa - 1)
            if nspill:
                out[..., wa + 1 : wa + 1 + nspill] |= spill[..., :nspill]
        return out.to(torch.int32).contiguous()

    out = concat_plane(left.packed_exact, right.packed_exact)
    return GroupRoutes(out, na + nb, left.block_size, source)


@triton.jit
def _slice_packed_group_columns_kernel(
    packed,
    output,
    source_words,
    output_words,
    base_word,
    rows,
    shift: tl.constexpr,
    tail_mask: tl.constexpr,
    BLOCK_WORDS: tl.constexpr,
):
    word = tl.program_id(0) * BLOCK_WORDS + tl.arange(0, BLOCK_WORDS)
    row = tl.program_id(1)
    valid = (row < rows) & (word < output_words)
    source = row * source_words + base_word + word
    low = tl.load(packed + source, mask=valid, other=0).to(tl.uint32)
    if shift:
        high = tl.load(
            packed + source + 1,
            mask=valid & (base_word + word + 1 < source_words),
            other=0,
        ).to(tl.uint32)
        value = (low >> shift) | (high << (32 - shift))
    else:
        value = low
    if tail_mask:
        value = tl.where(word == output_words - 1, value & tail_mask, value)
    tl.store(output + row * output_words + word, value, mask=valid)


def slice_packed_group_columns(packed: torch.Tensor, start: int, length: int) -> torch.Tensor:
    """Slice packed exact bits without materialising a dense boolean mask.

    ``packed`` is [MB,H,words] and the result covers columns
    ``[start:start+length]`` in the same layout. Arbitrary non-word-aligned
    source offsets are supported.
    """
    if packed.dtype != torch.int32 or packed.ndim != 3:
        raise ValueError("packed must be int32 [MB,H,words]")
    if start < 0 or length < 1 or start + length > packed.shape[-1] * 32:
        raise ValueError("packed column slice is out of range")
    words = (length + 31) // 32
    base, shift = divmod(int(start), 32)
    tail = length & 31
    tail_mask = (1 << tail) - 1 if tail else 0
    out = torch.empty((*packed.shape[:-1], words), device=packed.device, dtype=torch.int32)
    rows = packed.shape[0] * packed.shape[1]
    _slice_packed_group_columns_kernel[(triton.cdiv(words, 128), rows)](
        packed,
        out,
        packed.shape[-1],
        words,
        base,
        rows,
        shift=shift,
        tail_mask=tail_mask,
        BLOCK_WORDS=128,
        num_warps=4,
        num_stages=1,
    )
    return out


def routes_from_packed_group_mask(
    packed: torch.Tensor, *, num_kv_blocks: int, block_size: int = DEFAULT_BLOCK, source: str = ""
):
    return GroupRoutes(packed, num_kv_blocks, block_size, source)
