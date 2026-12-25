# SPDX-License-Identifier: Apache-2.0
"""Selected-row gather and eager Decode layout for QSA INT8 C8 HiSparse."""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.models.qwen4_exp.c8_formats import (
    INT8_C8_SCALE_BYTES,
    QSAKVCacheFormat,
    qsa_c8_row_width,
)
from vllm_ascend.ops.triton.qwen4_exp.qsa_layout import (
    GBSA_COMPRESS_RATIO,
    GBSA_PAGE_SIZE,
    GBSA_RESIDUAL_TOKENS,
)

_INT8_C8_DECODE_GROUPS = 512
_INT8_C8_LAYOUT_TILE_GROUPS = 128
# Below 2^22 pages, fp32 reciprocal division has |q_approx - q_exact| <= 1 for
# every valid physical ID (page_stride >= 128), so one correction step is exact.
_FAST_RECIP_MAX_PAGES = 1 << 22


@triton.jit(do_not_specialize=["num_queries", "source_rows"])
def _gather_qsa_int8_c8_pages_kernel(
    source_i32_ptr,
    row_ids_ptr,
    keys_i32_ptr,
    values_i32_ptr,
    key_scale_bits_ptr,
    num_queries,
    source_rows,
    source_page_stride_i32,
    row_ids_stride,
    SOURCE_PAGE_SIZE: tl.constexpr,
    SELECTED_ROWS: tl.constexpr,
    PADDED_ROWS: tl.constexpr,
    HEAD_DIM_I32: tl.constexpr,
    ROW_I32: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    query = row // PADDED_ROWS
    lane = row % PADDED_ROWS
    src = tl.load(row_ids_ptr + query * row_ids_stride + lane, (query < num_queries) & (lane < SELECTED_ROWS), -1)
    # Match the ordinary gather's padding convention. GBSA masks those rows.
    src = tl.maximum(src, 0).to(tl.int64)
    src_offset = src // SOURCE_PAGE_SIZE * source_page_stride_i32 + src % SOURCE_PAGE_SIZE * ROW_I32
    valid = (query < num_queries) & (src < source_rows)
    scale_bits = tl.load(source_i32_ptr + src_offset + 2 * HEAD_DIM_I32, valid, 0)
    tl.store(key_scale_bits_ptr + row, scale_bits, valid)

    dim = tl.arange(0, HEAD_DIM_I32)
    src_kv = src_offset[:, None] + dim[None, :]
    dst_kv = row.to(tl.int64)[:, None] * HEAD_DIM_I32 + dim[None, :]
    key = tl.load(source_i32_ptr + src_kv, valid[:, None], 0)
    tl.store(keys_i32_ptr + dst_kv, key, valid[:, None])
    value = tl.load(source_i32_ptr + src_kv + HEAD_DIM_I32, valid[:, None], 0)
    tl.store(values_i32_ptr + dst_kv, value, valid[:, None])


def supports_qsa_int8_c8_packed_pages(packed: torch.Tensor, head_dim: int) -> bool:
    """Check the opaque physical cache for the native single-head page gather."""
    if (
        not HAS_TRITON
        or packed.device.type != "npu"
        or head_dim != 256
        or packed.dtype not in (torch.bfloat16, torch.uint8)
        or packed.ndim != 3
        or packed.shape[1] != GBSA_PAGE_SIZE
        or packed.stride(-1) != 1
        or not packed.shape[0]
    ):
        return False
    row_bytes = qsa_c8_row_width(QSAKVCacheFormat.INT8_C8, 1, head_dim)
    element_size = packed.element_size()
    return (
        packed.shape[-1] * element_size == row_bytes
        and packed.stride(1) * element_size == row_bytes
        and packed.stride(0) * element_size % INT8_C8_SCALE_BYTES == 0
        and packed.storage_offset() * element_size % INT8_C8_SCALE_BYTES == 0
    )


def try_gather_qsa_int8_c8_pages(
    packed: torch.Tensor, row_ids: torch.Tensor, pages_per_query: int, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Gather virtual row IDs directly into single-head INT8 native GBSA pages."""
    page_size = GBSA_PAGE_SIZE
    if (
        not supports_qsa_int8_c8_packed_pages(packed, head_dim)
        or row_ids.device != packed.device
        or row_ids.dtype != torch.int32
        or row_ids.ndim != 2
        or row_ids.stride(1) != 1
        or not row_ids.shape[0]
        or not 0 < row_ids.shape[1] <= pages_per_query * page_size
    ):
        return None

    row_bytes = packed.shape[-1] * packed.element_size()
    page_stride = packed.stride(0) * packed.element_size()
    pages = row_ids.shape[0] * pages_per_query
    keys = packed.new_empty((pages, page_size, 1, head_dim), dtype=torch.int8)
    values = torch.empty_like(keys)
    scales = packed.new_empty((pages, 1, page_size), dtype=torch.float32)
    block_rows = 32
    _gather_qsa_int8_c8_pages_kernel[(triton.cdiv(pages * page_size, block_rows),)](
        packed.view(torch.int32),
        row_ids,
        keys.view(torch.int32),
        values.view(torch.int32),
        scales.view(torch.int32),
        row_ids.shape[0],
        packed.shape[0] * page_size,
        page_stride // INT8_C8_SCALE_BYTES,
        row_ids.stride(0),
        SOURCE_PAGE_SIZE=page_size,
        SELECTED_ROWS=row_ids.shape[1],
        PADDED_ROWS=pages_per_query * page_size,
        HEAD_DIM_I32=head_dim // INT8_C8_SCALE_BYTES,
        ROW_I32=row_bytes // INT8_C8_SCALE_BYTES,
        BLOCK_ROWS=block_rows,
        multibuffer=False,
    )
    return keys, values, scales


@triton.jit
def _qsa_c8_virtual_row(physical, source_pages, page_stride, inv_stride_f32, USE_F32_DIV: tl.constexpr, PAGE_SIZE: tl.constexpr):
    safe = tl.maximum(physical, 0)
    if USE_F32_DIV:
        page = (safe.to(tl.float32) * inv_stride_f32).to(tl.int32)
        rem = safe - page * page_stride
        page = tl.where(rem >= page_stride, page + 1, tl.where(rem < 0, page - 1, page))
        rem = safe - page * page_stride
        page = tl.where(rem >= page_stride, page + 1, tl.where(rem < 0, page - 1, page))
        offset = safe - page * page_stride
    else:
        page = safe // page_stride
        offset = safe % page_stride
    return tl.where((physical >= 0) & (page < source_pages) & (offset < PAGE_SIZE), page * PAGE_SIZE + offset, -1)


@triton.jit
def _qsa_c8_tail_row(offset, first, second, third, tail_count):
    value = tl.where(offset == 0, first, tl.where(offset == 1, second, third))
    return tl.where((offset >= 0) & (offset < tail_count), value, -1)


@triton.jit(do_not_specialize=["source_pages", "page_stride", "inv_stride_f32", "physical_stride"])
def _prepare_qsa_int8_c8_decode_layout_kernel(
    physical_ptr,
    virtual_ptr,
    compact_ptr,
    lengths_ptr,
    table_ptr,
    requests_ptr,
    positions_ptr,
    bounds_ptr,
    source_pages,
    page_stride,
    inv_stride_f32,
    physical_stride,
    USE_F32_DIV: tl.constexpr,
    GROUPS: tl.constexpr,
    TILE_G: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PRIVATE_PAGES: tl.constexpr,
    TABLE_TILE: tl.constexpr,
):
    query = tl.program_id(0)
    tg = tl.arange(0, TILE_G)
    lane = tl.arange(0, GROUP_SIZE)
    group_width: tl.constexpr = GROUPS * GROUP_SIZE
    tail_width: tl.constexpr = GROUP_SIZE - 1
    logical_width: tl.constexpr = group_width + tail_width
    compact_width: tl.constexpr = GROUPS + tail_width
    row = physical_ptr + query * physical_stride
    virtual_row = virtual_ptr + query * logical_width
    compact_row = compact_ptr + query * compact_width
    tile_cols = tg[:, None] * GROUP_SIZE + lane[None, :]

    # Process 128-group tiles so full-valid tiles emit contiguous vector stores
    # (avoiding 2D indirect scatter stores on arch22) and fit comfortably in UB.
    out_pos = 0
    for g0 in range(0, GROUPS, TILE_G):
        source = tl.load(row + g0 * GROUP_SIZE + tile_cols)
        virtual = _qsa_c8_virtual_row(source, source_pages, page_stride, inv_stride_f32, USE_F32_DIV, PAGE_SIZE)
        valid_group = tl.min((virtual >= 0).to(tl.int32), 1)
        tile_valid = tl.sum(valid_group, 0)
        if tile_valid == TILE_G:
            tl.store(virtual_row + out_pos * GROUP_SIZE + tile_cols, virtual)
            tl.store(compact_row + out_pos + tg, out_pos + tg)
            out_pos += TILE_G
        elif tile_valid > 0:
            has_holes = tl.sum(((tg < tile_valid) & (valid_group == 0)).to(tl.int32), 0) > 0
            if not has_holes:
                tl.store(virtual_row + out_pos * GROUP_SIZE + tile_cols, virtual, mask=tg[:, None] < tile_valid)
                tl.store(compact_row + out_pos + tg, out_pos + tg, mask=tg < tile_valid)
            else:
                prefix = tl.cumsum(valid_group, 0)
                dest = out_pos + prefix - 1
                tl.store(
                    virtual_row + dest[:, None] * GROUP_SIZE + lane[None, :],
                    virtual,
                    mask=valid_group[:, None] != 0,
                )
                tl.store(compact_row + dest, dest, mask=valid_group != 0)
            out_pos += tile_valid

    group_count = out_pos
    t0 = _qsa_c8_virtual_row(
        tl.load(row + group_width), source_pages, page_stride, inv_stride_f32, USE_F32_DIV, PAGE_SIZE
    )
    t1 = _qsa_c8_virtual_row(
        tl.load(row + group_width + 1), source_pages, page_stride, inv_stride_f32, USE_F32_DIV, PAGE_SIZE
    )
    t2 = _qsa_c8_virtual_row(
        tl.load(row + group_width + 2), source_pages, page_stride, inv_stride_f32, USE_F32_DIV, PAGE_SIZE
    )
    v0, v1, v2 = t0 >= 0, t1 >= 0, t2 >= 0
    tail_count = v0.to(tl.int32) + v1.to(tl.int32) + v2.to(tl.int32)
    first = tl.where(v0, t0, tl.where(v1, t1, t2))
    second = tl.where(v0 & v1, t1, t2)
    tail_start = group_count * GROUP_SIZE
    tail_values = _qsa_c8_tail_row(lane, first, second, t2, tail_count)

    # Fill invalid suffix [group_count .. GROUPS) in compact and virtual, and
    # attach residual tail tokens immediately after the last valid group.
    if group_count < GROUPS:
        neg_g = tl.full((TILE_G,), -1, dtype=tl.int32)
        neg_v = tl.full((TILE_G, GROUP_SIZE), -1, dtype=tl.int32)
        for g0 in range(0, GROUPS, TILE_G):
            if g0 + TILE_G > group_count:
                g_idx = g0 + tg
                inv_mask = g_idx >= group_count
                tl.store(compact_row + g_idx, neg_g, mask=inv_mask)
                tl.store(virtual_row + g0 * GROUP_SIZE + tile_cols, neg_v, mask=inv_mask[:, None])
        tl.store(virtual_row + tail_start + lane, tail_values, mask=lane < GROUP_SIZE)
        tl.store(virtual_row + group_width + lane, -1, mask=lane < tail_width)
    else:
        tl.store(virtual_row + group_width + lane, tail_values, mask=lane < tail_width)

    tl.store(compact_row + GROUPS + lane, tl.where(lane < tail_count, tail_start + lane, -1), mask=lane < tail_width)
    length = tail_start + tail_count
    tl.store(lengths_ptr + query, length)
    tl.store(positions_ptr + query, length - 1)
    tl.store(requests_ptr + query, query)
    tl.store(bounds_ptr + query, query.to(tl.int64))
    if query == 0:
        tl.store(bounds_ptr + tl.num_programs(0), tl.num_programs(0).to(tl.int64))
    page = tl.arange(0, TABLE_TILE)
    tl.store(table_ptr + query * PRIVATE_PAGES + page, query * PRIVATE_PAGES + page, mask=page < PRIVATE_PAGES)


def supports_qsa_int8_c8_decode_layout(
    physical: torch.Tensor, source_pages: int, page_tokens: int, page_stride: int
) -> bool:
    """Check whether resolved IDs can use the group-preserving Decode layout kernel."""
    width = _INT8_C8_DECODE_GROUPS * GBSA_COMPRESS_RATIO + GBSA_RESIDUAL_TOKENS
    return (
        HAS_TRITON
        and physical.device.type == "npu"
        and physical.dtype == torch.int32
        and physical.ndim == 2
        and physical.shape[0] > 0
        and physical.shape[1] == width
        and physical.stride(1) == 1
        and page_tokens == GBSA_PAGE_SIZE
        and 0 < source_pages <= torch.iinfo(torch.int32).max // page_tokens
        and page_tokens <= page_stride <= torch.iinfo(torch.int32).max
    )


def try_prepare_qsa_int8_c8_decode_layout(
    physical: torch.Tensor, lengths: torch.Tensor, source_pages: int, page_tokens: int, page_stride: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Prepare stable, group-preserving virtual IDs and private GBSA page metadata."""
    groups = _INT8_C8_DECODE_GROUPS
    group_size = GBSA_COMPRESS_RATIO
    tail_size = GBSA_RESIDUAL_TOKENS
    width = groups * group_size + tail_size
    if (
        not supports_qsa_int8_c8_decode_layout(physical, source_pages, page_tokens, page_stride)
        or lengths.shape != (physical.shape[0],)
        or lengths.stride(0) != 1
        or lengths.dtype != torch.int32
        or lengths.device != physical.device
    ):
        return None
    queries = physical.shape[0]
    pages_per_query = triton.cdiv(width, page_tokens)
    virtual = physical.new_empty((queries, width))
    compact = physical.new_empty((queries, groups + tail_size))
    table = physical.new_empty((queries, pages_per_query))
    request_ids = physical.new_empty((queries,))
    positions = physical.new_empty((queries,))
    bounds = physical.new_empty((queries + 1,), dtype=torch.int64)
    use_f32_div = source_pages < _FAST_RECIP_MAX_PAGES
    _prepare_qsa_int8_c8_decode_layout_kernel[(queries,)](
        physical,
        virtual,
        compact,
        lengths,
        table,
        request_ids,
        positions,
        bounds,
        source_pages,
        page_stride,
        1.0 / float(page_stride),
        physical.stride(0),
        USE_F32_DIV=use_f32_div,
        GROUPS=groups,
        TILE_G=_INT8_C8_LAYOUT_TILE_GROUPS,
        GROUP_SIZE=group_size,
        PAGE_SIZE=page_tokens,
        PRIVATE_PAGES=pages_per_query,
        TABLE_TILE=triton.next_power_of_2(pages_per_query),
        multibuffer=False,
    )
    return virtual, compact, table, request_ids, positions, bounds


__all__ = [
    "supports_qsa_int8_c8_decode_layout",
    "supports_qsa_int8_c8_packed_pages",
    "try_gather_qsa_int8_c8_pages",
    "try_prepare_qsa_int8_c8_decode_layout",
]
