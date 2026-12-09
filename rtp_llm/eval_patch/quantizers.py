# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Training-aligned SM100 real quantization packers and Triton kernels for RTP-LLM.

Numerical definitions match ``src/megatron/bridge/peft/qat_quantizers.py`` and
``src/megatron/bridge/models/deepseek_v41/attention.py`` bit-for-bit:

* Ordinary & shared linear weights: single-pass 128x128 block E4M3 with UE8M0 power-of-2
  scale ``2 ** ceil(log2(max(amax, 1e-4) / 448.0))`` and reciprocal multiply.
* Routed MoE experts (``nvfp4_mega_fp8``): DeepGEMM 2.8.2 ``nvfp4_nvfp4_mega_moe``
  format — independent FP32 GSF per gate / up (``split_gate_up=True``) and per down
  expert (``max(amax, 1e-30) / 2688.0``), 16-element UE4M3 scales clamped to
  ``[1/512, 448]``, and round-to-nearest-even E2M1 nibbles packed in ``[gate, up]`` order.
* Routed MoE FC1 activation staging: fused CUDA-graph-safe Triton packer producing
  bit-exact ``SymmBufferNVFP4`` (``x``, ``x_sf``, ``x_gsf``) matching
  ``deep_gemm.utils.per_token_cast_to_nvfp4`` and Megatron-Bridge ``mega_nvfp4_fc1_activation``.
* DeepSeek-V4.1 Epoch-1 FP8 Global KV (528 B/token): 512-byte E4M3 payload + 16-byte
  UE8M0 block-32 scale matching ``dsv41_fp8_block32_ue8m0_act`` and RTP-LLM SWA 528B format.
"""

from __future__ import annotations

from typing import Any

import torch


try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


FP8_E4M3_MAX = 448.0
FP8_BLOCK128_EPS = 1.0e-4
NVFP4_E2M1_MAX = 6.0
NVFP4_E4M3_MIN = 2.0**-9  # 1 / 512 = 0.001953125
NVFP4_E4M3_MAX = 448.0
NVFP4_GSF_DENOM = NVFP4_E2M1_MAX * NVFP4_E4M3_MAX  # 2688.0
NVFP4_BLOCK_SIZE = 16
FP8_KV_528_HEAD_DIM = 512
FP8_KV_528_BLOCK = 32
FP8_KV_528_ENTRY_BYTES = FP8_KV_528_HEAD_DIM + (FP8_KV_528_HEAD_DIM // FP8_KV_528_BLOCK)  # 528


def _e8m0_dtype() -> torch.dtype:
    return getattr(torch, "float8_e8m0fnu", torch.uint8)


def _float32_pow2_to_e8m0(scale_f32: torch.Tensor) -> torch.Tensor:
    """Encode exact power-of-two FP32 scales into ``float8_e8m0fnu`` (or uint8 exponent bytes)."""
    e8m0 = _e8m0_dtype()
    if e8m0 is not torch.uint8:
        return scale_f32.to(e8m0)
    return ((scale_f32.view(torch.int32) >> 23) & 0xFF).to(torch.uint8)


def _e8m0_to_float32(scale: torch.Tensor) -> torch.Tensor:
    """Decode ``float8_e8m0fnu`` or raw uint8 UE8M0 exponent bytes into FP32."""
    if scale.dtype == torch.uint8:
        exp = scale.to(torch.int32)
        bits = torch.where(exp == 0, torch.full_like(exp, 0x00400000), exp << 23)
        return bits.view(torch.float32)
    return scale.float()


@torch.no_grad()
def quantize_fp8_block128_ue8m0(
    weight: torch.Tensor,
    *,
    block_size: int = 128,
    eps: float = FP8_BLOCK128_EPS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass 128x128 UE8M0 FP8 weight quantization matching Megatron-Bridge QAT.

    Args:
        weight: 2D BF16/FP16/FP32 weight tensor of shape ``[N, K]``.
        block_size: Square block size (default ``128``).
        eps: Lower clamp on block absmax (default ``1e-4``).

    Returns:
        Tuple ``(w_fp8, s_ue8m0)`` where ``w_fp8`` has shape ``[N, K]`` (``float8_e4m3fn``)
        and ``s_ue8m0`` has shape ``[ceil(N/block_size), ceil(K/block_size)]`` (``float8_e8m0fnu``).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    n, k = int(weight.shape[0]), int(weight.shape[1])
    n_pad = ((n + block_size - 1) // block_size) * block_size
    k_pad = ((k + block_size - 1) // block_size) * block_size

    w_f32 = weight.float()
    if n_pad != n or k_pad != k:
        padded = torch.zeros((n_pad, k_pad), dtype=torch.float32, device=weight.device)
        padded[:n, :k] = w_f32
    else:
        padded = w_f32

    nb, kb = n_pad // block_size, k_pad // block_size
    blocks = padded.view(nb, block_size, kb, block_size)
    amax = blocks.abs().amax(dim=(1, 3), keepdim=True).clamp(min=eps)
    scale_f32 = torch.exp2(torch.ceil(torch.log2(amax / FP8_E4M3_MAX)))
    q = (blocks * scale_f32.reciprocal()).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    w_fp8 = q.view(n_pad, k_pad)[:n, :k].contiguous()
    s_ue8m0 = _float32_pow2_to_e8m0(scale_f32.squeeze(1).squeeze(2).contiguous()).contiguous()
    return w_fp8, s_ue8m0


@torch.no_grad()
def dequantize_fp8_block128_ue8m0(
    w_fp8: torch.Tensor,
    s_ue8m0: torch.Tensor,
    *,
    block_size: int = 128,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize 128x128 UE8M0 FP8 weight + scale back to ``out_dtype`` (for tests/reference)."""
    n, k = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    scale_f32 = _e8m0_to_float32(s_ue8m0)
    scale_full = scale_f32.repeat_interleave(block_size, dim=0).repeat_interleave(block_size, dim=1)[:n, :k]
    return (w_fp8.float() * scale_full).to(out_dtype)


def nvfp4_global_scale(amax: torch.Tensor) -> torch.Tensor:
    """Compute exact DeepGEMM / Megatron-Bridge FP32 global scale factor ``max(amax, 1e-30) / 2688``."""
    return amax.float().clamp(min=1.0e-30) / NVFP4_GSF_DENOM


@torch.no_grad()
def quantize_nvfp4_block16_torch(
    weight: torch.Tensor,
    *,
    global_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference PyTorch bit-exact NVFP4 block-16 packer matching DeepGEMM ``per_block_cast_to_nvfp4``.

    Args:
        weight: 2D tensor ``[rows, cols]`` with ``cols % 64 == 0``.
        global_scale: Optional precomputed FP32 scalar global scale factor.

    Returns:
        Tuple ``(packed_i8 [rows, cols//2], sf_i32 [rows, cols//64], gsf_f32 [])``.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    rows, cols = int(weight.shape[0]), int(weight.shape[1])
    if cols % 64 != 0:
        raise ValueError(f"NVFP4 packed layout requires cols % 64 == 0, got {cols}")
    vals = torch.nan_to_num(weight.float(), nan=0.0, posinf=0.0, neginf=0.0)
    gsf = (
        nvfp4_global_scale(vals.abs().amax())
        if global_scale is None
        else global_scale.to(device=weight.device, dtype=torch.float32).reshape(())
    )
    groups = vals.reshape(rows, cols // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE)
    block_amax = groups.abs().amax(dim=-1)
    raw_sf = (block_amax / NVFP4_E2M1_MAX) / gsf
    sf_fp8 = raw_sf.clamp(NVFP4_E4M3_MIN, NVFP4_E4M3_MAX).to(torch.float8_e4m3fn)
    sf_f32 = sf_fp8.float()

    inv_combined = (1.0 / gsf) / sf_f32
    scaled = (groups * inv_combined.unsqueeze(-1)).clamp(-NVFP4_E2M1_MAX, NVFP4_E2M1_MAX)
    mag = scaled.abs()
    codes = torch.zeros_like(mag, dtype=torch.uint8)
    for boundary, round_up in (
        (0.25, False),
        (0.75, True),
        (1.25, False),
        (1.75, True),
        (2.5, False),
        (3.5, True),
        (5.0, False),
    ):
        codes += (mag >= boundary if round_up else mag > boundary).to(torch.uint8)
    sign_bit = (vals < 0.0).reshape(rows, cols).to(torch.uint8) << 3
    codes = (codes.reshape(rows, cols) | sign_bit).reshape(rows, cols // 2, 2)
    packed_u8 = (codes[:, :, 0] & 0x0F) | ((codes[:, :, 1] & 0x0F) << 4)
    sf_i32 = sf_fp8.contiguous().view(torch.int32)
    return packed_u8.view(torch.int8).contiguous(), sf_i32.contiguous(), gsf


@torch.no_grad()
def quantize_nvfp4_per_token_torch(
    activations: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference PyTorch bit-exact per-token NVFP4 packer matching ``deep_gemm.per_token_cast_to_nvfp4``.

    Args:
        activations: 2D tensor ``[rows, cols]`` with ``cols % 64 == 0``.

    Returns:
        Tuple ``(packed_i8 [rows, cols//2], sf_i32 [rows, cols//64], gsf_f32 [rows])``.
    """
    if activations.ndim != 2:
        raise ValueError(f"Expected 2D activation tensor, got shape {tuple(activations.shape)}")
    rows, cols = int(activations.shape[0]), int(activations.shape[1])
    if cols % 64 != 0:
        raise ValueError(f"NVFP4 packed layout requires cols % 64 == 0, got {cols}")
    vals = torch.nan_to_num(activations.float(), nan=0.0, posinf=0.0, neginf=0.0)
    gsf = nvfp4_global_scale(vals.abs().amax(dim=-1))  # [rows]
    groups = vals.reshape(rows, cols // NVFP4_BLOCK_SIZE, NVFP4_BLOCK_SIZE)
    block_amax = groups.abs().amax(dim=-1)
    raw_sf = (block_amax / NVFP4_E2M1_MAX) / gsf.unsqueeze(-1)
    sf_fp8 = raw_sf.clamp(NVFP4_E4M3_MIN, NVFP4_E4M3_MAX).to(torch.float8_e4m3fn)
    sf_f32 = sf_fp8.float()

    inv_combined = (1.0 / gsf).unsqueeze(-1) / sf_f32
    scaled = (groups * inv_combined.unsqueeze(-1)).clamp(-NVFP4_E2M1_MAX, NVFP4_E2M1_MAX)
    mag = scaled.abs()
    codes = torch.zeros_like(mag, dtype=torch.uint8)
    for boundary, round_up in (
        (0.25, False),
        (0.75, True),
        (1.25, False),
        (1.75, True),
        (2.5, False),
        (3.5, True),
        (5.0, False),
    ):
        codes += (mag >= boundary if round_up else mag > boundary).to(torch.uint8)
    sign_bit = (vals < 0.0).reshape(rows, cols).to(torch.uint8) << 3
    codes = (codes.reshape(rows, cols) | sign_bit).reshape(rows, cols // 2, 2)
    packed_u8 = (codes[:, :, 0] & 0x0F) | ((codes[:, :, 1] & 0x0F) << 4)
    sf_i32 = sf_fp8.contiguous().view(torch.int32)
    return packed_u8.view(torch.int8).contiguous(), sf_i32.contiguous(), gsf.contiguous()


@torch.no_grad()
def dequantize_nvfp4_block16_torch(
    packed_i8: torch.Tensor,
    sf_i32: torch.Tensor,
    gsf: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Dequantize packed NVFP4 ``(packed_i8, sf_i32, gsf)`` back to ``out_dtype``."""
    bits = packed_i8.view(torch.uint8)
    codes = torch.stack((bits & 0x0F, (bits >> 4) & 0x0F), dim=-1).flatten(-2)
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        dtype=torch.float32,
        device=packed_i8.device,
    )
    vals = lut[(codes & 7).long()]
    vals = torch.where((codes & 8) != 0, -vals, vals)
    sf_fp8 = sf_i32.contiguous().view(torch.float8_e4m3fn).float()
    sf_full = sf_fp8.repeat_interleave(NVFP4_BLOCK_SIZE, dim=-1)
    return (vals * sf_full * gsf.float()).to(out_dtype)


@torch.no_grad()
def quantize_mega_nvfp4_experts(
    w1_gate: torch.Tensor,
    w3_up: torch.Tensor,
    w2_down: torch.Tensor,
    *,
    split_gate_up: bool = True,
    pack_for_deepgemm: bool = True,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Quantize local BF16 routed experts to DeepGEMM ``nvfp4_nvfp4_mega_moe`` layout.

    DeepGEMM ``nvfp4_nvfp4_mega_moe`` expects ``[gate, up]`` row ordering for L1
    (``w1`` first, ``w3`` second) with ``l1_gsf[e, 0]`` for gate and ``l1_gsf[e, 1]`` for up.

    Args:
        w1_gate: ``[E_local, inter, hidden]`` BF16 gate weights.
        w3_up: ``[E_local, inter, hidden]`` BF16 up weights.
        w2_down: ``[E_local, hidden, inter]`` BF16 down weights.
        split_gate_up: When ``True`` (``nvfp4_mega_fp8``), gate and up use independent
            per-expert FP32 global scales. When ``False`` (``nvfp4_fp8``), they share one GSF.
        pack_for_deepgemm: When ``True`` (default on SM100 CUDA), apply
            ``deep_gemm.transform_sf_into_required_layout`` and
            ``deep_gemm.transform_weights_for_mega_moe_nvfp4``.

    Returns:
        ``((l1_w, l1_sf, l1_gsf), (l2_w, l2_sf, l2_gsf))``.
    """
    if w1_gate.ndim != 3 or w3_up.ndim != 3 or w2_down.ndim != 3:
        raise ValueError(
            "Expected 3D expert tensors, got "
            f"{tuple(w1_gate.shape)}, {tuple(w3_up.shape)}, {tuple(w2_down.shape)}"
        )
    e_local, inter, hidden = (int(x) for x in w1_gate.shape)
    if tuple(w3_up.shape) != (e_local, inter, hidden) or tuple(w2_down.shape) != (e_local, hidden, inter):
        raise ValueError(
            f"Expert tensor shape mismatch: w1={tuple(w1_gate.shape)}, "
            f"w3={tuple(w3_up.shape)}, w2={tuple(w2_down.shape)}"
        )
    two_inter = 2 * inter
    device = w1_gate.device

    use_dg = pack_for_deepgemm and device.type == "cuda"
    dg: Any = None
    if use_dg:
        import deep_gemm as dg  # type: ignore[no-redef]

    w13_q = torch.empty((e_local, two_inter, hidden // 2), dtype=torch.int8, device=device)
    w13_sf = torch.empty((e_local, two_inter, hidden // 64), dtype=torch.int32, device=device)
    w13_gsf = torch.empty((e_local, 2), dtype=torch.float32, device=device)

    w2_q = torch.empty((e_local, hidden, inter // 2), dtype=torch.int8, device=device)
    w2_sf = torch.empty((e_local, hidden, inter // 64), dtype=torch.int32, device=device)
    w2_gsf = torch.empty((e_local,), dtype=torch.float32, device=device)

    for e in range(e_local):
        wg = w1_gate[e]
        wu = w3_up[e]
        wd = w2_down[e]
        if split_gate_up:
            g1 = dg.nvfp4_global_scale(wg.abs().amax()) if use_dg else nvfp4_global_scale(wg.abs().amax())
            g3 = dg.nvfp4_global_scale(wu.abs().amax()) if use_dg else nvfp4_global_scale(wu.abs().amax())
        else:
            amax13 = torch.maximum(wg.abs().amax(), wu.abs().amax())
            g1 = dg.nvfp4_global_scale(amax13) if use_dg else nvfp4_global_scale(amax13)
            g3 = g1
        g2 = dg.nvfp4_global_scale(wd.abs().amax()) if use_dg else nvfp4_global_scale(wd.abs().amax())

        w13_gsf[e, 0] = g1
        w13_gsf[e, 1] = g3
        w2_gsf[e] = g2

        if use_dg:
            q1, sf1 = dg.per_block_cast_to_nvfp4(wg, gran_k=16, use_packed_ue4m3=True, weight_gsf=g1)
            q3, sf3 = dg.per_block_cast_to_nvfp4(wu, gran_k=16, use_packed_ue4m3=True, weight_gsf=g3)
            q2, sf2 = dg.per_block_cast_to_nvfp4(wd, gran_k=16, use_packed_ue4m3=True, weight_gsf=g2)
            w13_q[e, :inter].copy_(q1.view(torch.int8))
            w13_sf[e, :inter].copy_(sf1)
            w13_q[e, inter:].copy_(q3.view(torch.int8))
            w13_sf[e, inter:].copy_(sf3)
            w2_q[e].copy_(q2.view(torch.int8))
            w2_sf[e].copy_(sf2)
        else:
            w13_q[e, :inter], w13_sf[e, :inter], _ = quantize_nvfp4_block16_torch(wg, global_scale=g1)
            w13_q[e, inter:], w13_sf[e, inter:], _ = quantize_nvfp4_block16_torch(wu, global_scale=g3)
            w2_q[e], w2_sf[e], _ = quantize_nvfp4_block16_torch(wd, global_scale=g2)

    if use_dg:
        w13_sf_t = dg.transform_sf_into_required_layout(w13_sf, two_inter, hidden, (1, 16), e_local)
        w2_sf_t = dg.transform_sf_into_required_layout(w2_sf, hidden, inter, (1, 16), e_local)
        return dg.transform_weights_for_mega_moe_nvfp4((w13_q, w13_sf_t, w13_gsf), (w2_q, w2_sf_t, w2_gsf))

    return (w13_q, w13_sf, w13_gsf), (w2_q, w2_sf, w2_gsf)


if triton is not None:

    @triton.jit
    def _e2m1_code_positive(scaled_abs):
        """Return 3-bit E2M1 magnitude code (0..7) for nonnegative FP32 values with ties-to-even."""
        code = tl.where(scaled_abs > 5.0, 7, 6)
        code = tl.where(scaled_abs < 3.5, 5, code)
        code = tl.where(scaled_abs <= 2.5, 4, code)
        code = tl.where(scaled_abs < 1.75, 3, code)
        code = tl.where(scaled_abs <= 1.25, 2, code)
        code = tl.where(scaled_abs < 0.75, 1, code)
        code = tl.where(scaled_abs <= 0.25, 0, code)
        return code.to(tl.uint8)

    @triton.jit(do_not_specialize=["src_stride", "num_rows"])
    def _mega_nvfp4_row_gsf_kernel(
        src_ptr,
        gsf_out_ptr,
        src_stride,
        num_rows,
        COLS: tl.constexpr,
        COLS_PER_ITER: tl.constexpr,
    ):
        """Compute exact per-token FP32 GSF = max(row_amax, 1e-30) / 2688.0 into ``sym_buf.x_gsf``."""
        row = tl.program_id(0).to(tl.int64)
        if row >= num_rows:
            return
        row_base = src_ptr + row * src_stride
        row_max = tl.full([], 0.0, tl.float32)
        for c0 in range(0, COLS, COLS_PER_ITER):
            c_offs = c0 + tl.arange(0, COLS_PER_ITER)
            c_mask = c_offs < COLS
            vals = tl.load(row_base + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            vals = tl.where(tl.abs(vals) < float("inf"), vals, 0.0)
            row_max = tl.maximum(row_max, tl.max(tl.abs(vals), axis=0))
        row_amax = tl.maximum(row_max, 1.0e-30)
        # Match PyTorch CUDA aten::div.Scalar (tensor / 2688.0 == tensor * float32(1/2688)).
        gsf = row_amax * 0.00037202381645329297
        tl.store(gsf_out_ptr + row, gsf)

    @triton.jit(do_not_specialize=["src_stride", "x_out_stride", "sf_out_stride", "num_rows"])
    def _mega_nvfp4_pack_2d_kernel(
        src_ptr,
        gsf_ptr,
        x_out_ptr,
        sf_out_ptr,
        src_stride,
        x_out_stride,
        sf_out_stride,
        num_rows,
        COLS: tl.constexpr,
        GROUPS_PER_CTA: tl.constexpr,
    ):
        """Pack BF16 activations directly into DeepGEMM ``SymmBufferNVFP4`` (``x`` int8, ``x_sf`` int32)."""
        row = tl.program_id(0).to(tl.int64)
        pid_g = tl.program_id(1).to(tl.int64)
        if row >= num_rows:
            return

        num_groups = COLS // 64
        g_offs = pid_g * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
        g_mask = g_offs < num_groups

        gsf = tl.load(gsf_ptr + row).to(tl.float32)
        inv_gsf = tl.div_rn(tl.full([], 1.0, tl.float32), gsf)

        c_offs = (g_offs[:, None] * 64 + tl.arange(0, 64)[None, :]).to(tl.int64)
        c_mask = g_mask[:, None] & (c_offs < COLS)
        vals = tl.load(src_ptr + row * src_stride + c_offs, mask=c_mask, other=0.0).to(tl.float32)
        vals = tl.where(tl.abs(vals) < float("inf"), vals, 0.0)

        vals_b16 = tl.reshape(vals, (GROUPS_PER_CTA, 4, 16))
        abs_b16 = tl.abs(vals_b16)
        block_amax = tl.max(abs_b16, axis=2)
        # Match PyTorch CUDA aten::div.Scalar (block_amax / 6.0 == block_amax * float32(1/6)).
        raw_sf = tl.div_rn(block_amax * 0.1666666716337204, gsf)
        sf_fp8 = tl.minimum(tl.maximum(raw_sf, 0.001953125), 448.0).to(tl.float8e4nv)
        sf_f32 = sf_fp8.to(tl.float32)

        sf_u8 = sf_fp8.to(tl.uint8, bitcast=True).to(tl.int32)
        shifts = (tl.arange(0, 4) * 8).to(tl.int32)[None, :]
        sf_packed = tl.sum(sf_u8 << shifts, axis=1)
        tl.store(sf_out_ptr + row * sf_out_stride + g_offs, sf_packed, mask=g_mask)

        inv_combined = tl.div_rn(inv_gsf, sf_f32)
        scaled_abs = tl.minimum(abs_b16 * inv_combined[:, :, None], 6.0)
        mag_code = _e2m1_code_positive(scaled_abs)
        sign_bit = (vals_b16 < 0.0).to(tl.uint8) << 3
        code_u8 = mag_code | sign_bit

        code_pairs = tl.reshape(code_u8, (GROUPS_PER_CTA, 32, 2))
        even_c, odd_c = tl.split(code_pairs)
        packed_u8 = (even_c & 0x0F) | ((odd_c & 0x0F) << 4)
        out_c_offs = (g_offs[:, None] * 32 + tl.arange(0, 32)[None, :]).to(tl.int64)
        out_mask = g_mask[:, None] & (out_c_offs < (COLS // 2))
        tl.store(
            x_out_ptr + row * x_out_stride + out_c_offs,
            packed_u8.to(tl.int8, bitcast=True),
            mask=out_mask,
        )

    @triton.jit(do_not_specialize=["num_rows", "pool_block_stride", "entries_per_block"])
    def _gather_fp8_kv_528_kernel(
        pool_ptr,
        slots_ptr,
        out_ptr,
        num_rows,
        pool_block_stride,
        entries_per_block,
        ROW_BYTES: tl.constexpr,
        BLOCK_BYTES: tl.constexpr,
    ):
        """Gather 528-byte block-32 UE8M0 FP8 KV rows from a paged uint8 pool."""
        row = tl.program_id(0).to(tl.int64)
        if row >= num_rows:
            return
        slot = tl.load(slots_ptr + row).to(tl.int64)
        cols = tl.arange(0, BLOCK_BYTES)
        mask = cols < ROW_BYTES
        if slot < 0:
            tl.store(out_ptr + row * ROW_BYTES + cols, tl.zeros([BLOCK_BYTES], dtype=tl.uint8), mask=mask)
            return
        blk = slot // entries_per_block
        pos = slot % entries_per_block
        src = pool_ptr + blk * pool_block_stride + pos * ROW_BYTES + cols
        vals = tl.load(src, mask=mask, other=0)
        tl.store(out_ptr + row * ROW_BYTES + cols, vals, mask=mask)

    @triton.jit(do_not_specialize=["num_rows"])
    def _dequant_fp8_kv_528_kernel(
        raw_ptr,
        out_ptr,
        num_rows,
    ):
        """Dequantize 528-byte block-32 UE8M0 FP8 KV rows into BF16 ``[num_rows, 512]``."""
        row = tl.program_id(0).to(tl.int64)
        if row >= num_rows:
            return
        base = raw_ptr + row * 528
        cols = tl.arange(0, 512)
        payload_u8 = tl.load(base + cols)
        payload_f32 = payload_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32)
        scale_u8 = tl.load(base + 512 + (cols // 32))
        exp = scale_u8.to(tl.uint32)
        bits = tl.where(exp == 0, 0x00400000, exp << 23)
        scale_f32 = bits.to(tl.float32, bitcast=True)
        dequant = (payload_f32 * scale_f32).to(tl.bfloat16)
        tl.store(out_ptr + row * 512 + cols, dequant)


def stage_mega_nvfp4_inputs(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    sym_buffer: Any,
    *,
    is_padding: torch.Tensor | None = None,
) -> None:
    """CUDA-graph-safe fused staging of BF16 hidden states + routing into ``SymmBufferNVFP4``."""
    num_tokens, hidden = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    if num_tokens == 0:
        return
    if hidden % 64 != 0:
        raise ValueError(f"[rtp_eval_patch] Mega-NVFP4 requires hidden % 64 == 0, got {hidden}")
    if num_tokens > sym_buffer.num_max_tokens_per_rank:
        raise RuntimeError(
            f"[rtp_eval_patch] num_tokens={num_tokens} exceeds SymmBufferNVFP4 capacity "
            f"{sym_buffer.num_max_tokens_per_rank}"
        )
    src = hidden_states if hidden_states.stride(-1) == 1 else hidden_states.contiguous()
    if triton is not None and src.is_cuda:
        cols_per_iter = 1024 if hidden >= 1024 else 256
        groups_per_cta = 4
        num_groups = hidden // 64
        with torch.cuda.device(src.device):
            _mega_nvfp4_row_gsf_kernel[(num_tokens,)](
                src,
                sym_buffer.x_gsf,
                src.stride(0),
                num_tokens,
                COLS=hidden,
                COLS_PER_ITER=cols_per_iter,
                num_warps=8 if cols_per_iter == 1024 else 4,
            )
            _mega_nvfp4_pack_2d_kernel[(num_tokens, triton.cdiv(num_groups, groups_per_cta))](
                src,
                sym_buffer.x_gsf,
                sym_buffer.x,
                sym_buffer.x_sf,
                src.stride(0),
                sym_buffer.x.stride(0),
                sym_buffer.x_sf.stride(0),
                num_tokens,
                COLS=hidden,
                GROUPS_PER_CTA=groups_per_cta,
                num_warps=4,
            )
    else:
        packed, sf, gsf = quantize_nvfp4_per_token_torch(src)
        sym_buffer.x[:num_tokens].copy_(packed)
        sym_buffer.x_sf[:num_tokens].copy_(sf)
        sym_buffer.x_gsf[:num_tokens].copy_(gsf)

    ids_i64 = topk_ids.to(torch.int64)
    if is_padding is not None and int(is_padding.shape[0]) >= num_tokens:
        pad_mask = is_padding[:num_tokens].unsqueeze(-1)
        ids_i64 = torch.where(pad_mask, -1, ids_i64)
    sym_buffer.topk_idx[:num_tokens].copy_(ids_i64)
    sym_buffer.topk_weights[:num_tokens].copy_(topk_weights.to(torch.float32))


@torch.no_grad()
def quantize_mega_nvfp4_fc2_torch(
    mid: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reference PyTorch DeepGEMM FC2 fixed ``S_enc=16`` NVFP4 quantization.

    Matches Megatron-Bridge ``_mega_nvfp4_fc2_qdq_2d_kernel`` and DeepGEMM
    ``nvfp4_nvfp4_mega_moe`` internal SwiGLU -> NVFP4 epilogue.

    Args:
        mid: 2D tensor ``[rows, inter]`` with ``inter % 64 == 0``.

    Returns:
        Tuple ``(packed_i8 [rows, inter//2], sf_i32 [rows, inter//64], gsf_f32 [])``
        where ``gsf_f32 == 1.0 / 16.0``.
    """
    gsf = torch.tensor(1.0 / 16.0, dtype=torch.float32, device=mid.device)
    return quantize_nvfp4_block16_torch(mid, global_scale=gsf)


@torch.no_grad()
def quantize_fp8_kv_528_torch(kv: torch.Tensor) -> torch.Tensor:
    """Quantize BF16/FP32 ``[rows, 512]`` into 528-byte block-32 UE8M0 FP8 rows (CPU/reference)."""
    rows, dim = int(kv.shape[0]), int(kv.shape[1])
    if dim != FP8_KV_528_HEAD_DIM:
        raise ValueError(f"Expected head_dim=512 for 528B FP8 KV, got {dim}")
    vals = kv.float().reshape(rows, dim // FP8_KV_528_BLOCK, FP8_KV_528_BLOCK)
    amax = vals.abs().amax(dim=-1).clamp(min=FP8_BLOCK128_EPS)
    raw = amax * (1.0 / FP8_E4M3_MAX)
    bits = raw.view(torch.int32)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(torch.int32)
    exp = exp.clamp(1, 254)
    scale = (exp << 23).view(torch.float32)
    q = (vals / scale.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    out = torch.empty((rows, FP8_KV_528_ENTRY_BYTES), dtype=torch.uint8, device=kv.device)
    out[:, :512] = q.reshape(rows, 512).view(torch.uint8)
    out[:, 512:] = exp.to(torch.uint8)
    return out


def gather_fp8_kv_bytes_528(pool: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """Gather ``[len(slots), 528]`` uint8 rows from a paged 528-byte FP8 KV pool."""
    if pool.ndim != 3 or pool.shape[2] != FP8_KV_528_ENTRY_BYTES or pool.dtype != torch.uint8:
        raise ValueError(f"Expected [blocks, entries, 528] uint8 pool, got {tuple(pool.shape)} {pool.dtype}")
    flat_slots = slots.reshape(-1)
    num_rows = int(flat_slots.numel())
    out = torch.empty((num_rows, FP8_KV_528_ENTRY_BYTES), dtype=torch.uint8, device=pool.device)
    if num_rows == 0:
        return out
    if triton is not None and pool.is_cuda:
        with torch.cuda.device(pool.device):
            _gather_fp8_kv_528_kernel[(num_rows,)](
                pool,
                flat_slots,
                out,
                num_rows,
                pool.stride(0),
                pool.shape[1],
                ROW_BYTES=FP8_KV_528_ENTRY_BYTES,
                BLOCK_BYTES=1024,
                num_warps=4,
            )
        return out
    entries = int(pool.shape[1])
    valid = flat_slots >= 0
    safe = flat_slots.clamp_min(0).long()
    gathered = pool[safe // entries, safe % entries]
    out.copy_(torch.where(valid.unsqueeze(-1), gathered, torch.zeros_like(gathered)))
    return out


def dequantize_fp8_kv_bytes_528(
    raw: torch.Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize ``[rows, 528]`` uint8 block-32 UE8M0 FP8 KV rows to ``[rows, 512] out_dtype``."""
    if raw.ndim != 2 or raw.shape[1] != FP8_KV_528_ENTRY_BYTES or raw.dtype != torch.uint8:
        raise ValueError(f"Expected [rows, 528] uint8 raw rows, got {tuple(raw.shape)} {raw.dtype}")
    num_rows = int(raw.shape[0])
    if out is None:
        out = torch.empty((num_rows, FP8_KV_528_HEAD_DIM), dtype=out_dtype, device=raw.device)
    if num_rows == 0:
        return out
    src = raw.contiguous()
    if triton is not None and src.is_cuda and out.dtype == torch.bfloat16 and out.is_contiguous():
        with torch.cuda.device(src.device):
            _dequant_fp8_kv_528_kernel[(num_rows,)](src, out, num_rows, num_warps=4)
        return out
    payload = src[:, :512].contiguous().view(torch.float8_e4m3fn).float().reshape(num_rows, 16, 32)
    scales = _e8m0_to_float32(src[:, 512:]).unsqueeze(-1)
    out.copy_((payload * scales).reshape(num_rows, 512).to(out.dtype))
    return out
