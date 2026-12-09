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

"""DeepSeek-V4.1-Flash training-aligned true hardware quantization adapter for RTP-LLM.

Supports pure-BF16 Megatron-Bridge QAD checkpoints (zero pre-quantization required on disk):

* **Epoch 1 (``nvfp4_mega_fp8`` + ``kv_cache=fp8``)**:
  - Dense / attention / indexer-wq_b / shared-expert / Engram-wkv linears: single-pass
    ``128x128`` UE8M0 FP8 online quantization -> ``CudaFp8DeepGEMMLinear`` (exact ``1x128``
    UE8M0 activation quant via DeepGEMM ``fp8_gemm_nt`` / ``fp8_einsum``).
  - Routed MoE experts (384 experts, top-6, ``swiglu_limit=10.0``): EP-sharded load-time
    quantization into DeepGEMM 2.8.2 ``nvfp4_nvfp4_mega_moe`` format (independent per-expert
    FP32 GSF for gate/up/down, block-16 UE4M3 scales, packed E2M1 nibbles), executed via
    CUDA-graph-safe ``MegaNvfp4Strategy`` (EP>1) or ``LocalNvfp4Strategy`` (EP=1).
  - Global + SWA KV cache: both ``528 B/token`` block-32 UE8M0 FP8, executed natively by
    SM100 FlashMLA dual-pool sparse decode (``528B + 528B``).
* **Epoch 2 (``nvfp4_mega_fp8`` + ``kv_cache=nvfp4_block16``)**:
  - Same weight/MoE path as Epoch 1; Global KV uses RTP-LLM's native ``288 B/token``
    block-16 E4M3 NVFP4 pools without KV overrides.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F

from rtp_llm.eval_patch.config import EvalPatchConfig
from rtp_llm.eval_patch.quantizers import (
    FP8_KV_528_ENTRY_BYTES,
    dequantize_fp8_kv_bytes_528,
    dequantize_nvfp4_block16_torch,
    gather_fp8_kv_bytes_528,
    quantize_fp8_block128_ue8m0,
    quantize_mega_nvfp4_experts,
    quantize_mega_nvfp4_fc2_torch,
    quantize_nvfp4_per_token_torch,
    stage_mega_nvfp4_inputs,
)
from rtp_llm.eval_patch.registry import register_adapter


logger = logging.getLogger(__name__)

# Dedicated per-layer keys for load-time quantized NVFP4 routed experts.
# ``MEGA`` keys are already DeepGEMM-packed (transform_sf_into_required_layout +
# transform_weights_for_mega_moe_nvfp4); ``RAW`` keys are unpacked (EP=1 or CPU staging).
V41_NVFP4_L1_W = "v4.routed.nvfp4.l1_w"
V41_NVFP4_L1_SF = "v4.routed.nvfp4.l1_sf"
V41_NVFP4_L1_GSF = "v4.routed.nvfp4.l1_gsf"
V41_NVFP4_L2_W = "v4.routed.nvfp4.l2_w"
V41_NVFP4_L2_SF = "v4.routed.nvfp4.l2_sf"
V41_NVFP4_L2_GSF = "v4.routed.nvfp4.l2_gsf"
V41_NVFP4_PACKED_FLAG = "v4.routed.nvfp4.is_mega_packed"

_FP8_GLOBAL_BLOCK_ALIGNMENT = 16896  # lcm(512, 528) for SM100 TMA

_ACTIVE_CFG: EvalPatchConfig | None = None
_SYMM_NVFP4_BUFFER_CACHE: dict[tuple[Any, ...], Any] = {}
_MEGA_NVFP4_OUT_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}
_MEGA_NVFP4_WARMED_KEYS: set[tuple[Any, ...]] = set()


def _get_or_create_nvfp4_symm_buffer(
    *,
    group: Any,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
) -> Any:
    """Return a shared ``SymmBufferNVFP4`` reused across all layers on this rank."""
    import deep_gemm

    key = (
        id(group),
        int(num_experts),
        int(num_max_tokens_per_rank),
        int(num_topk),
        int(hidden),
        int(intermediate_hidden),
    )
    buf = _SYMM_NVFP4_BUFFER_CACHE.get(key)
    if buf is not None:
        return buf
    buf = deep_gemm.get_symm_buffer_for_mega_moe_nvfp4(
        group=group,
        num_experts=int(num_experts),
        num_max_tokens_per_rank=max(int(num_max_tokens_per_rank), 1),
        num_topk=int(num_topk),
        hidden=int(hidden),
        intermediate_hidden=int(intermediate_hidden),
        activation="swiglu",
        num_shared_experts=0,
    )
    _SYMM_NVFP4_BUFFER_CACHE[key] = buf
    return buf


def _get_or_create_nvfp4_output(capacity: int, hidden: int, device: torch.device) -> torch.Tensor:
    """Return a persistent BF16 output arena with fixed address for CUDA graph replay."""
    key = (device, int(hidden))
    buf = _MEGA_NVFP4_OUT_CACHE.get(key)
    needed = max(int(capacity), 1)
    if buf is not None and buf.size(0) >= needed:
        return buf
    buf = torch.empty((needed, int(hidden)), dtype=torch.bfloat16, device=device)
    _MEGA_NVFP4_OUT_CACHE[key] = buf
    return buf


def _install_config_hook(cfg: EvalPatchConfig) -> None:
    """Price pure-BF16 DeepSeek-V4.1 checkpoints at their real quantized HBM footprint."""
    from rtp_llm.models.deepseek_v41 import DeepSeekV41

    if getattr(DeepSeekV41, "_rtp_eval_patch_cfg_hooked", False):
        return

    # Disable Engram group-32 direct FP8 device scale sharding when dense weights use 128x128 UE8M0.
    os.environ.setdefault("DSV41_ENGRAM_DIRECT_FP8", "0")
    if cfg.scheme in ("nvfp4_mega_fp8", "nvfp4_fp8"):
        # Routed experts run via MegaNvfp4Strategy (routed_includes_shared=False); keep shared
        # experts on W13SharedExpert 128x128 UE8M0 instead of forcing MXFP8 Mega-SE.
        os.environ.setdefault("DSV4_USE_MEGA_MOE_SE", "0")

    orig_create_config = DeepSeekV41._create_config.__func__

    @classmethod
    def _patched_create_config(cls, ckpt_path: str):
        config = orig_create_config(cls, ckpt_path)
        raw = getattr(config, "deepseek_v41_config", None) or {}
        has_quant_cfg = bool(raw.get("quantization_config"))
        if cfg.online_quant and not has_quant_cfg:
            if not (getattr(config, "expert_weight_dtype", None) or "").strip():
                config.expert_weight_dtype = "fp4" if cfg.scheme in ("nvfp4_mega_fp8", "nvfp4_fp8") else "fp8"
            if not (getattr(config, "dense_weight_dtype", None) or "").strip():
                config.dense_weight_dtype = "fp8"
            logger.info(
                "[rtp_eval_patch] DeepSeek-V4.1 BF16 checkpoint detected at %s: "
                "pricing dense_weight_dtype=%s, expert_weight_dtype=%s",
                ckpt_path,
                config.dense_weight_dtype,
                config.expert_weight_dtype,
            )
        return config

    DeepSeekV41._create_config = _patched_create_config
    DeepSeekV41._rtp_eval_patch_cfg_hooked = True

    # Pure-BF16 checkpoints exported from Megatron-Bridge omit ``quantization_config`` in
    # config.json, which otherwise raises KeyError in DashSc / DeepseekV41Renderer.
    try:
        from rtp_llm.config.dsv41_config import V41Config
    except Exception:
        return
    if not getattr(V41Config, "_rtp_eval_patch_from_dict_hooked", False):
        orig_v41_from_dict = V41Config.from_dict.__func__

        @classmethod
        def _patched_v41_from_dict(cls, source):
            if "quantization_config" not in source:
                source = dict(source)
                source["quantization_config"] = {}
            return orig_v41_from_dict(cls, source)

        V41Config.from_dict = _patched_v41_from_dict
        V41Config._rtp_eval_patch_from_dict_hooked = True


def _build_weight_classes():
    """Construct RTP-LLM ``QuantWeight`` subclasses lazily (after ``rtp_llm`` is importable)."""
    from rtp_llm.model_loader.ffn_weight import MoeAtomicWeight, MoeConfig
    from rtp_llm.model_loader.weight_module import CompositeWeight, QuantWeight
    from rtp_llm.utils.model_weight import CkptWeightInfo, identity, stack_

    class OnlineV41Fp8Weight(CompositeWeight, QuantWeight):
        """Online single-pass 128x128 UE8M0 FP8 quantizer for V4.1 BF16 dense linears.

        Avoids stock ``LoadQuantPerBlockFp8Weight``'s ``source_weight.T`` bug on V4 ``[N, K]``
        weights and skips lossy ``requant_weight_ue8m0`` round-trips by emitting raw
        ``[N//128, K//128]`` ``float8_e8m0fnu`` scales consumed by ``dsv41.utils.build_fp8_projection``.
        """

        @classmethod
        def support(cls, quant_config, src_weight_info) -> bool:
            return False

        def __init__(self, src_weight_info, scale_name: str):
            src_weight_info.data_type = torch.bfloat16
            self.kernel = src_weight_info
            self.scale_name = scale_name
            CompositeWeight.__init__(
                self,
                {src_weight_info.name: src_weight_info},
                name=src_weight_info.name,
                quant_config=None,
            )

        def get_tensor_names(self, layer_id, load_config) -> set[str]:
            return self.kernel.get_tensor_names(layer_id, load_config)

        def _load_raw_tensor(self, tensor_source, layer_id, device, load_config):
            return self.kernel._load_raw_tensor(tensor_source, layer_id, device, load_config)

        def _split(self, tensor, load_config):
            return self.kernel._split(tensor, load_config)

        def _postprocess(self, tensor, device, load_config):
            w_bf16 = tensor[self.kernel.name] if isinstance(tensor, dict) else tensor
            target = torch.device(device)
            if w_bf16.device != target:
                w_bf16 = w_bf16.to(target)
            w_fp8, s_ue8m0 = quantize_fp8_block128_ue8m0(w_bf16)
            del w_bf16
            return {
                self.kernel.name: w_fp8,
                self.scale_name: s_ue8m0,
            }

    class OnlineV41Nvfp4MoeWeight(CompositeWeight, QuantWeight):
        """EP-sharded load-time NVFP4 quantizer for DeepSeek-V4.1 BF16 routed experts.

        Quantizes one layer's local experts immediately during loading and releases BF16
        temporaries before the next layer starts, keeping peak load HBM bounded.
        """

        @classmethod
        def support(cls, quant_config, src_weight_info) -> bool:
            return False

        def __init__(
            self,
            *,
            layer_prefix: str,
            expert_num: int,
            align_size: int,
            split_gate_up: bool,
        ):
            self.split_gate_up = bool(split_gate_up)
            moe_cfg = MoeConfig(expert_num=int(expert_num), align_size=int(align_size))

            def _make(sub_name: str, sub_suffix: str) -> MoeAtomicWeight:
                return MoeAtomicWeight(
                    sub_name,
                    [CkptWeightInfo(f"{layer_prefix}.ffn.experts.{{expert_id}}.{sub_suffix}.weight", identity)],
                    stack_,
                    config=moe_cfg,
                    data_type=torch.bfloat16,
                )

            self.w1_mod = _make("v4.routed.bf16.w1", "w1")
            self.w3_mod = _make("v4.routed.bf16.w3", "w3")
            self.w2_mod = _make("v4.routed.bf16.w2", "w2")
            sub = {
                self.w1_mod.name: self.w1_mod,
                self.w3_mod.name: self.w3_mod,
                self.w2_mod.name: self.w2_mod,
            }
            CompositeWeight.__init__(self, sub, name="v4.routed.nvfp4", quant_config=None)

        def get_tensor_names(self, layer_id, load_config) -> set[str]:
            names: set[str] = set()
            for mod in (self.w1_mod, self.w3_mod, self.w2_mod):
                names.update(mod.get_tensor_names(layer_id, load_config))
            return names

        def _load_raw_tensor(self, tensor_source, layer_id, device, load_config):
            # Materialize directly on CUDA when available so NVFP4 packing uses GPU kernels.
            out: dict[str, torch.Tensor] = {}
            for mod in (self.w1_mod, self.w3_mod, self.w2_mod):
                loaded = mod._load_raw_tensor(tensor_source, layer_id, device, load_config)
                out.update(loaded)
            return out

        def _split(self, tensor, load_config):
            # MoeAtomicWeight already EP-sharded via load_config.get_selected_experts.
            return tensor

        def _postprocess(self, tensor, device, load_config):
            target = torch.device(device)
            w1 = tensor.pop(self.w1_mod.name).to(target)
            w3 = tensor.pop(self.w3_mod.name).to(target)
            w2 = tensor.pop(self.w2_mod.name).to(target)
            pack_for_dg = bool(load_config.ep_size > 1 and target.type == "cuda")
            (l1_w, l1_sf, l1_gsf), (l2_w, l2_sf, l2_gsf) = quantize_mega_nvfp4_experts(
                w1,
                w3,
                w2,
                split_gate_up=self.split_gate_up,
                pack_for_deepgemm=pack_for_dg,
            )
            del w1, w3, w2
            return {
                V41_NVFP4_L1_W: l1_w,
                V41_NVFP4_L1_SF: l1_sf,
                V41_NVFP4_L1_GSF: l1_gsf,
                V41_NVFP4_L2_W: l2_w,
                V41_NVFP4_L2_SF: l2_sf,
                V41_NVFP4_L2_GSF: l2_gsf,
                V41_NVFP4_PACKED_FLAG: torch.tensor(int(pack_for_dg), dtype=torch.int8, device=target),
            }

    return OnlineV41Fp8Weight, OnlineV41Nvfp4MoeWeight


def _install_weight_hooks(cfg: EvalPatchConfig) -> None:
    """Wrap DeepSeekV41Weight so pure-BF16 checkpoints load via online FP8 + NVFP4 descriptors."""
    if not cfg.online_quant:
        return
    from rtp_llm.model_loader.per_block_fp8_quant_weight import _V4_FP8_WEIGHT_LIST
    from rtp_llm.models.deepseek_v41 import DeepSeekV41Weight
    from rtp_llm.utils.model_weight import W

    if getattr(DeepSeekV41Weight, "_rtp_eval_patch_weight_hooked", False):
        return

    OnlineV41Fp8Weight, OnlineV41Nvfp4MoeWeight = _build_weight_classes()
    routed_keys = frozenset(
        {
            W.v4_routed_w1_w,
            W.v4_routed_w1_s,
            W.v4_routed_w2_w,
            W.v4_routed_w2_s,
            W.v4_routed_w3_w,
            W.v4_routed_w3_s,
        }
    )

    orig_process_meta = DeepSeekV41Weight._process_meta
    orig_layer_info = DeepSeekV41Weight._get_hf_layer_weight_info

    def _patched_process_meta(self, meta_dict, weight_keys):
        orig_process_meta(self, meta_dict, weight_keys)
        has_dense_scales = any(k.endswith(".attn.wq_a.scale") for k in weight_keys)
        has_routed_scales = any(
            ".ffn.experts." in k and k.endswith((".w1.scale", ".w2.scale", ".w3.scale"))
            for k in weight_keys
        )
        self._rtp_eval_bf16_dense = not has_dense_scales
        self._rtp_eval_bf16_routed = not has_routed_scales
        logger.info(
            "[rtp_eval_patch] DeepSeekV41Weight metadata: bf16_dense=%s, bf16_routed=%s, scheme=%s",
            self._rtp_eval_bf16_dense,
            self._rtp_eval_bf16_routed,
            cfg.scheme,
        )

    def _patched_layer_info(self, layer_id: int):
        weights = orig_layer_info(self, layer_id)
        bf16_dense = getattr(self, "_rtp_eval_bf16_dense", False)
        bf16_routed = getattr(self, "_rtp_eval_bf16_routed", False)
        if not bf16_dense and not bf16_routed:
            return weights

        rewritten = []
        replaced_routed = False
        for w in weights:
            if bf16_dense and w.name in _V4_FP8_WEIGHT_LIST:
                rewritten.append(OnlineV41Fp8Weight(w, _V4_FP8_WEIGHT_LIST[w.name]))
                continue
            if bf16_routed and cfg.scheme in ("nvfp4_mega_fp8", "nvfp4_fp8") and w.name in routed_keys:
                if not replaced_routed:
                    rewritten.append(
                        OnlineV41Nvfp4MoeWeight(
                            layer_prefix=self._LAYER_PREFIX,
                            expert_num=self.expert_num_,
                            align_size=self._moe_align_size,
                            split_gate_up=(cfg.scheme == "nvfp4_mega_fp8"),
                        )
                    )
                    replaced_routed = True
                continue
            rewritten.append(w)
        return rewritten

    DeepSeekV41Weight._process_meta = _patched_process_meta
    DeepSeekV41Weight._get_hf_layer_weight_info = _patched_layer_info
    DeepSeekV41Weight._rtp_eval_patch_weight_hooked = True


def _install_engram_hook(cfg: EvalPatchConfig) -> None:
    """Allow ``Engram.from_checkpoint`` to online-quantize BF16 ``wkv.weight`` into 128x128 UE8M0 FP8."""
    if not cfg.online_quant:
        return
    from rtp_llm.models_py.modules.dsv41 import engram as engram_mod

    Engram = engram_mod.Engram
    if getattr(Engram, "_rtp_eval_patch_engram_hooked", False):
        return

    orig_from_checkpoint = Engram.from_checkpoint.__func__

    @classmethod
    def _patched_from_checkpoint(
        cls,
        config,
        layer_id: int,
        checkpoint_path: str,
        device,
        *,
        external_storage=None,
        scale_group=None,
    ):
        root = Path(checkpoint_path)
        index_path = root / "model.safetensors.index.json"
        if not index_path.exists():
            return orig_from_checkpoint(
                cls,
                config,
                layer_id,
                checkpoint_path,
                device,
                external_storage=external_storage,
                scale_group=scale_group,
            )
        with index_path.open() as f:
            weight_map = json.load(f)["weight_map"]
        prefix = f"layers.{layer_id}.engram."
        if (prefix + "wkv.scale") in weight_map:
            return orig_from_checkpoint(
                cls,
                config,
                layer_id,
                checkpoint_path,
                device,
                external_storage=external_storage,
                scale_group=scale_group,
            )

        from safetensors import safe_open

        layout = engram_mod.EngramLayout(config)
        layer_hash_index = layout.layer_ids.index(layer_id)
        target = torch.device(device)
        if external_storage is not None:
            if target.type != "cuda":
                raise ValueError("external Engram storage requires a CUDA model")
            ordinal = target.index if target.index is not None else torch.cuda.current_device()
            if ordinal != external_storage.device:
                raise ValueError("model and external Engram storage must use the same CUDA device")
            with external_storage.use():
                external_storage.require_model_layout(layout.layer_ids, layout.num_embeddings, layout.head_dim)

        def load(suffix: str) -> torch.Tensor:
            name = prefix + suffix
            if name not in weight_map:
                raise KeyError(f"V4.1 checkpoint is missing {name}")
            with safe_open(root / weight_map[name], framework="pt", device="cpu") as f:
                return f.get_tensor(name)

        embedding = None
        try:
            if external_storage is not None:
                manifest = external_storage.validated.manifest
                embedding = engram_mod.HostEngramEmbedding.from_storage(
                    external_storage,
                    layer_id,
                    scale_group=scale_group,
                    scale_identity=f"{manifest.model_revision}|{manifest.generation}",
                )
            else:
                table, scales = load("embed.weight"), load("embed.scale")
                shape = (layout.num_embeddings[layer_hash_index], layout.head_dim)
                if tuple(table.shape) != shape:
                    raise ValueError(f"Engram table shape {table.shape} does not match {shape}")
                pinned = None
                identity_str = None
                if target.type == "cuda":
                    parts = [str(root.resolve()), prefix]
                    for suffix in ("embed.weight", "embed.scale"):
                        path = root / weight_map[prefix + suffix]
                        stat = path.stat()
                        parts.extend([str(path.resolve()), str(stat.st_size), str(stat.st_mtime_ns)])
                    identity_str = "|".join(parts)
                    pinned = engram_mod._PinnedSharedTable(table, scales, identity_str, target)
                    table, scales = pinned.weight, pinned.scales
                else:
                    engram_mod._prefault_host_tensor(table, prefix + "embed.weight")
                    engram_mod._prefault_host_tensor(scales, prefix + "embed.scale")
                embedding = engram_mod.HostEngramEmbedding(
                    table,
                    scales,
                    pinned=pinned,
                    scale_group=scale_group,
                    scale_identity=identity_str,
                )

            wkv_bf16 = load("wkv.weight")
            if target.type == "cuda":
                with torch.cuda.device(target):
                    from rtp_llm.models_py.modules.dsv41.utils import _v4_fp8_linear

                    w_fp8, s_ue8m0 = quantize_fp8_block128_ue8m0(wkv_bf16.to(target))
                    del wkv_bf16
                    projection = _v4_fp8_linear(w_fp8, s_ue8m0)
            else:
                w_fp8, s_ue8m0 = quantize_fp8_block128_ue8m0(wkv_bf16)
                from rtp_llm.eval_patch.quantizers import dequantize_fp8_block128_ue8m0

                w_deq = dequantize_fp8_block128_ue8m0(w_fp8, s_ue8m0, out_dtype=torch.bfloat16)
                projection = engram_mod._ReferenceWKV(w_deq)

            logger.info(
                "[rtp_eval_patch] Layer %d Engram wkv online-quantized to 128x128 UE8M0 FP8 (%s)",
                layer_id,
                type(projection).__name__,
            )
            return cls(
                layout,
                layer_hash_index,
                embedding,
                projection,
                load("q_weight").to(target),
                load("k_weight").to(target),
                float(engram_mod._config_value(config, "rms_norm_eps")),
            )
        except BaseException:
            if external_storage is not None and embedding is not None:
                embedding.release_external_views()
            raise

    Engram.from_checkpoint = _patched_from_checkpoint
    Engram._rtp_eval_patch_engram_hooked = True


def _install_moe_strategy_hooks(cfg: EvalPatchConfig) -> None:
    """Register DeepGEMM 2.8.2 ``nvfp4_nvfp4_mega_moe`` (EP>1) and ``LocalNvfp4Strategy`` (EP=1)."""
    if cfg.scheme not in ("nvfp4_mega_fp8", "nvfp4_fp8"):
        return

    from rtp_llm.models_py.modules.dsv41.moe.mega_jit_warmup import (
        clamp_token_counts,
        format_token_counts,
        generate_mega_moe_jit_token_counts,
        mega_moe_jit_warmup_enabled,
        parse_mega_moe_jit_warmup_tokens_override,
        resolve_mega_num_sms,
    )
    from rtp_llm.models_py.modules.dsv41.moe.strategies import base as strategy_base
    from rtp_llm.models_py.modules.dsv41.moe.strategies import grouped_fp4, mega, mega_se
    from rtp_llm.models_py.modules.dsv41.moe.warmup_sync import sync_cuda_graph_warmup_ranks
    from rtp_llm.resident_weights import resident_init_tensors

    if getattr(strategy_base, "_rtp_eval_patch_nvfp4_installed", False):
        return

    split_gate_up = cfg.scheme == "nvfp4_mega_fp8"

    def _nvfp4_mega_available() -> bool:
        try:
            import deep_gemm
            import torch.distributed as dist

            if not (torch.cuda.is_available() and dist.is_available() and dist.is_initialized()):
                return False
            major, _ = torch.cuda.get_device_capability()
            return major >= 10 and hasattr(deep_gemm, "nvfp4_nvfp4_mega_moe")
        except Exception:
            return False

    class MegaNvfp4Strategy(strategy_base.RoutedExpertsStrategy):
        """DeepGEMM 2.8.2 ``nvfp4_nvfp4_mega_moe`` strategy for EP > 1 on SM100."""

        name = "mega"
        routed_includes_shared = False

        @classmethod
        def can_handle(cls, moe_cfg: strategy_base.MoeCfg) -> bool:
            return moe_cfg.ep_size > 1 and _nvfp4_mega_available()

        def can_use_gate_pack_static(self, gate) -> bool:
            return False

        def setup_weights(self, layer_weights: dict[str, torch.Tensor]) -> None:
            names = ("l1_w", "l1_sf", "l1_gsf", "l2_w", "l2_sf", "l2_gsf")
            key = f"rtp_eval_patch.dsv41.mega_nvfp4.v1:{self.cfg}:{int(split_gate_up)}"
            consumed = (
                V41_NVFP4_L1_W,
                V41_NVFP4_L1_SF,
                V41_NVFP4_L1_GSF,
                V41_NVFP4_L2_W,
                V41_NVFP4_L2_SF,
                V41_NVFP4_L2_GSF,
            )

            def _build():
                if V41_NVFP4_L1_W in layer_weights:
                    l1_w = layer_weights.pop(V41_NVFP4_L1_W)
                    l1_sf = layer_weights.pop(V41_NVFP4_L1_SF)
                    l1_gsf = layer_weights.pop(V41_NVFP4_L1_GSF)
                    l2_w = layer_weights.pop(V41_NVFP4_L2_W)
                    l2_sf = layer_weights.pop(V41_NVFP4_L2_SF)
                    l2_gsf = layer_weights.pop(V41_NVFP4_L2_GSF)
                    packed_flag = layer_weights.pop(V41_NVFP4_PACKED_FLAG, None)
                    already_packed = True if packed_flag is None else bool(int(packed_flag.item()))
                    if not already_packed:
                        import deep_gemm

                        e_local = int(l1_w.shape[0])
                        two_inter = int(l1_w.shape[1])
                        hidden = int(l1_w.shape[2]) * 2
                        inter = two_inter // 2
                        l1_sf_t = deep_gemm.transform_sf_into_required_layout(
                            l1_sf, two_inter, hidden, (1, 16), e_local
                        )
                        l2_sf_t = deep_gemm.transform_sf_into_required_layout(
                            l2_sf, hidden, inter, (1, 16), e_local
                        )
                        (l1_w, l1_sf, l1_gsf), (l2_w, l2_sf, l2_gsf) = (
                            deep_gemm.transform_weights_for_mega_moe_nvfp4(
                                (l1_w, l1_sf_t, l1_gsf),
                                (l2_w, l2_sf_t, l2_gsf),
                            )
                        )
                    return l1_w, l1_sf, l1_gsf, l2_w, l2_sf, l2_gsf
                from rtp_llm.utils.model_weight import W

                w1 = layer_weights.pop(W.v4_routed_w1_w)
                w3 = layer_weights.pop(W.v4_routed_w3_w)
                w2 = layer_weights.pop(W.v4_routed_w2_w)
                (l1_w, l1_sf, l1_gsf), (l2_w, l2_sf, l2_gsf) = quantize_mega_nvfp4_experts(
                    w1, w3, w2, split_gate_up=split_gate_up, pack_for_deepgemm=True
                )
                del w1, w3, w2
                return l1_w, l1_sf, l1_gsf, l2_w, l2_sf, l2_gsf

            (
                self._l1_w,
                self._l1_sf,
                self._l1_gsf,
                self._l2_w,
                self._l2_sf,
                self._l2_gsf,
            ) = resident_init_tensors(
                layer_weights,
                transform_key=key,
                output_names=tuple(f"{key}.{n}" for n in names),
                consumed_names=consumed,
                builder=_build,
            )
            self._device = self._l1_w.device
            self._sym_buf = None
            self._out_buf = None
            self._group = None

        def get_eplb_weights(self) -> tuple[torch.Tensor, ...]:
            return (
                self._l1_w,
                self._l1_sf,
                self._l1_gsf,
                self._l2_w,
                self._l2_sf,
                self._l2_gsf,
            )

        def setup_runtime(self) -> None:
            import torch.distributed as dist

            self._group = dist.group.WORLD
            self._ensure_buffers()
            if cfg.warmup_mega_moe:
                self._maybe_warmup_jit_once()

        def _ensure_buffers(self) -> None:
            moe_cfg = self.cfg
            if self._sym_buf is None:
                self._sym_buf = _get_or_create_nvfp4_symm_buffer(
                    group=self._group,
                    num_experts=moe_cfg.physical_expert_num,
                    num_max_tokens_per_rank=max(moe_cfg.max_tokens_per_rank, 1),
                    num_topk=moe_cfg.n_activated_experts,
                    hidden=moe_cfg.dim,
                    intermediate_hidden=moe_cfg.moe_inter_dim,
                )
            if self._out_buf is None:
                cap = max(
                    int(moe_cfg.max_tokens_per_rank),
                    int(getattr(self._sym_buf, "num_max_tokens_per_rank", 1)),
                )
                self._out_buf = _get_or_create_nvfp4_output(cap, moe_cfg.dim, self._device)

        def _resolve_warmup_tokens(self, num_sms: int, dg: Any) -> list[int]:
            moe_cfg = self.cfg
            max_t = int(moe_cfg.max_tokens_per_rank)
            override = parse_mega_moe_jit_warmup_tokens_override()
            if override is not None:
                return clamp_token_counts(override, max_t)
            get_block_m = getattr(dg, "get_block_m_for_mega_moe_nvfp4", None)
            resolver = None
            if callable(get_block_m):
                resolver = lambda t: get_block_m(
                    moe_cfg.ep_size,
                    moe_cfg.physical_expert_num,
                    max_t,
                    t,
                    moe_cfg.n_activated_experts,
                )
            return generate_mega_moe_jit_token_counts(
                num_ranks=moe_cfg.ep_size,
                num_experts=moe_cfg.physical_expert_num,
                num_experts_per_rank=moe_cfg.n_local_experts,
                num_topk=moe_cfg.n_activated_experts,
                intermediate_hidden=moe_cfg.moe_inter_dim,
                num_sms=num_sms,
                max_tokens_per_rank=max_t,
                block_m_resolver=resolver,
            )

        def _maybe_warmup_jit_once(self) -> None:
            if not mega_moe_jit_warmup_enabled():
                return
            if torch.cuda.is_current_stream_capturing():
                return
            import deep_gemm
            import torch.distributed as dist

            moe_cfg = self.cfg
            num_sms = resolve_mega_num_sms(deep_gemm, self._device)
            token_counts = self._resolve_warmup_tokens(num_sms, deep_gemm)
            if not token_counts:
                return
            warmup_key = (
                "nvfp4_mega_moe",
                moe_cfg.ep_size,
                moe_cfg.physical_expert_num,
                moe_cfg.n_local_experts,
                moe_cfg.n_activated_experts,
                moe_cfg.dim,
                moe_cfg.moe_inter_dim,
                int(moe_cfg.max_tokens_per_rank),
                float(moe_cfg.swiglu_limit),
                bool(cfg.fast_math),
                num_sms,
                tuple(token_counts),
            )
            if warmup_key in _MEGA_NVFP4_WARMED_KEYS:
                return

            rank = dist.get_rank() if dist.is_initialized() else 0
            if rank == 0:
                logger.info(
                    "[rtp_eval_patch] MegaNvfp4 JIT warmup start: layer=%d tokens=[%s] ep=%d experts=%d",
                    moe_cfg.layer_id,
                    format_token_counts(token_counts),
                    moe_cfg.ep_size,
                    moe_cfg.physical_expert_num,
                )
            _, prev_tmpdir = mega._activate_mega_moe_rank_nvcc_tmpdir(rank)
            try:
                max_t = max(token_counts)
                x = torch.zeros((max_t, moe_cfg.dim), dtype=torch.bfloat16, device=self._device)
                w = torch.zeros((max_t, moe_cfg.n_activated_experts), dtype=torch.float32, device=self._device)
                local_ids = moe_cfg.local_expert_start + (
                    torch.arange(moe_cfg.n_activated_experts, dtype=torch.long, device=self._device)
                    % max(moe_cfg.n_local_experts, 1)
                )
                idx = local_ids.view(1, -1).expand(max_t, -1).contiguous()
                for t in token_counts:
                    dist.barrier()
                    self.forward(x[:t], w[:t], idx[:t])
                    torch.cuda.synchronize(self._device)
                dist.barrier()
            finally:
                mega._restore_tmpdir(prev_tmpdir)
            _MEGA_NVFP4_WARMED_KEYS.add(warmup_key)

        def forward(
            self,
            x: torch.Tensor,
            weights: torch.Tensor,
            indices: torch.Tensor,
            expert_load=None,
            eplb_layer=None,
        ) -> torch.Tensor:
            import deep_gemm

            if self._sym_buf is None or self._out_buf is None:
                self._ensure_buffers()
            num_tokens = int(x.size(0))
            buf = self._sym_buf
            if num_tokens > buf.num_max_tokens_per_rank or num_tokens > self._out_buf.size(0):
                raise RuntimeError(
                    f"[rtp_eval_patch] MegaNvfp4 tokens={num_tokens} exceeds capacity "
                    f"{buf.num_max_tokens_per_rank}"
                )
            stage_mega_nvfp4_inputs(x, indices, weights, buf)
            self.finalize_routing(buf.topk_idx[:num_tokens], buf.topk_weights[:num_tokens], eplb_layer)
            sync_cuda_graph_warmup_ranks(
                f"rtp_eval_patch.mega_nvfp4.layer{self.cfg.layer_id}.before_deepgemm", x.device
            )
            y = self._out_buf[:num_tokens]
            deep_gemm.nvfp4_nvfp4_mega_moe(
                y,
                (self._l1_w, self._l1_sf, self._l1_gsf),
                (self._l2_w, self._l2_sf, self._l2_gsf),
                buf,
                recipe=(1, 1, 16),
                activation="swiglu",
                activation_clamp=(self.cfg.swiglu_limit if self.cfg.swiglu_limit > 0 else None),
                fast_math=cfg.fast_math,
                cumulative_local_expert_recv_stats=(
                    expert_load.expert_token_counts if expert_load is not None else None
                ),
            )
            return y

    class LocalNvfp4Strategy(strategy_base.RoutedExpertsStrategy):
        """Exact training-aligned NVFP4 routed-expert executor for EP == 1 / single-GPU tests."""

        name = "local_loop"
        routed_includes_shared = False

        @classmethod
        def can_handle(cls, moe_cfg: strategy_base.MoeCfg) -> bool:
            return True

        def setup_weights(self, layer_weights: dict[str, torch.Tensor]) -> None:
            if V41_NVFP4_L1_W in layer_weights:
                self._l1_w = layer_weights.pop(V41_NVFP4_L1_W)
                self._l1_sf = layer_weights.pop(V41_NVFP4_L1_SF)
                self._l1_gsf = layer_weights.pop(V41_NVFP4_L1_GSF)
                self._l2_w = layer_weights.pop(V41_NVFP4_L2_W)
                self._l2_sf = layer_weights.pop(V41_NVFP4_L2_SF)
                self._l2_gsf = layer_weights.pop(V41_NVFP4_L2_GSF)
                layer_weights.pop(V41_NVFP4_PACKED_FLAG, None)
            else:
                from rtp_llm.utils.model_weight import W

                w1 = layer_weights.pop(W.v4_routed_w1_w)
                w3 = layer_weights.pop(W.v4_routed_w3_w)
                w2 = layer_weights.pop(W.v4_routed_w2_w)
                (
                    (self._l1_w, self._l1_sf, self._l1_gsf),
                    (self._l2_w, self._l2_sf, self._l2_gsf),
                ) = quantize_mega_nvfp4_experts(
                    w1, w3, w2, split_gate_up=split_gate_up, pack_for_deepgemm=False
                )
                del w1, w3, w2

        def get_eplb_weights(self) -> tuple[torch.Tensor, ...]:
            return (
                self._l1_w,
                self._l1_sf,
                self._l1_gsf,
                self._l2_w,
                self._l2_sf,
                self._l2_gsf,
            )

        def forward(
            self,
            x: torch.Tensor,
            weights: torch.Tensor,
            indices: torch.Tensor,
            expert_load=None,
            eplb_layer=None,
        ) -> torch.Tensor:
            num_tokens, hidden = int(x.size(0)), int(x.size(1))
            if num_tokens == 0:
                return torch.empty((0, hidden), dtype=torch.bfloat16, device=x.device)

            self.finalize_routing(indices, weights, eplb_layer)
            inter = int(self.cfg.moe_inter_dim)
            limit = float(self.cfg.swiglu_limit)

            # Per-token FC1 activation NVFP4 quantization.
            x_q, x_sf, x_gsf = quantize_nvfp4_per_token_torch(x)
            x_deq = dequantize_nvfp4_block16_torch(x_q, x_sf, x_gsf.unsqueeze(-1), out_dtype=torch.float32)

            out = torch.zeros((num_tokens, hidden), dtype=torch.float32, device=x.device)
            start = int(self.cfg.local_expert_start)
            end = int(self.cfg.local_expert_end)
            for global_e in range(start, end):
                tok_idx, slot_idx = torch.where(indices == global_e)
                if tok_idx.numel() == 0:
                    continue
                local_e = global_e - start
                wg = dequantize_nvfp4_block16_torch(
                    self._l1_w[local_e, :inter],
                    self._l1_sf[local_e, :inter],
                    self._l1_gsf[local_e, 0],
                    out_dtype=torch.float32,
                )
                wu = dequantize_nvfp4_block16_torch(
                    self._l1_w[local_e, inter:],
                    self._l1_sf[local_e, inter:],
                    self._l1_gsf[local_e, 1],
                    out_dtype=torch.float32,
                )
                wd = dequantize_nvfp4_block16_torch(
                    self._l2_w[local_e],
                    self._l2_sf[local_e],
                    self._l2_gsf[local_e],
                    out_dtype=torch.float32,
                )
                xe = x_deq.index_select(0, tok_idx)
                gate = (xe @ wg.T).to(torch.bfloat16)
                up = (xe @ wu.T).to(torch.bfloat16)
                if limit > 0:
                    gate = gate.clamp(-limit, limit)
                    up = up.clamp(-limit, limit)
                activated = F.silu(gate.float()) * up.float()
                we = weights[tok_idx, slot_idx].float().unsqueeze(-1)
                weighted = activated * we
                mq, msf, mgsf = quantize_mega_nvfp4_fc2_torch(weighted)
                mid_deq = dequantize_nvfp4_block16_torch(mq, msf, mgsf, out_dtype=torch.float32)
                ye = (mid_deq @ wd.T).to(torch.bfloat16).float()
                out.index_add_(0, tok_idx, ye)
            return out.to(torch.bfloat16)

    # Disable incompatible MXFP4 / MXFP8-SE strategies for V4.1 NVFP4 runs and install ours.
    mega_se.MegaMoEStrategySE.can_handle = classmethod(lambda cls, moe_cfg: False)
    grouped_fp4.GroupedFP4Strategy.can_handle = classmethod(lambda cls, moe_cfg: False)

    new_priority = [MegaNvfp4Strategy, LocalNvfp4Strategy]
    for cls in strategy_base._STRATEGY_PRIORITY:
        if cls.name not in ("mega", "mega_se", "grouped_fp4", "local_loop"):
            new_priority.append(cls)
    strategy_base._STRATEGY_PRIORITY[:] = new_priority
    strategy_base._rtp_eval_patch_nvfp4_installed = True
    logger.info(
        "[rtp_eval_patch] Registered MegaNvfp4Strategy (EP>1) and LocalNvfp4Strategy (EP=1) "
        "(split_gate_up=%s, fast_math=%s)",
        split_gate_up,
        cfg.fast_math,
    )


def _install_kv_cache_hooks(cfg: EvalPatchConfig) -> None:
    """Switch V4.1 Global KV pools to 528B block-32 UE8M0 FP8 for Epoch 1 (``kv_cache=fp8``).

    For Epoch 2 (``kv_cache=nvfp4_block16``), RTP-LLM's native 288B block-16 E4M3 NVFP4
    Global KV + 528B FP8 SWA KV + 68B FP4 Indexer is already bit-exact and left untouched.
    """
    if cfg.kv_cache != "fp8":
        return

    from rtp_llm.models import dsv41_kv_cache
    from rtp_llm.models.dsv4_kv_cache import CSA_KV_TAG, HCA_KV_TAG
    from rtp_llm.models_py.modules.dsv41.attn_type import CSA_KV, HCA_KV
    from rtp_llm.models_py.modules.dsv41.fp8 import (
        _v41_fp4_triton,
        _v41_prefill_pools,
        _v41_swa_triton,
        attention_v41,
    )

    if getattr(dsv41_kv_cache, "_rtp_eval_patch_fp8_global_kv_hooked", False):
        return

    # Under 528B FP8 Global KV, the 288B-only fused decode_global / full_overlap paths are
    # bypassed; keep sparse-plan helpers on the capturing stream so CUDA graph capture does
    # not observe an uncaptured cross-stream dependency (cudaErrorStreamCaptureIsolation).
    os.environ.setdefault("DSV41_OVERLAP_SPARSE_PLAN", "0")
    os.environ.setdefault("DSV41_OVERLAP_GLOBAL_QKV", "0")
    os.environ.setdefault("DSV41_FULL_DECODE_MULTISTREAM", "0")

    # 1. KV cache descriptor sizing: 288B -> 528B for CSA_KV / HCA_KV global pools.
    orig_build_descs = dsv41_kv_cache.build_v41_kv_cache_spec_descs

    @functools.wraps(orig_build_descs)
    def _patched_build_descs(*args, **kwargs):
        descs = orig_build_descs(*args, **kwargs)
        seen: set[int] = set()
        for layer_descs in descs:
            for desc in layer_descs:
                if id(desc) in seen:
                    continue
                seen.add(id(desc))
                if getattr(desc, "tag", None) in (CSA_KV_TAG, HCA_KV_TAG):
                    desc.entry_elems = FP8_KV_528_ENTRY_BYTES
                    desc.block_stride_bytes_alignment = _FP8_GLOBAL_BLOCK_ALIGNMENT
        return descs

    dsv41_kv_cache.build_v41_kv_cache_spec_descs = _patched_build_descs

    orig_configure_kv = dsv41_kv_cache.configure_v41_kv_cache

    @functools.wraps(orig_configure_kv)
    def _patched_configure_kv(model_config, kv_cache_config=None):
        orig_configure_kv(model_config, kv_cache_config)
        seed = int(getattr(model_config, "cache_key_hash_seed", 1) or 1)
        mixed = hashlib.blake2b(f"{seed}:global_fp8_528".encode("ascii"), digest_size=8).digest()
        model_config.cache_key_hash_seed = (int.from_bytes(mixed, "big") & (2**63 - 1)) or 1

    dsv41_kv_cache.configure_v41_kv_cache = _patched_configure_kv

    # 2. AttentionV41FP8 pool_spec width: 288B -> 528B (auto-disables 288B-only mega/decode_global/prefill_global).
    orig_attn_init = attention_v41.AttentionV41FP8.__init__

    @functools.wraps(orig_attn_init)
    def _patched_attn_init(self, *args, **kwargs):
        orig_attn_init(self, *args, **kwargs)
        self._pool_spec[CSA_KV] = (torch.uint8, FP8_KV_528_ENTRY_BYTES)
        self._pool_spec[HCA_KV] = (torch.uint8, FP8_KV_528_ENTRY_BYTES)

    attention_v41.AttentionV41FP8.__init__ = _patched_attn_init

    # Under CP prefill, stream_metadata enables direct_map=True which asserts prefill_global.compress_main
    # succeeds (288B-only). Disable stream_metadata when global pools are 528B FP8 so CP prefill cleanly
    # uses the non-mapped fallback compressor + 528B FP8 KV writer.
    if hasattr(attention_v41.AttentionV41FP8, "_stream_metadata_supported"):
        orig_stream_meta = attention_v41.AttentionV41FP8._stream_metadata_supported

        @functools.wraps(orig_stream_meta)
        def _patched_stream_meta(self, *args, **kwargs):
            spec = getattr(self, "_pool_spec", {}).get(CSA_KV)
            if spec is not None and int(spec[1]) == FP8_KV_528_ENTRY_BYTES:
                return False
            return orig_stream_meta(self, *args, **kwargs)

        attention_v41.AttentionV41FP8._stream_metadata_supported = _patched_stream_meta

    # 3. Disable 288B-hardcoded prefill pool gather fast path when main_pool is 528B.
    orig_try_gather = _v41_prefill_pools.try_gather_prefill_pools

    @functools.wraps(orig_try_gather)
    def _patched_try_gather(attn, main_pool, index_pool, ends, seq_ends, *args, **kwargs):
        if main_pool is not None and main_pool.ndim >= 1 and int(main_pool.shape[-1]) == FP8_KV_528_ENTRY_BYTES:
            return None
        return orig_try_gather(attn, main_pool, index_pool, ends, seq_ends, *args, **kwargs)

    _v41_prefill_pools.try_gather_prefill_pools = _patched_try_gather

    # 4. Width-dispatched 528B FP8 <-> 288B FP4 global KV codecs (preserves 288B private JIT warmup pools).
    orig_insert = _v41_fp4_triton.quantize_and_insert_k_cache_fp4
    orig_gather = _v41_fp4_triton.gather_k_cache_bytes_fp4
    orig_dequant_bytes = _v41_fp4_triton.dequantize_k_cache_bytes_fp4
    orig_dequant_slots = _v41_fp4_triton.dequantize_k_cache_slots_fp4

    @functools.wraps(orig_insert)
    def _patched_insert(k: torch.Tensor, k_cache: torch.Tensor, slot_mapping: torch.Tensor) -> None:
        if int(k_cache.shape[-1]) == FP8_KV_528_ENTRY_BYTES:
            _v41_swa_triton.quantize_and_insert_swa_k_cache(k, k_cache, slot_mapping)
            return
        orig_insert(k, k_cache, slot_mapping)

    @functools.wraps(orig_gather)
    def _patched_gather(pool_3d: torch.Tensor, slot_indices: torch.Tensor) -> torch.Tensor:
        if int(pool_3d.shape[-1]) == FP8_KV_528_ENTRY_BYTES:
            return gather_fp8_kv_bytes_528(pool_3d, slot_indices)
        return orig_gather(pool_3d, slot_indices)

    @functools.wraps(orig_dequant_bytes)
    def _patched_dequant_bytes(
        raw_bytes: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if int(raw_bytes.shape[-1]) == FP8_KV_528_ENTRY_BYTES:
            return dequantize_fp8_kv_bytes_528(raw_bytes, out_dtype=out_dtype, out=out)
        return orig_dequant_bytes(raw_bytes, out_dtype=out_dtype, out=out)

    @functools.wraps(orig_dequant_slots)
    def _patched_dequant_slots(
        pool_3d: torch.Tensor,
        slot_indices: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if int(pool_3d.shape[-1]) == FP8_KV_528_ENTRY_BYTES:
            return _v41_swa_triton.dequantize_swa_k_cache(
                pool_3d, slot_indices, out_dtype=out_dtype, out=out
            )
        return orig_dequant_slots(pool_3d, slot_indices, out_dtype=out_dtype, out=out)

    _v41_fp4_triton.quantize_and_insert_k_cache_fp4 = _patched_insert
    _v41_fp4_triton.gather_k_cache_bytes_fp4 = _patched_gather
    _v41_fp4_triton.dequantize_k_cache_bytes_fp4 = _patched_dequant_bytes
    _v41_fp4_triton.dequantize_k_cache_slots_fp4 = _patched_dequant_slots

    dsv41_kv_cache._rtp_eval_patch_fp8_global_kv_hooked = True
    logger.info(
        "[rtp_eval_patch] Enabled DeepSeek-V4.1 Epoch-1 528B block-32 UE8M0 FP8 Global KV cache "
        "(native FlashMLA 528B+528B dual-pool sparse decode)"
    )


def _install_mmap_cleanup_hook(cfg: EvalPatchConfig) -> None:
    """Close safetensors mmap handles after each layer load to cap host RSS on FUSE checkpoints."""
    if not cfg.close_mmap_handles:
        return
    from rtp_llm.model_loader.loader import ModelLoader

    if getattr(ModelLoader, "_rtp_eval_patch_mmap_hooked", False):
        return

    orig_load_layer = ModelLoader._load_layer_weights

    @functools.wraps(orig_load_layer)
    def _patched_load_layer(self, layer_id: int, device: str):
        try:
            return orig_load_layer(self, layer_id, device)
        finally:
            database = getattr(getattr(self, "_load_config", None), "database", None)
            file_list = getattr(database, "pretrain_file_list", None) if database is not None else None
            if file_list:
                for ckpt_file in file_list:
                    close_fn: Callable[[], None] | None = getattr(ckpt_file, "close_safetensor_handle", None)
                    if close_fn is not None:
                        close_fn()

    ModelLoader._load_layer_weights = _patched_load_layer
    ModelLoader._rtp_eval_patch_mmap_hooked = True


def _install_renderer_hook(cfg: EvalPatchConfig) -> None:
    """Allow ``DeepseekV41Renderer`` to resolve ``encoding/encoding.py`` from fallback paths.

    Megatron-Bridge QAD checkpoints export weights, config, and tokenizer files without
    duplicating the upstream ``encoding/`` helper folder. When ``<ckpt>/encoding/encoding.py``
    is absent, search ``RTP_EVAL_PATCH_ENCODING_DIR`` and ``TOKENIZER_PATH`` in order.
    """
    try:
        from rtp_llm.config.dsv41_config import V41Config
        from rtp_llm.multimodal.multimodal_mixins.deepseek_v41.deepseek_v41_processor import (
            V41ImageProcessorConfig,
        )
        from rtp_llm.openai.renderers.deepseekv41_renderer import DeepseekV41Renderer
    except Exception:
        return

    if getattr(DeepseekV41Renderer, "_rtp_eval_patch_encoding_hooked", False):
        return

    orig_load_encoding = DeepseekV41Renderer._load_encoding_module

    def _resolve_encoding_script(self, ckpt_path: str) -> str | None:
        candidates: list[str] = []
        env_dir = (os.environ.get("RTP_EVAL_PATCH_ENCODING_DIR") or "").strip()
        if env_dir:
            candidates.extend(
                [
                    os.path.join(env_dir, "encoding.py"),
                    os.path.join(env_dir, "encoding", "encoding.py"),
                ]
            )
        for base in (
            os.environ.get("TOKENIZER_PATH"),
            getattr(getattr(self, "renderer_params", None), "tokenizer_path", None),
        ):
            if base:
                candidates.append(os.path.join(str(base), "encoding", "encoding.py"))
        for candidate in candidates:
            if os.path.isfile(candidate):
                return candidate
        return None

    @functools.wraps(orig_load_encoding)
    def _patched_load_encoding(self, ckpt_path: str):
        primary = os.path.join(ckpt_path, "encoding", "encoding.py")
        if os.path.isfile(primary):
            return orig_load_encoding(self, ckpt_path)
        fallback = _resolve_encoding_script(self, ckpt_path)
        if fallback is None:
            return orig_load_encoding(self, ckpt_path)
        spec = importlib.util.spec_from_file_location("rtp_deepseek_v41_encoding", fallback)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load V4.1 fallback encoder: {fallback}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        v41_cfg = V41Config.from_path(ckpt_path)
        self.image_token_id = v41_cfg.image_token_id
        self.image_processor_config = V41ImageProcessorConfig.from_model_config(v41_cfg)
        logger.info(
            "[rtp_eval_patch] Loaded DeepSeek-V4.1 encoding.py from fallback path %s",
            fallback,
        )
        return module

    DeepseekV41Renderer._load_encoding_module = _patched_load_encoding
    DeepseekV41Renderer._rtp_eval_patch_encoding_hooked = True


def install_deepseek_v41_patch(cfg: EvalPatchConfig) -> None:
    """Install all DeepSeek-V4.1-Flash real-quantization hooks into RTP-LLM."""
    global _ACTIVE_CFG
    _ACTIVE_CFG = cfg
    _install_config_hook(cfg)
    _install_renderer_hook(cfg)
    _install_weight_hooks(cfg)
    _install_engram_hook(cfg)
    _install_moe_strategy_hooks(cfg)
    _install_kv_cache_hooks(cfg)
    _install_mmap_cleanup_hook(cfg)


register_adapter("deepseek_v41", install_deepseek_v41_patch)
