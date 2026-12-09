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

"""Runtime configuration for RTP-LLM QAT/QAD real-quantization evaluation patches."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal


SchemeName = Literal["nvfp4_mega_fp8", "nvfp4_fp8", "fp8", "none"]
KVCacheMode = Literal["fp8", "nvfp4_block16", "nvfp4", "none"]
ModelFilter = Literal["auto", "deepseek_v41", "glm53", "hy4_flash", "glm54"]


def _env_get(primary: str, default: str | None = None) -> str | None:
    raw = os.environ.get(primary)
    return raw if raw is not None else default


def _env_bool(primary: str, default: bool) -> bool:
    raw = _env_get(primary)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class EvalPatchConfig:
    """Configuration matching Megatron-Bridge QATConfig for RTP-LLM real-quant evaluation.

    Environment variables:
        RTP_EVAL_PATCH_ENABLE: Master enable switch (default ``0`` — dormant unless explicitly enabled).
        RTP_EVAL_PATCH_MODEL: Model adapter filter (``auto``, ``deepseek_v41``, ``glm53``,
            ``hy4_flash``, ``glm54``). Defaults to ``auto`` (installs all registered model-type-guarded
            adapters so one package cleanly serves every model family).
        RTP_EVAL_PATCH_SCHEME: Quantization scheme:
            - ``nvfp4_mega_fp8`` (default): W8A8 FP8 (128x128 UE8M0) ordinary/shared linears +
              SM100 DeepGEMM ``nvfp4_nvfp4_mega_moe`` W4A4 routed experts (split gate/up GSF).
            - ``nvfp4_fp8``: Legacy shared-W1-amax NVFP4 routed experts + FP8 linears.
            - ``fp8``: All-FP8 128x128 UE8M0.
            - ``none``: Disabled passthrough.
        RTP_EVAL_PATCH_KV_CACHE: KV cache quantization contract:
            - ``fp8`` (default for DeepSeek-V4.1 Epoch 1): Both sliding-window and compressed global KV
              use block-32 UE8M0 FP8 (528 B/token).
            - ``nvfp4_block16`` (DeepSeek-V4.1 Epoch 2): Sliding-window KV uses block-32 UE8M0 FP8
              (528 B/token); compressed global KV uses single-level block-16 E4M3 NVFP4 (288 B/token).
            - ``nvfp4``: Two-level per-row NVFP4 MLA KV cache (legacy GLM-5.3).
            - ``none``: No KV cache override.
        RTP_EVAL_PATCH_ONLINE_QUANT: Enable online quantization when loading pure-BF16 QAD checkpoints
            that lack ``.scale`` tensors (default ``1``).
        RTP_EVAL_PATCH_CLOSE_MMAP_HANDLES: Close safetensors mmap handles after loading each layer to
            prevent host RSS accumulation on FUSE-backed multi-hundred-shard checkpoints (default ``1``).
        RTP_EVAL_PATCH_FAST_MATH: Pass ``fast_math=True`` to ``nvfp4_nvfp4_mega_moe`` (default ``0``
            for strict training alignment).
        RTP_EVAL_PATCH_WARMUP_MEGA_MOE: Pre-compile DeepGEMM ``nvfp4_nvfp4_mega_moe`` JIT buckets during
            model initialization before CUDA graph capture (default ``1``).
    """

    enabled: bool = False
    model: ModelFilter = "auto"
    scheme: SchemeName = "nvfp4_mega_fp8"
    kv_cache: KVCacheMode = "fp8"
    online_quant: bool = True
    close_mmap_handles: bool = True
    fast_math: bool = False
    warmup_mega_moe: bool = True

    def allows_model(self, name: str) -> bool:
        """Return whether the adapter for ``name`` should be installed."""
        return self.model == "auto" or self.model == name

    @classmethod
    def from_env(cls) -> EvalPatchConfig:
        """Parse configuration from ``RTP_EVAL_PATCH_*`` environment variables."""
        enabled = _env_bool("RTP_EVAL_PATCH_ENABLE", False)
        model = (_env_get("RTP_EVAL_PATCH_MODEL", "auto") or "auto").strip().lower()
        if model not in {"auto", "deepseek_v41", "glm53", "hy4_flash", "glm54"}:
            raise ValueError(
                f"Unsupported RTP_EVAL_PATCH_MODEL={model!r}; "
                "expected auto, deepseek_v41, glm53, hy4_flash, or glm54"
            )
        scheme = (_env_get("RTP_EVAL_PATCH_SCHEME", "nvfp4_mega_fp8") or "nvfp4_mega_fp8").strip().lower()
        if scheme not in {"nvfp4_mega_fp8", "nvfp4_fp8", "fp8", "none"}:
            raise ValueError(
                f"Unsupported RTP_EVAL_PATCH_SCHEME={scheme!r}; "
                "expected nvfp4_mega_fp8, nvfp4_fp8, fp8, or none"
            )
        kv_cache = (_env_get("RTP_EVAL_PATCH_KV_CACHE", "fp8") or "fp8").strip().lower()
        if kv_cache not in {"fp8", "nvfp4_block16", "nvfp4", "none"}:
            raise ValueError(
                f"Unsupported RTP_EVAL_PATCH_KV_CACHE={kv_cache!r}; "
                "expected fp8, nvfp4_block16, nvfp4, or none"
            )
        return cls(
            enabled=enabled,
            model=model,  # type: ignore[arg-type]
            scheme=scheme,  # type: ignore[arg-type]
            kv_cache=kv_cache,  # type: ignore[arg-type]
            online_quant=_env_bool("RTP_EVAL_PATCH_ONLINE_QUANT", True),
            close_mmap_handles=_env_bool("RTP_EVAL_PATCH_CLOSE_MMAP_HANDLES", True),
            fast_math=_env_bool("RTP_EVAL_PATCH_FAST_MATH", False),
            warmup_mega_moe=_env_bool("RTP_EVAL_PATCH_WARMUP_MEGA_MOE", True),
        )
