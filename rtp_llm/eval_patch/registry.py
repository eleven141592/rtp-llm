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

"""Model-family adapter registry for RTP-LLM QAT/QAD evaluation patches."""

from __future__ import annotations

import logging
from typing import Callable

from rtp_llm.eval_patch.config import EvalPatchConfig


logger = logging.getLogger(__name__)

AdapterInstaller = Callable[[EvalPatchConfig], None]

_ADAPTERS: dict[str, AdapterInstaller] = {}
_INSTALLED: set[str] = set()


def register_adapter(name: str, installer: AdapterInstaller) -> None:
    """Register a model-family patch installer under ``name``."""
    if not name:
        raise ValueError("Adapter name must be non-empty")
    _ADAPTERS[name] = installer


def registered_adapters() -> tuple[str, ...]:
    """Return the names of all registered model adapters."""
    return tuple(_ADAPTERS.keys())


def install_all(cfg: EvalPatchConfig) -> list[str]:
    """Install all enabled adapters matching ``cfg`` (idempotent per adapter)."""
    if not cfg.enabled or cfg.scheme == "none":
        return []
    installed_now: list[str] = []
    for name, installer in _ADAPTERS.items():
        if not cfg.allows_model(name):
            continue
        if name in _INSTALLED:
            continue
        installer(cfg)
        _INSTALLED.add(name)
        installed_now.append(name)
        logger.info(
            "[rtp_eval_patch] Installed adapter %r (scheme=%s, kv_cache=%s, online_quant=%s)",
            name,
            cfg.scheme,
            cfg.kv_cache,
            cfg.online_quant,
        )
    return installed_now
