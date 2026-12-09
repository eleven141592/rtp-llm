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

"""RTP-LLM QAT/QAD real-quantization evaluation patch package.

Usage:
    Set ``RTP_EVAL_PATCH_ENABLE=1`` (and optional ``RTP_EVAL_PATCH_SCHEME``,
    ``RTP_EVAL_PATCH_KV_CACHE``, ``RTP_EVAL_PATCH_MODEL``) and call
    :func:`auto_install_from_env` at RTP-LLM backend startup, or pass
    ``--hot_hook_config`` pointing to a JSON referencing
    ``rtp_eval_patch.hot_hook:install_hook``.
"""

from __future__ import annotations

import logging

from rtp_llm.eval_patch import models as _models  # noqa: F401 - populates adapter registry
from rtp_llm.eval_patch.config import EvalPatchConfig
from rtp_llm.eval_patch.registry import install_all, register_adapter, registered_adapters


logger = logging.getLogger(__name__)

__all__ = [
    "EvalPatchConfig",
    "auto_install_from_env",
    "install",
    "register_adapter",
    "registered_adapters",
]


def install(cfg: EvalPatchConfig) -> list[str]:
    """Install RTP-LLM evaluation patches according to ``cfg``."""
    return install_all(cfg)


def auto_install_from_env() -> list[str]:
    """Read ``RTP_EVAL_PATCH_*`` environment variables and install matching adapters.

    Safe to call unconditionally during RTP-LLM process startup: returns ``[]``
    immediately with zero side effects unless ``RTP_EVAL_PATCH_ENABLE=1``.
    """
    cfg = EvalPatchConfig.from_env()
    if not cfg.enabled:
        return []
    return install(cfg)
