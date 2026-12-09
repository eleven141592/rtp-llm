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

"""RTP-LLM native ``--hot_hook_config`` bridge for zero-rebuild runtime injection.

Allows injecting ``rtp_eval_patch`` into an unmodified RTP-LLM image or local checkout
via ``RTP_HOT_HOOK_CONFIG=/path/to/hot_hook.json`` during rapid development and
numerical parity testing. For production Whale / Chimp3 images, ``auto_install_from_env()``
is called directly during backend startup.
"""

from __future__ import annotations

import logging
from typing import Any

from rtp_llm.eval_patch import auto_install_from_env


logger = logging.getLogger(__name__)


def install_hook(*_args: Any, **_kwargs: Any) -> None:
    """Entry point invoked by RTP-LLM's ``hot_hook_runtime`` when configured."""
    installed = auto_install_from_env()
    if installed:
        logger.info("[rtp_eval_patch] Hot-hook installed adapters: %s", installed)
