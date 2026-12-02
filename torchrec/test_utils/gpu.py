#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import json
import logging
import os

import torch

logger: logging.Logger = logging.getLogger(__name__)


def require_cuda_devices(minimum: int) -> None:
    available = torch.cuda.is_available()
    count = torch.cuda.device_count()
    logger.warning(
        "GPU test runtime: %s",
        json.dumps(
            {
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "hip": torch.version.hip,
                "cuda_available": available,
                "visible_devices": count,
                "required_devices": minimum,
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            }
        ),
    )
    if not available or count < minimum:
        raise RuntimeError(
            f"GPU coverage requires {minimum} allocated CUDA devices; "
            f"CUDA available={available}, visible devices={count}"
        )
    logger.warning(
        "GPU test devices: %s",
        json.dumps(
            {
                "cudnn": torch.backends.cudnn.version(),
                "nccl": (
                    torch.cuda.nccl.version()
                    if torch.distributed.is_nccl_available()
                    else None
                ),
                "devices": [
                    {
                        "index": index,
                        "name": torch.cuda.get_device_name(index),
                        "capability": torch.cuda.get_device_capability(index),
                    }
                    for index in range(count)
                ],
            }
        ),
    )
