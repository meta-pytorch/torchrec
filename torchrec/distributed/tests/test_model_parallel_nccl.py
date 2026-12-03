#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from torchrec.distributed.test_utils.test_model_parallel import (
    _ModelParallelNonGlooBase,
)


class ModelParallelTestNccl(_ModelParallelNonGlooBase):
    backend = "nccl"


del _ModelParallelNonGlooBase
