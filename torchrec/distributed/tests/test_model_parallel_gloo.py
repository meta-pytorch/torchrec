#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from torchrec.distributed.test_utils.test_model_parallel import _ModelParallelBase
from torchrec.distributed.test_utils.test_model_parallel_base import (
    ModelParallelSparseOnlyBase,
    ModelParallelStateDictBase,
)

# CPU tests for Gloo.


# pyrefly: ignore [invalid-inheritance]
class ModelParallelTestGloo(_ModelParallelBase):
    backend = "gloo"


del _ModelParallelBase


class ModelParallelStateDictTestGloo(ModelParallelStateDictBase):
    backend = "gloo"


class ModelParallelSparseOnlyTestGloo(ModelParallelSparseOnlyBase):
    backend = "gloo"


del ModelParallelSparseOnlyBase
del ModelParallelStateDictBase
