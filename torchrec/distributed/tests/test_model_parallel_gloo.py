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


class ModelParallelTestGloo(_ModelParallelBase):
    backend = "gloo"

    # Always skipped on Gloo (see the skipTest guards in _ModelParallelBase);
    # None keeps unittest from collecting them.
    test_sharding_rw = None  # pyre-ignore[15]
    test_sharding_twrw = None  # pyre-ignore[15]
    test_sharding_variable_batch = None  # pyre-ignore[15]


del _ModelParallelBase


class ModelParallelStateDictTestGloo(ModelParallelStateDictBase):
    backend = "gloo"


class ModelParallelSparseOnlyTestGloo(ModelParallelSparseOnlyBase):
    backend = "gloo"


del ModelParallelSparseOnlyBase
del ModelParallelStateDictBase
