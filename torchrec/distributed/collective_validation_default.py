#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# @noautodeps -- internal builds use their own copy of this module.

# Whether collective validation runs when TORCHREC_VALIDATE_COLLECTIVES is unset.
VALIDATE_COLLECTIVES_BY_DEFAULT: bool = False
