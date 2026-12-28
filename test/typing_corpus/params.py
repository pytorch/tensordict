# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Write entries into a TensorDictParams."""

from __future__ import annotations

import torch
from tensordict import TensorDict
from tensordict.nn import TensorDictParams


def add(params: TensorDictParams, key: str, value: torch.Tensor) -> None:
    params.set(key, value)


params = TensorDictParams(TensorDict(weight=torch.zeros(3)))
add(params, "bias", torch.ones(3))
params.set(("head", "weight"), torch.ones(3), inplace=False)
params["scale"] = torch.ones(3)
with torch.no_grad():
    params.set("weight", torch.ones(3), inplace=True)
assert set(params.keys()) == {"weight", "bias", "head", "scale"}
