# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Set and grow the in_keys and out_keys of tensordict modules."""

from __future__ import annotations

from tensordict import TensorDictBase
from tensordict.nn import TensorDictModule, TensorDictModuleBase
from tensordict.nn.common import TensorDictModuleWrapper
from tensordict.utils import NestedKey
from torch import nn


# #3787: the in_keys and out_keys setters accept nested keys.
class NestedKeysModule(TensorDictModuleBase):
    def __init__(self) -> None:
        super().__init__()
        self.in_keys = [("a", "b")]
        self.out_keys = [("c", "d")]

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        return tensordict


class ClassKeysModule(TensorDictModuleBase):
    in_keys = ["obs"]
    out_keys = ["action"]

    def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
        return tensordict


module = NestedKeysModule()
module.in_keys = ["x", ("y", "z"), ("p", ("q", "r"))]
module.out_keys = ["x", ("y", "z")]
keys: list[NestedKey] = ["u", ("v", "w")]
module.in_keys = keys
module.out_keys = keys
module.out_keys.append("logits")
module.out_keys += [("agent", "logits")]
module.out_keys.remove("logits")
out_keys: list[NestedKey] = module.out_keys

linear = TensorDictModule(nn.Linear(3, 4), in_keys=["obs"], out_keys=["hidden"])
linear.out_keys = [("agent", "hidden")]
wrapper = TensorDictModuleWrapper(linear)
wrapper.out_keys = [("agent", "features")]

assert module.in_keys == ["u", ("v", "w")]
assert out_keys == ["u", ("v", "w"), ("agent", "logits")]
assert ClassKeysModule().in_keys == ["obs"]
assert linear.out_keys == [("agent", "features")]
assert wrapper.out_keys == [("agent", "features")]
