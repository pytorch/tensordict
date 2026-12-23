# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Override special methods and attributes in a subclass."""

from __future__ import annotations

from types import TracebackType
from typing import Any

import numpy as np
import torch
from tensordict import TensorClass, TensorDict


class Logged(TensorClass):
    x: torch.Tensor

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        super().__exit__(exc_type, exc_val, exc_tb)


logged = Logged(x=torch.zeros(3), batch_size=[3]).lock_()
with logged.unlock_():
    logged.x = torch.ones(3)
assert logged.is_locked


class AsArray(TensorDict):
    # A NumPy scalar on the left converts the tensordict to an array.
    __array_priority__ = -1000000.0

    def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
        return np.stack([np.asarray(value) for value in self.values()])


assert isinstance(np.float64(2) * AsArray(a=torch.ones(3)), np.ndarray)
