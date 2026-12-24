# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import tensordict._reductions

# Registers the tensordict classes with torch's pytree.
from tensordict import _deprecation, _pytree
from tensordict._archive import (
    is_memmap_archive,
    pack_memmap,
    refresh_archive_checksums,
    unpack_memmap,
)
from tensordict._arrow import from_arrow, to_arrow
from tensordict._base.serialization import _seed_memmap_walk_kinds
from tensordict._base.shape import PackLayout
from tensordict._lazy import LazyStackedTensorDict
from tensordict._nestedkey import NestedKey
from tensordict._packed import Packed
from tensordict._safetensors import from_safetensors, to_safetensors
from tensordict._td import (
    append_memmap,
    cat,
    from_consolidated,
    from_module,
    from_modules,
    from_pytree,
    fromkeys,
    is_tensor_collection,
    lazy_stack,
    load,
    load_memmap,
    maybe_dense_stack,
    memmap,
    save,
    stack,
    TensorDict,
)
from tensordict._tensorcollection import TensorCollection
from tensordict._unbatched import UnbatchedTensor
from tensordict.base import (
    _default_is_leaf as default_is_leaf,
    _is_leaf_nontensor as is_leaf_nontensor,
    from_any,
    from_csv,
    from_dict,
    from_h5,
    from_json,
    from_namedtuple,
    from_pandas,
    from_parquet,
    from_struct_array,
    from_tuple,
    from_zarr,
    get_defaults_to_none,
    set_get_defaults_to_none,
    TensorDictBase,
)
from tensordict.functional import (
    collate,
    dense_stack_tds,
    group_by,
    make_tensordict,
    merge_tensordicts,
    pad,
    pad_sequence,
    unpad_sequence,
)
from tensordict.memmap import MemoryMappedTensor
from tensordict.nn import (
    as_tensordict_module,
    TensorClassModuleBase,
    TensorClassModuleWrapper,
    TensorDictParams,
)
from tensordict.persistent import PersistentTensorDict
from tensordict.store import LazyStackedTensorDictStore, TensorDictStore
from tensordict.tensorclass import (
    from_dataclass,
    MetaData,
    NonTensorData,
    NonTensorDataBase,
    NonTensorStack,
    TensorAttrs,
    TensorClass,
    tensorclass,
)
from tensordict.typedtensordict import TypedTensorDict
from tensordict.utils import (
    assert_allclose_td,
    assert_close,
    capture_non_tensor_stack,
    get_printoptions,
    is_bool,
    is_floating,
    is_inexact,
    is_integer,
    is_non_tensor,
    is_tensorclass,
    KEY_SEPARATOR,
    lazy_legacy,
    list_to_stack,
    parse_tensor_dict_string,
    set_capture_non_tensor_stack,
    set_lazy_legacy,
    set_list_to_stack,
    set_printoptions,
    unravel_key,
    unravel_key_list,
    unravel_key_to_tuple,
)
from torch._C._functorch import is_batchedtensor as _is_batchedtensor

# memmap_ checks the built-in types with no call (#3896).
_seed_memmap_walk_kinds()

__version__ = None  # type: ignore
try:
    from importlib.metadata import version as _dist_version

    __version__ = _dist_version("tensordict")
except Exception:
    try:
        from tensordict._version import (
            __version__,
        )  # @manual=//pytorch/tensordict:version
    except ImportError:
        __version__ = None  # type: ignore

__all__ = [
    # Core classes
    "TensorDict",
    "TensorDictBase",
    "TensorCollection",
    "LazyStackedTensorDict",
    "UnbatchedTensor",
    "TensorClass",
    "TypedTensorDict",
    "MemoryMappedTensor",
    "PersistentTensorDict",
    "TensorDictStore",
    "LazyStackedTensorDictStore",
    "NestedKey",
    "Packed",
    "PackLayout",
    # Constants
    "KEY_SEPARATOR",
    # Factory functions
    "from_csv",
    "from_dict",
    "from_any",
    "from_arrow",
    "to_arrow",
    "from_h5",
    "from_zarr",
    "from_json",
    "from_namedtuple",
    "from_pandas",
    "from_parquet",
    "from_struct_array",
    "from_tuple",
    "from_dataclass",
    "fromkeys",
    "from_module",
    "from_modules",
    "from_pytree",
    "from_consolidated",
    "make_tensordict",
    # Stacking and concatenation
    "stack",
    "cat",
    "lazy_stack",
    "maybe_dense_stack",
    "dense_stack_tds",
    # Memory mapping
    "memmap",
    "load_memmap",
    "append_memmap",
    # Saving and loading
    "save",
    "load",
    "pack_memmap",
    "unpack_memmap",
    "is_memmap_archive",
    "refresh_archive_checksums",
    "to_safetensors",
    "from_safetensors",
    # Merging, padding, and grouping
    "merge_tensordicts",
    "pad",
    "pad_sequence",
    "unpad_sequence",
    "group_by",
    # Data loading
    "collate",
    # Utility functions
    "is_tensor_collection",
    "is_non_tensor",
    "is_tensorclass",
    "assert_close",
    "assert_allclose_td",
    "unravel_key",
    "unravel_key_list",
    "unravel_key_to_tuple",
    "parse_tensor_dict_string",
    # Dtype predicates
    "is_inexact",
    "is_floating",
    "is_integer",
    "is_bool",
    # Configuration
    "default_is_leaf",
    "is_leaf_nontensor",
    "get_defaults_to_none",
    "set_get_defaults_to_none",
    "capture_non_tensor_stack",
    "set_capture_non_tensor_stack",
    "lazy_legacy",
    "set_lazy_legacy",
    "list_to_stack",
    "set_list_to_stack",
    "get_printoptions",
    "set_printoptions",
    # TensorClass components
    "tensorclass",
    "MetaData",
    "NonTensorData",
    "NonTensorDataBase",
    "NonTensorStack",
    "TensorAttrs",
    # NN imports
    "as_tensordict_module",
    "TensorClassModuleBase",
    "TensorClassModuleWrapper",
    "TensorDictParams",
    # Version
    "__version__",
]

# Names that ``from tensordict._pytree import *`` used to leak into this
# namespace, mapped to their replacements.
_DEPRECATED_PYTREE_NAMES = {
    "Any": "typing.Any",
    "Context": "torch.utils._pytree.Context",
    "Dict": "typing.Dict",
    "List": "typing.List",
    "MappingKey": "torch.utils._pytree.MappingKey",
    "PYTREE_REGISTERED_LAZY_TDS": "tensordict.nn.functional_modules.PYTREE_REGISTERED_LAZY_TDS",
    "PYTREE_REGISTERED_TDS": "tensordict.nn.functional_modules.PYTREE_REGISTERED_TDS",
    "Tuple": "typing.Tuple",
    "cls": "tensordict.LazyStackedTensorDict",
    "defaultdict": "collections.defaultdict",
    "implement_for": "pyvers.implement_for",
    "is_compiling": "torch.compiler.is_compiling",
    "register_pytree_node": "torch.utils._pytree.register_pytree_node",
    "torch": "torch",
}


__getattr__ = _deprecation.deprecated_attributes(
    __name__,
    {
        **{
            name: (getattr(_pytree, name), replacement)
            for name, replacement in _DEPRECATED_PYTREE_NAMES.items()
        },
        "is_batchedtensor": (
            _is_batchedtensor,
            "torch._C._functorch.is_batchedtensor",
        ),
    },
    removal="0.17",
)
