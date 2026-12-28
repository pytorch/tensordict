# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import functools
import os

__all__ = [
    "_decode_key_from_filesystem",
    "_encode_key_for_filesystem",
    "_get_robust_key_setting_with_warning",
    "_is_safe_legacy_key",
]

_FS_UNSAFE_CHARS = set('/<>:"|?*\\ \0%')
_FS_UNSAFE_CHARS.update(chr(i) for i in range(32))
_FS_UNSAFE_CHARS.add(chr(127))
_FS_ENCODE_TABLE = str.maketrans({c: f"%{ord(c):02X}" for c in _FS_UNSAFE_CHARS})


def _encode_key_for_filesystem(key: str, *, robust: bool = True) -> str:
    """Encode a TensorDict key to be safe for filesystem paths."""
    if not robust:
        return key
    # a subclass of str can have an __eq__ of its own, which would mix up keys
    encode = _encode_key if type(key) is str else _encode_key.__wrapped__
    return encode(key)


@functools.lru_cache(maxsize=4096)
def _encode_key(key: str) -> str:
    # These values do not name a child when used as a path component. A bare
    # "%" cannot be produced by the encoder (literal percent signs become
    # "%25"), so it is an unambiguous representation for the empty key.
    if not key:
        return "%"
    if key in (".", ".."):
        return "%2E" * len(key)

    return key.translate(_FS_ENCODE_TABLE)


def _is_safe_legacy_key(key: str, *, is_collection: bool = False) -> bool:
    """Return whether a raw legacy key stays beneath its memmap prefix."""
    if "/" in key or (os.name == "nt" and "\\" in key):
        return False
    if os.name == "nt" and len(key) >= 2 and key[0].isalpha() and key[1] == ":":
        # A drive-relative path such as ``C:payload`` escapes a prefix on
        # Windows even though it has no slash.
        return False
    return not is_collection or key not in ("", ".", "..")


def _get_robust_key_setting_with_warning(key: str, robust_key) -> bool:
    """Handle the robust_key parameter after the robust default migration."""
    if robust_key is None:
        return True
    return robust_key


def _decode_key_from_filesystem(encoded_key: str) -> str:
    """Decode a filesystem-safe key back to the original TensorDict key."""
    if encoded_key == "%":
        return ""
    decoded_parts = []
    i = 0
    while i < len(encoded_key):
        if encoded_key[i] == "%" and i + 2 < len(encoded_key):
            try:
                hex_str = encoded_key[i + 1 : i + 3]
                char_code = int(hex_str, 16)
                decoded_parts.append(chr(char_code))
                i += 3
            except ValueError:
                decoded_parts.append(encoded_key[i])
                i += 1
        else:
            decoded_parts.append(encoded_key[i])
            i += 1

    return "".join(decoded_parts)
