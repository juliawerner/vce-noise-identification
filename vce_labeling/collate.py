# Copyright (c) 2022 University of Tübingen.
# Copyright (c) 2026 the vce-noise-identification authors.
#
# vision_collate_fn is adapted from Hannah (hannah/datasets/collate.py,
# https://github.com/ekut-es/hannah).
# SPDX-License-Identifier: Apache-2.0
# See the LICENSE and NOTICE files for the full terms and attribution.
"""Custom collate function for dict-based VCE image batches."""

import collections
import re

import torch

_np_str_obj_pattern = re.compile(r"[SaUO]")
_err_msg = "collate: unsupported element type {}"


def vision_collate_fn(batch):
    """Collate a list of dicts (data, labels, metadata) into a batched dict."""
    elem = batch[0]
    if isinstance(elem, torch.Tensor):
        return torch.stack(batch, 0)
    elif isinstance(elem, float):
        return torch.tensor(batch, dtype=torch.float64)
    elif isinstance(elem, int):
        return torch.tensor(batch)
    elif isinstance(elem, (str, bytes)):
        return batch
    elif isinstance(elem, collections.abc.Mapping):
        try:
            return type(elem)({k: vision_collate_fn([d[k] for d in batch]) for k in elem})
        except TypeError:
            return {k: vision_collate_fn([d[k] for d in batch]) for k in elem}
    elif isinstance(elem, tuple) and hasattr(elem, "_fields"):
        return type(elem)(*(vision_collate_fn(s) for s in zip(*batch)))
    elif isinstance(elem, collections.abc.Sequence):
        return batch

    elem_type = type(elem)
    if elem_type.__module__ == "numpy":
        if elem_type.__name__ in ("ndarray", "memmap"):
            if _np_str_obj_pattern.search(elem.dtype.str) is not None:
                raise TypeError(_err_msg.format(elem.dtype))
            return torch.stack([torch.as_tensor(b) for b in batch])
        elif elem.shape == ():
            return torch.as_tensor(batch)

    raise TypeError(_err_msg.format(type(elem)))
