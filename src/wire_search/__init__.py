"""Compatibility data types used by the Full32 proxy interface.

The public compatibility layer accepts an explicitly supplied authorized local
parquet and never downloads or bundles a dataset.
"""

from .data import (
    DatasetProxySimulator,
    DanSimulator,
    S_PARAM_ORDER,
    Signature,
    TamperSimulator,
)

__all__ = [
    "Signature",
    "TamperSimulator",
    "DatasetProxySimulator",
    "DanSimulator",
    "S_PARAM_ORDER",
]
