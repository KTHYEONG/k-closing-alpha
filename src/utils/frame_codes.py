"""Memory-lean views of high-cardinality label columns (no src imports)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.indexers import BaseIndexer


def shared_object_values(values: pd.Series) -> np.ndarray:
    """Element-wise equal to ``values.to_numpy(dtype=object)``, with one shared object per distinct value.

    Millions of rows over a few thousand symbols otherwise allocate one Python string per row.

    Returns:
        Object array aligned with values; missing entries are ``np.nan``.
    """
    codes, uniques = pd.factorize(values)
    out = np.full(len(codes), np.nan, dtype=object)
    present = codes >= 0
    out[present] = np.asarray(uniques, dtype=object)[codes[present]]
    return out


def group_codes(values: pd.Series) -> np.ndarray:
    """Float group codes in first-appearance order: the same partition as ``values`` with NaN for missing.

    groupby drops NaN keys, so these codes group exactly like the original labels without re-hashing strings.
    """
    codes: np.ndarray = np.asarray(pd.factorize(values)[0], dtype=np.float64)
    codes[codes < 0] = np.nan
    return codes


_ROLLING_FUNCS: frozenset[str] = frozenset({"sum", "mean", "std", "min", "max", "count"})
_FLOATING_DTYPES: tuple[object, ...] = (
    np.dtype(np.float32),
    np.dtype(np.float64),
    pd.Float32Dtype(),
    pd.Float64Dtype(),
)


class _ContiguousGroupIndexer(BaseIndexer):  # type: ignore[misc]
    """Trailing windows of ``window_size`` rows, clipped so they never reach before the row's group start."""

    def __init__(self, window_size: int, group_start: np.ndarray) -> None:
        super().__init__(window_size=window_size)
        self._group_start = group_start

    def get_window_bounds(
        self,
        num_values: int = 0,
        min_periods: int | None = None,
        center: bool | None = None,
        closed: str | None = None,
        step: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        end = np.arange(1, num_values + 1, dtype=np.int64)
        start = np.maximum(end - self.window_size, self._group_start).astype(np.int64)
        return start, end


def rolling_by_contiguous_group(
    series: pd.Series, labels: pd.Series | np.ndarray, window: int, min_periods: int, func: str
) -> pd.Series | None:
    """Equivalent of ``series.groupby(labels).rolling(window, min_periods).<func>()`` aligned to ``series.index``.

    Returns None when the fast path does not apply: non-floating series, empty input, missing labels,
    a label whose rows are not one contiguous run, an unsupported ``func``, invalid window arguments,
    label/series index mismatch, or an unmasked NaN in a nullable series. The result is always float64.
    """
    if func not in _ROLLING_FUNCS or series.dtype not in _FLOATING_DTYPES or len(series) == 0:
        return None
    if window < 1 or not 0 <= min_periods <= window:
        return None
    if isinstance(labels, pd.Series) and not labels.index.equals(series.index):
        return None
    codes, uniques = pd.factorize(np.asarray(labels))
    if len(codes) != len(series) or (codes < 0).any():
        return None
    if isinstance(series.dtype, pd.api.extensions.ExtensionDtype) and np.isnan(
        series.to_numpy(dtype=np.float64, na_value=0.0)
    ).any():
        return None
    n = len(codes)
    starts = np.r_[0, np.flatnonzero(codes[1:] != codes[:-1]) + 1]
    if len(starts) != len(uniques):
        return None
    group_start = np.repeat(starts, np.diff(np.r_[starts, n])).astype(np.int64)
    values = pd.Series(series.to_numpy(dtype=np.float64, na_value=np.nan), index=series.index, name=series.name)
    indexer = _ContiguousGroupIndexer(window_size=window, group_start=group_start)
    return getattr(values.rolling(indexer, min_periods=min_periods), func)()
