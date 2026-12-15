"""Shared-object and group-code views of label columns."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.utils.frame_codes import group_codes, rolling_by_contiguous_group, shared_object_values


def test_shared_object_values_equal_plain_object_array_and_share_objects() -> None:
    values = pd.Series(["005930", "000660", None, "005930"], dtype="str")

    out = shared_object_values(values)

    plain = values.to_numpy(dtype=object)
    assert out.dtype == object
    assert [a == b or (pd.isna(a) and pd.isna(b)) for a, b in zip(out, plain, strict=True)] == [True] * 4
    assert out[0] is out[3]
    assert pd.isna(out[2])
    assert shared_object_values(pd.Series([], dtype="str")).shape == (0,)


def test_group_codes_partition_like_labels_with_nan_for_missing() -> None:
    values = pd.Series(["b", "a", None, "b"], dtype="str")
    data = pd.Series([1.0, 2.0, 3.0, 4.0])

    codes = group_codes(values)

    np.testing.assert_array_equal(codes[[0, 1, 3]], [0.0, 1.0, 0.0])
    assert np.isnan(codes[2])
    by_codes = data.groupby(codes, sort=False).sum().to_numpy()
    by_labels = data.groupby(values.to_numpy(), sort=False).sum().to_numpy()
    np.testing.assert_array_equal(by_codes, by_labels)


_FUNCS = ("sum", "mean", "std", "min", "max", "count")


def _three_groups() -> tuple[pd.Series, np.ndarray]:
    values = np.array([1.0, np.nan, 3.0, 4.0, 5.0, 2.0, np.nan, 7.0, 1.5, 0.5, 9.0, 2.5], dtype=np.float64)
    labels = np.array(["a"] * 5 + ["b"] * 2 + ["c"] * 5, dtype=object)
    return pd.Series(values, index=pd.RangeIndex(len(values))), labels


@pytest.mark.parametrize("func", _FUNCS)
@pytest.mark.parametrize(("window", "min_periods"), [(3, 2), (4, 1), (2, 2), (20, 10)])
def test_rolling_matches_groupby_all_funcs(func: str, window: int, min_periods: int) -> None:
    series, labels = _three_groups()
    expected = getattr(series.groupby(labels, sort=False).rolling(window, min_periods=min_periods), func)()
    expected = expected.droplevel(0).reindex(series.index)

    actual = rolling_by_contiguous_group(series, labels, window, min_periods, func)

    assert actual is not None
    assert actual.name == expected.name
    pd.testing.assert_series_equal(actual, expected, check_exact=True)


def test_rolling_does_not_leak_across_groups() -> None:
    series = pd.Series([100.0, 200.0, 300.0, 1.0, 2.0, 3.0])
    labels = np.array(["a", "a", "a", "b", "b", "b"], dtype=object)

    max_out = rolling_by_contiguous_group(series, labels, 5, 1, "max")
    sum_out = rolling_by_contiguous_group(series, labels, 5, 1, "sum")

    assert max_out is not None
    assert sum_out is not None
    np.testing.assert_array_equal(max_out.to_numpy()[3:], [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(sum_out.to_numpy()[3:], [1.0, 3.0, 6.0])


def test_rolling_respects_min_periods_at_group_start() -> None:
    series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    labels = np.array(["a", "a", "a", "b", "b"], dtype=object)

    out = rolling_by_contiguous_group(series, labels, 3, 2, "mean")

    assert out is not None
    assert np.isnan(out.iloc[0])
    assert out.iloc[1] == pytest.approx(1.5)
    assert np.isnan(out.iloc[3])
    assert out.iloc[4] == pytest.approx(4.5)


def test_rolling_returns_none_when_label_noncontiguous() -> None:
    series = pd.Series([1.0, 2.0, 3.0, 4.0])
    labels = np.array(["a", "a", "b", "a"], dtype=object)

    assert rolling_by_contiguous_group(series, labels, 2, 1, "sum") is None


def test_rolling_returns_none_when_label_missing() -> None:
    series = pd.Series([1.0, 2.0, 3.0])

    assert rolling_by_contiguous_group(series, np.array([0.0, np.nan, 0.0]), 2, 1, "sum") is None
    assert rolling_by_contiguous_group(series, np.array(["a", None, "a"], dtype=object), 2, 1, "sum") is None


def test_rolling_returns_none_for_non_float_or_empty_or_unknown_func() -> None:
    labels = np.array(["a", "a"], dtype=object)

    assert rolling_by_contiguous_group(pd.Series([1, 2]), labels, 2, 1, "sum") is None
    assert rolling_by_contiguous_group(pd.Series([], dtype=np.float64), np.array([], dtype=object), 2, 1, "sum") is None
    assert rolling_by_contiguous_group(pd.Series([1.0, 2.0]), labels, 2, 1, "median") is None


@pytest.mark.parametrize("func", _FUNCS)
@pytest.mark.parametrize("dtype", ["float32", "Float64"])
def test_rolling_float32_and_nullable_float_exact(func: str, dtype: str) -> None:
    base, labels = _three_groups()
    series = base.astype(dtype)
    if dtype == "Float64":
        series = series.mask(series.index % 4 == 1)
    expected = getattr(series.groupby(labels, sort=False).rolling(3, min_periods=2), func)()
    expected = expected.droplevel(0).reindex(series.index)

    actual = rolling_by_contiguous_group(series, labels, 3, 2, func)

    assert actual is not None
    assert actual.dtype == np.float64
    pd.testing.assert_series_equal(actual, expected, check_exact=True)


def test_rolling_nullable_float64_with_unmasked_nan_falls_back() -> None:
    arr = pd.arrays.FloatingArray(np.array([1.0, np.nan, 3.0, 4.0]), np.array([False, False, False, False]))
    series = pd.Series(arr)
    labels = np.array(["a", "a", "a", "a"], dtype=object)

    assert rolling_by_contiguous_group(series, labels, 3, 1, "count") is None

    old_count = series.groupby(labels, sort=False).rolling(3, min_periods=1).count().droplevel(0).reindex(series.index)
    np.testing.assert_array_equal(old_count.to_numpy(), [1.0, 2.0, 3.0, 3.0])


@pytest.mark.parametrize("func", _FUNCS)
def test_rolling_nullable_float64_with_masked_na_stays_on_fast_path(func: str) -> None:
    series = pd.Series(pd.array([1.0, None, 3.0, 4.0, None, 6.0], dtype="Float64"))
    labels = np.array(["a", "a", "a", "b", "b", "b"], dtype=object)

    expected = getattr(series.groupby(labels, sort=False).rolling(3, min_periods=2), func)()
    expected = expected.droplevel(0).reindex(series.index)

    actual = rolling_by_contiguous_group(series, labels, 3, 2, func)

    assert actual is not None
    pd.testing.assert_series_equal(actual, expected, check_exact=True)


def test_rolling_returns_none_when_series_labels_index_differs() -> None:
    series = pd.Series([1.0, 2.0, 3.0], index=[0, 2, 1])
    labels = pd.Series(["a", "a", "b"])

    assert rolling_by_contiguous_group(series, labels, 2, 1, "sum") is None
    assert rolling_by_contiguous_group(series, pd.Series(["a", "a", "b"], index=series.index), 2, 1, "sum") is not None


@pytest.mark.parametrize(("window", "min_periods"), [(0, 0), (-1, 0), (2, 3), (2, -1)])
def test_rolling_returns_none_for_invalid_window_args(window: int, min_periods: int) -> None:
    series = pd.Series([1.0, 2.0, 3.0])
    labels = np.array(["a", "a", "a"], dtype=object)

    assert rolling_by_contiguous_group(series, labels, window, min_periods, "sum") is None


def test_rolling_keeps_non_default_index() -> None:
    series = pd.Series([1.0, 2.0, 3.0, 4.0], index=[30, 10, 40, 20], name="x")
    labels = np.array(["a", "a", "b", "b"], dtype=object)

    out = rolling_by_contiguous_group(series, labels, 2, 1, "sum")
    expected = series.groupby(labels, sort=False).rolling(2, min_periods=1).sum().droplevel(0).reindex(series.index)

    assert out is not None
    pd.testing.assert_index_equal(out.index, series.index)
    pd.testing.assert_series_equal(out, expected, check_exact=True)
