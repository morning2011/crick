import pickle
from copy import copy

import numpy as np
import pytest

from crick import SummaryStats

normal = np.random.normal(50, scale=100, size=10000)
missing = np.random.randint(0, 10000, size=1000)
normal[missing] = np.nan

empty = np.array([])
one = np.array([1])
duplicate = np.array([1, 1])
different = np.array([1, 2])

datasets = [normal, empty, one, duplicate, different]

RTOL = 0
ATOL = 1e-8

scipy_xfail_mark = pytest.mark.xfail(reason="modern scipy return NaN")


@pytest.mark.parametrize("x", datasets)
def test_basic_stats(x):
    s = SummaryStats()
    s.update(x)

    assert s.count() == np.count_nonzero(~np.isnan(x))
    np.testing.assert_allclose(s.sum(), np.nansum(x), rtol=RTOL, atol=ATOL)
    np.testing.assert_equal(s.min(), np.nanmin(x) if len(x) else np.nan)
    np.testing.assert_equal(s.max(), np.nanmax(x) if len(x) else np.nan)
    np.testing.assert_allclose(
        s.mean(), np.nanmean(x) if len(x) else np.nan, rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        s.var(), np.nanvar(x) if len(x) else np.nan, rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        s.std(), np.nanstd(x) if len(x) else np.nan, rtol=RTOL, atol=ATOL
    )


@pytest.mark.parametrize(
    "x",
    [
        normal,
        empty,
        one,
        duplicate,
        different,
    ],
)
@pytest.mark.parametrize("bias", [True, False])
def test_skew(x, bias):
    stats = pytest.importorskip("scipy.stats")
    s = SummaryStats()
    s.update(x)
    res = s.skew(bias=bias)
    sol = stats.skew(x[~np.isnan(x)], bias=bias) if len(x) else np.nan
    np.testing.assert_allclose(res, sol, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize(
    "x",
    [
        normal,
        empty,
        one,
        duplicate,
        different,
    ],
)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("fisher", [True, False])
def test_kurt(x, bias, fisher):
    stats = pytest.importorskip("scipy.stats")
    s = SummaryStats()
    s.update(x)

    res = s.kurt(bias=bias, fisher=fisher)
    if len(x):
        sol = stats.kurtosis(x[~np.isnan(x)], bias=bias, fisher=fisher)
    else:
        sol = np.nan
    np.testing.assert_allclose(res, sol, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("x", [empty, normal])
def test_pickle(x):
    s = SummaryStats()
    s.update(x)
    s2 = pickle.loads(pickle.dumps(s, protocol=2))
    np.testing.assert_equal(s.count(), s2.count())
    np.testing.assert_equal(s.sum(), s2.sum())
    np.testing.assert_equal(s.min(), s2.min())
    np.testing.assert_equal(s.max(), s2.max())
    np.testing.assert_equal(s.var(), s2.var())
    np.testing.assert_equal(s.skew(), s2.skew())
    np.testing.assert_equal(s.kurt(), s2.kurt())


def test_repr():
    s = SummaryStats()
    assert str(s) == "SummaryStats<count=0>"
    s.add(10)
    assert str(s) == "SummaryStats<count=1>"


def test_weights():
    s = SummaryStats()
    s.add(10, 2)
    assert s.count() == 2
    assert s.sum() == 20

    x = np.array([1, 2, 3, 4, 5])
    s.update(x, 2)
    assert s.count() == 12
    assert s.sum() == 2 * x.sum() + 20

    s = SummaryStats()
    x = np.array([1, 2, 3, 4, 5])
    s.update(x, x)
    assert s.count() == x.sum()
    assert s.sum() == (x * x).sum()


def test_add_update_merge_consistent():
    # Adding one-by-one, bulk update, and merging must all describe the
    # same set of observations
    x = normal[~np.isnan(normal)]

    one_by_one = SummaryStats()
    for v in x:
        one_by_one.add(v)

    bulk = SummaryStats()
    bulk.update(x)

    half = int(len(x) / 2)
    merged = SummaryStats()
    merged.update(x[:half])
    other = SummaryStats()
    other.update(x[half:])
    merged.merge(other)

    for s in [bulk, merged]:
        np.testing.assert_allclose(s.count(), one_by_one.count(), rtol=1e-12)
        np.testing.assert_allclose(s.sum(), one_by_one.sum(), rtol=1e-12)
        np.testing.assert_allclose(s.min(), one_by_one.min(), rtol=1e-12)
        np.testing.assert_allclose(s.max(), one_by_one.max(), rtol=1e-12)
        np.testing.assert_allclose(s.mean(), one_by_one.mean(), rtol=1e-12)
        np.testing.assert_allclose(s.var(), one_by_one.var(), rtol=1e-12)
        np.testing.assert_allclose(s.std(), one_by_one.std(), rtol=1e-12)
        np.testing.assert_allclose(s.skew(), one_by_one.skew(), rtol=1e-12)
        np.testing.assert_allclose(s.kurt(), one_by_one.kurt(), rtol=1e-12)


def test_weights_match_repeated_observations():
    # Frequencies express the same data as repeated observations
    x = np.array([1.5, -2.5, 3.5, 10.0])
    counts = np.array([3, 1, 7, 1000000])

    with_counts = SummaryStats()
    with_counts.update(x, counts)

    repeated = SummaryStats()
    repeated.update(np.repeat(x, counts))

    assert with_counts.count() == repeated.count()
    np.testing.assert_allclose(with_counts.sum(), repeated.sum(), rtol=1e-12)
    np.testing.assert_allclose(with_counts.min(), repeated.min(), rtol=1e-12)
    np.testing.assert_allclose(with_counts.max(), repeated.max(), rtol=1e-12)
    np.testing.assert_allclose(with_counts.mean(), repeated.mean(), rtol=1e-12)
    np.testing.assert_allclose(with_counts.var(), repeated.var(), rtol=1e-12)
    np.testing.assert_allclose(with_counts.skew(), repeated.skew(), rtol=1e-12)
    np.testing.assert_allclose(with_counts.kurt(), repeated.kurt(), rtol=1e-12)

    # Pickling preserves the meaning: updating after a roundtrip is the
    # same as updating before
    s1 = pickle.loads(pickle.dumps(with_counts, protocol=2))
    s1.update([4.5])
    s2 = pickle.loads(pickle.dumps(with_counts, protocol=2))
    s2.update([4.5])
    extra = SummaryStats()
    extra.update([4.5])
    s3 = pickle.loads(pickle.dumps(with_counts, protocol=2))
    s3.merge(extra)
    for s in [s2, s3]:
        np.testing.assert_allclose(s.count(), s1.count(), rtol=1e-12)
        np.testing.assert_allclose(s.sum(), s1.sum(), rtol=1e-12)
        np.testing.assert_allclose(s.mean(), s1.mean(), rtol=1e-12)
        np.testing.assert_allclose(s.var(), s1.var(), rtol=1e-12)
        np.testing.assert_allclose(s.skew(), s1.skew(), rtol=1e-12)
        np.testing.assert_allclose(s.kurt(), s1.kurt(), rtol=1e-12)


def test_extreme_values():
    x = np.array([-1e300, -2e300, 1e300])
    s = SummaryStats()
    s.update(x)
    assert s.min() == x.min()
    assert s.max() == x.max()

    s = SummaryStats()
    for v in x:
        s.add(v)
    assert s.min() == x.min()
    assert s.max() == x.max()


def test_add_update_errors():
    s = SummaryStats()

    x = np.array([1, 2, 3])
    for c in [-1, 0, np.array([1, 1, -1])]:
        with pytest.raises(ValueError):
            s.update(x, c)

    for c in [-1, 0]:
        with pytest.raises(ValueError):
            s.update(1, c)

    with pytest.raises(ValueError):
        s.update(x, np.nan)

    with pytest.raises(ValueError):
        s.add(1, np.nan)


def test_merge():
    s = SummaryStats()
    half = int(len(normal) / 2)
    s.update(normal[:half])
    s2 = SummaryStats()
    s2.update(normal[half:])
    sol = SummaryStats()
    sol.update(normal)

    s.merge(s2)
    np.testing.assert_allclose(s.count(), sol.count(), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(s.sum(), sol.sum(), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(s.min(), sol.min(), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(s.max(), sol.max(), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(s.var(), sol.var(), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(s.skew(), sol.skew(), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(s.kurt(), sol.kurt(), rtol=RTOL, atol=ATOL)

    # Test merge both ways is idempotent
    empty_with_full = SummaryStats()
    empty_with_full.merge(sol)
    full_with_empty = copy(sol)
    full_with_empty.merge(SummaryStats())

    for s in [empty_with_full, full_with_empty]:
        np.testing.assert_equal(s.count(), sol.count())
        np.testing.assert_equal(s.sum(), sol.sum())
        np.testing.assert_equal(s.min(), sol.min())
        np.testing.assert_equal(s.max(), sol.max())
        np.testing.assert_equal(s.var(), sol.var())
        np.testing.assert_equal(s.skew(), sol.skew())
        np.testing.assert_equal(s.kurt(), sol.kurt())
