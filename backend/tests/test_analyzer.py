import pandas as pd
import numpy as np
import pytest
from analysis.analyzer import analyze

def test_overall_missing_pct():
    """
    Overall missing % = total nulls / total cells (not average of per-column %s).
    Construct a DataFrame with a known null count and assert the exact expected percentage.
    """
    # 3x2 = 6 cells. 1 null. Expected = 1/6 * 100 = 16.666...%
    df = pd.DataFrame({
        'A': [1, 2, None],
        'B': [4, 5, 6]
    })
    results = analyze(df)
    assert results['missing']['overall_pct'] == pytest.approx(100 / 6)

def test_duplicate_count():
    """
    Duplicate count = full-row duplicates only.
    Construct a DataFrame with one duplicate row and assert duplicates.count == 1.
    """
    df = pd.DataFrame({
        'A': [1, 2, 1],
        'B': [4, 5, 4]
    })
    # Row 0 and 2 are identical
    results = analyze(df)
    assert results['duplicates']['count'] == 1

def test_unique_count_excludes_nan():
    """
    Unique count excludes NaN.
    Construct a column with some NaN values and assert unique_count matches only the non-null distinct values.
    """
    df = pd.DataFrame({
        'A': [1, 2, 2, np.nan, np.nan]
    })
    results = analyze(df)
    # Unique values are [1, 2]. Count should be 2.
    assert results['columns']['A']['unique_count'] == 2

def test_zero_numeric_columns_behavior():
    """
    Zero numeric columns → numeric_stats and outliers are None for non-numeric columns, not missing keys or errors.
    """
    df = pd.DataFrame({
        'A': ['apple', 'banana', 'cherry']
    })
    results = analyze(df)
    assert 'A' in results['columns']
    assert results['columns']['A']['numeric_stats'] is None
    assert results['columns']['A']['outliers'] is None

def test_iqr_zero_case():
    """
    IQR = 0 case → construct a column that's mostly one repeated value (so Q1=Q3), 
    assert outliers.pct == 0 and outliers.count == 0, confirming no false-positive flagging.
    """
    # Q1 and Q3 will both be 1.0
    df = pd.DataFrame({
        'A': [1, 1, 1, 1, 1, 1, 1, 1, 1, 10]
    })
    results = analyze(df)
    assert results['columns']['A']['outliers']['count'] == 0
    assert results['columns']['A']['outliers']['pct'] == 0.0

def test_normal_iqr_case():
    """
    Normal IQR case (sanity check) → construct a column with an obvious real outlier (e.g. [1,2,3,4,5,1000]) 
    and assert it IS correctly flagged, so we know outlier detection actually works when IQR isn't zero.
    """
    df = pd.DataFrame({
        'A': [1, 2, 3, 4, 5, 1000]
    })
    results = analyze(df)
    # With [1, 2, 3, 4, 5, 1000]:
    # Q1 = 2.25, Q3 = 4.75, IQR = 2.5
    # Upper Bound = 4.75 + (1.5 * 2.5) = 8.5
    # 1000 > 8.5, so 1 outlier.
    assert results['columns']['A']['outliers']['count'] == 1
    assert results['columns']['A']['outliers']['pct'] == pytest.approx(100 / 6)

