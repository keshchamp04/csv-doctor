import pandas as pd
import numpy as np
import pytest
from analysis.analyzer import analyze
from analysis.analyzer import analyze, generate_cleaning_script_string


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

def test_outlier_pct_with_missing_values():
    """
    Test that outlier_pct is calculated against non-null count, not total rows.
    Dataset: [1, 2, 3, None, None, 1000]
    Total rows = 6
    Non-null count = 4
    Outliers = 1 (1000)
    Expected pct = 1 / 4 * 100 = 25.0%
    """
    df = pd.DataFrame({
        'A': [1, 2, 3, None, None, 1000]
    })
    results = analyze(df)
    # With [1, 2, 3, 1000]:
    # Q1 = 1.5, Q3 = 3.25, IQR = 1.75
    # Upper Bound = 3.25 + (1.5 * 1.75) = 5.875
    # 1000 > 5.875, so 1 outlier.
    assert results['columns']['A']['outliers']['count'] == 1
    assert results['columns']['A']['outliers']['pct'] == 25.0



from analysis.analyzer import calculate_quality_score

def test_quality_score_perfect():
    """Clean dataset should score 100."""
    report = {
        "shape": {"rows": 100, "columns": 1},
        "duplicates": {"count": 0},
        "columns": {
            "A": {"missing_pct": 0.0, "outliers": {"pct": 0.0}}
        }
    }
    assert calculate_quality_score(report) == 100

def test_quality_score_missing_boundaries():
    """Test missing-% penalty boundaries: 5, 20, 50."""
    # < 5 -> 0 penalty
    report = {
        "shape": {"rows": 100, "columns": 1},
        "duplicates": {"count": 0},
        "columns": {"A": {"missing_pct": 4.9, "outliers": {"pct": 0.0}}}
    }
    assert calculate_quality_score(report) == 100

    # 5% -> 10 penalty
    report["columns"]["A"]["missing_pct"] = 5.0
    assert calculate_quality_score(report) == 90

    # 20% -> 20 penalty
    report["columns"]["A"]["missing_pct"] = 20.0
    assert calculate_quality_score(report) == 80

    # 50% -> 30 penalty
    report["columns"]["A"]["missing_pct"] = 50.0
    assert calculate_quality_score(report) == 70

def test_quality_score_outlier_boundaries():
    """Test outlier penalty boundaries: 2, 10, 25."""
    # < 2 -> 0 penalty
    report = {
        "shape": {"rows": 100, "columns": 1},
        "duplicates": {"count": 0},
        "columns": {"A": {"missing_pct": 0.0, "outliers": {"pct": 1.9}}}
    }
    assert calculate_quality_score(report) == 100

    # 2% -> 8 penalty
    report["columns"]["A"]["outliers"]["pct"] = 2.0
    assert calculate_quality_score(report) == 92

    # 10% -> 12 penalty
    report["columns"]["A"]["outliers"]["pct"] = 10.0
    assert calculate_quality_score(report) == 88

    # 25% -> 15 penalty
    report["columns"]["A"]["outliers"]["pct"] = 25.0
    assert calculate_quality_score(report) == 85

def test_quality_score_duplicate_boundaries():
    """Test duplicate penalty boundaries: 0, 5, 20."""
    # 0 -> 0 penalty
    report = {
        "shape": {"rows": 100, "columns": 1},
        "duplicates": {"count": 0},
        "columns": {"A": {"missing_pct": 0.0, "outliers": {"pct": 0.0}}}
    }
    assert calculate_quality_score(report) == 100

    # 0 < pct < 5 -> 10 penalty (e.g., 1 row out of 100)
    report["duplicates"]["count"] = 1
    assert calculate_quality_score(report) == 90

    # 5% -> 15 penalty
    report["duplicates"]["count"] = 5
    assert calculate_quality_score(report) == 85

    # 20% -> 20 penalty
    report["duplicates"]["count"] = 20
    assert calculate_quality_score(report) == 80

def test_quality_score_max_penalties():
    """Test worst case scenario hitting the floor of 0."""
    report = {
        "shape": {"rows": 100, "columns": 1},
        "duplicates": {"count": 50}, # 50% -> 20 penalty
        "columns": {
            "A": {
                "missing_pct": 60.0, # 60% -> 30 penalty
                "outliers": {"pct": 30.0} # 30% -> 15 penalty
            }
        }
    }
    # Max possible penalty is 30+15+20=65, so floor of 0 is unreachable 
    # with only these 3 factors — 35 is effectively the worst case score.
    assert calculate_quality_score(report) == 35
    

def test_quality_score_no_numeric_columns():
    """If no numeric columns, outlier penalty should be 0."""
    report = {
        "shape": {"rows": 100, "columns": 1},
        "duplicates": {"count": 0},
        "columns": {
            "A": {"missing_pct": 0.0, "outliers": None}
        }
    }
    assert calculate_quality_score(report) == 100



from analysis.analyzer import generate_issues

def test_generate_issues_clean():
    report = {
        "shape": {"rows": 100, "columns": 1},
        "duplicates": {"count": 0},
        "columns": {"A": {"missing_pct": 0.0, "outliers": {"pct": 0.0}}}
    }
    assert generate_issues(report, 100) == []

def test_generate_issues_thresholds():
    report = {
        "shape": {"rows": 100, "columns": 3},
        "duplicates": {"count": 6}, # 6% -> medium
        "columns": {
            "A": {"missing_pct": 5.0, "outliers": {"pct": 0.0}}, # low missing
            "B": {"missing_pct": 0.0, "outliers": {"pct": 10.0}}, # medium outlier
            "C": {"missing_pct": 55.0, "outliers": {"pct": 26.0}} # high missing/outlier
        }
    }
    issues = generate_issues(report, 0)
    
    # Assertions for counts and content
    assert len(issues) == 5
    
    # Assert sorting (High, Medium, Low)
    severities = [i['severity'] for i in issues]
    assert severities == ['high', 'high', 'medium', 'medium', 'low']
    
    # Check specific messages
    assert issues[0]['severity'] == 'high' and issues[0]['factor'] == 'missing'
    assert issues[1]['severity'] == 'high' and issues[1]['factor'] == 'outliers'
    assert issues[2]['severity'] == 'medium' and issues[2]['factor'] == 'outliers'
    assert issues[3]['severity'] == 'medium' and issues[3]['factor'] == 'duplicates'
    assert issues[4]['severity'] == 'low' and issues[4]['factor'] == 'missing'


from analysis.analyzer import generate_cleaning_script
import os

def test_generate_cleaning_script_full():
    """
    Test script generation on a report with issues in all categories.
    Verifies it writes the file correctly.
    """
    report = {
        "quality_score": 50,
        "issues": [
            {"severity": "high", "column": "salary", "message": "High missingness"},
            {"severity": "medium", "column": None, "message": "Duplicates detected"}
        ],
        "columns": {
            "salary": {
                "dtype": "float64",
                "missing_pct": 60.0,
                "numeric_stats": {"25%": 10, "75%": 20},
                "outliers": {"count": 5, "pct": 10.0}
            },
            "name": {
                "dtype": "object",
                "missing_pct": 10.0
            }
        },
        "duplicates": {"count": 10}
    }
    
    # Remove file if it exists
    if os.path.exists("cleaned_data_script.py"):
        os.remove("cleaned_data_script.py")
        
    generate_cleaning_script(report)
    
    # Verify file existence
    assert os.path.exists("cleaned_data_script.py")
    
    # Verify content matches what the string generator returns
    with open("cleaned_data_script.py", "r") as f:
        content = f.read()
        assert content == generate_cleaning_script_string(report)

    # Clean up
    if os.path.exists("cleaned_data_script.py"):
        os.remove("cleaned_data_script.py")

def test_generate_cleaning_script_clean():
    """
    Verify a clean report (no issues) still produces a runnable script correctly.
    """
    report = {
        "quality_score": 100,
        "issues": [],
        "columns": {},
        "duplicates": {"count": 0}
    }
    
    if os.path.exists("cleaned_data_script.py"):
        os.remove("cleaned_data_script.py")
        
    generate_cleaning_script(report)
    
    assert os.path.exists("cleaned_data_script.py")
    
    with open("cleaned_data_script.py", "r") as f:
        content = f.read()
        assert content == generate_cleaning_script_string(report)
        
    if os.path.exists("cleaned_data_script.py"):
        os.remove("cleaned_data_script.py")


def test_generate_cleaning_script_string_comprehensive():
    """
    Direct tests for generate_cleaning_script_string() covering:
    - Numeric/Categorical fillna logic
    - High-missing warning comments
    - Header issues and duplicates comment
    - Outlier bounds
    - Valid Python syntax and proper line formatting (real newlines, no \\n)
    """
    report = {
        "quality_score": 70,
        "issues": [
            {"severity": "high", "column": "numeric_col", "message": "High missingness"},
            {"severity": "low", "column": None, "message": "All good"}
        ],
        "columns": {
            "numeric_col": {
                "dtype": "float64",
                "missing_pct": 60.0,
                "numeric_stats": {"25%": 10, "75%": 20},
                "outliers": {"count": 1, "pct": 1.0}
            },
            "cat_col": {
                "dtype": "object",
                "missing_pct": 10.0,
                "numeric_stats": None,
                "outliers": None
            }
        },
        "duplicates": {"count": 5}
    }
    
    code = generate_cleaning_script_string(report)
    
    # 1. Valid Python
    import ast
    ast.parse(code)
    
    # 2. Check for real newlines and no literal \n
    assert code.count("\n") > 5
    assert "\\n" not in code
    
    # 3. Numeric fillna and High missing warning
    assert 'df["numeric_col"] = df["numeric_col"].fillna(df["numeric_col"].median())' in code
    assert '# WARNING: Column "numeric_col" has >50% missing values. High risk for manual review.' in code
    
    # 4. Categorical fillna
    assert 'df["cat_col"] = df["cat_col"].fillna("Unknown")' in code
    
    # 5. Header and Issues
    assert '# Data Quality Score: 70' in code
    assert '# - [HIGH] High missingness (Column: numeric_col)' in code
    assert '# - [LOW] All good' in code
    
    # 6. Duplicates
    assert '# Duplicate row count: 5' in code
    
    # 7. Outliers
    assert '# Column "numeric_col": 1 outliers detected.' in code
    # Bounds: Q1=10, Q3=20, IQR=10. Lower = 10 - 15 = -5.00, Upper = 20 + 15 = 35.00
    assert '# Bounds: -5.00 to 35.00' in code

def test_generate_cleaning_script_string_no_issues():
    report = {
        "quality_score": 100,
        "issues": [],
        "columns": {},
        "duplicates": {"count": 0}
    }
    code = generate_cleaning_script_string(report)
    assert '# - None' in code

