import pandas as pd

def analyze(df: pd.DataFrame) -> dict:
    """
    Performs a basic analysis of a pandas DataFrame and returns a dictionary with the results.
    """
    # 1. Shape: Returns the number of rows and columns using the dataframe's shape attribute.
    rows, cols = df.shape
    shape_info = {"rows": int(rows), "columns": int(cols)}

    # 2. Overall missing %: Calculated as total null cells divided by total cells to represent global sparsity.
    total_cells = df.size
    overall_missing_pct = float(df.isnull().sum().sum() / total_cells * 100) if total_cells > 0 else 0.0

    # 3. Duplicate count: Identifies identical rows across all columns using the default duplicated method.
    duplicate_count = int(df.duplicated().sum())

    # 4. Per-column report: Iterates through each column to collect type-specific and general metrics.
    columns_report = {}
    for col in df.columns:
        series = df[col]
        
        # dtype: Captures the pandas data type of the column as a string.
        dtype_str = str(series.dtype)
        
        # missing_pct: Percentage of missing values in the column relative to total row count.
        col_missing_pct = float((series.isnull().sum() / rows) * 100) if rows > 0 else 0.0
        
        # unique_count: Number of unique values in the column, excluding NaNs by default.
        unique_count = int(series.nunique())
        
        numeric_stats = None
        outliers = None
        
        if pd.api.types.is_numeric_dtype(series):
            # numeric_stats: Provides central tendency and dispersion metrics for numeric columns.
            desc = series.describe()
            numeric_stats = {
                "mean": float(desc.get("mean", 0.0)),
                "std": float(desc.get("std", 0.0)),
                "min": float(desc.get("min", 0.0)),
                "25%": float(desc.get("25%", 0.0)),
                "50%": float(desc.get("50%", 0.0)),
                "75%": float(desc.get("75%", 0.0)),
                "max": float(desc.get("max", 0.0))
            }
            
            # outliers: Uses IQR to identify anomalies; IQR=0 indicates insufficient variance to flag outliers.
            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1
            
            if iqr == 0:
                outliers = {"pct": 0.0, "count": 0}
            else:
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                outlier_mask = (series < lower_bound) | (series > upper_bound)
                outlier_count = int(outlier_mask.sum())
                non_null_count = series.notna().sum()
                outlier_pct = float((outlier_count / non_null_count) * 100) if non_null_count > 0 else 0.0
                outliers = {"pct": outlier_pct, "count": outlier_count}
        
        columns_report[str(col)] = {
            "dtype": dtype_str,
            "missing_pct": col_missing_pct,
            "unique_count": unique_count,
            "numeric_stats": numeric_stats,
            "outliers": outliers
        }

    # 5. Return structure: Final result dictionary constructed to the exact specified schema.
    return {
        "shape": shape_info,
        "missing": {"overall_pct": overall_missing_pct},
        "duplicates": {"count": duplicate_count},
        "columns": columns_report
    }

def calculate_quality_score(report: dict) -> int:
    """
    Calculates a quality score from 0 to 100 based on missing values, outliers, and duplicates.
    """
    score = 100

    # 1. Missing-% penalty
    # Find the maximum missing_pct across all columns in report["columns"].
    # We use the worst-column (max) because a single highly-incomplete column 
    # can render the entire dataset unusable for certain analyses.
    max_missing_pct = 0.0
    if report["columns"]:
        max_missing_pct = max(col["missing_pct"] for col in report["columns"].values())

    missing_penalty = 0
    if 5 <= max_missing_pct < 20:
        missing_penalty = 10
    elif 20 <= max_missing_pct < 50:
        missing_penalty = 20
    elif max_missing_pct >= 50:
        missing_penalty = 30
    
    # 2. Outlier penalty
    # Find the maximum outliers["pct"] across all numeric columns in report["columns"].
    # We use the worst-column (max) to highlight specific features that might be 
    # suffering from significant noise or data entry errors.
    max_outlier_pct = 0.0
    numeric_outliers = [
        col["outliers"]["pct"] 
        for col in report["columns"].values() 
        if col["outliers"] is not None
    ]
    if numeric_outliers:
        max_outlier_pct = max(numeric_outliers)
        
    outlier_penalty = 0
    if 2 <= max_outlier_pct < 10:
        outlier_penalty = 8
    elif 10 <= max_outlier_pct < 25:
        outlier_penalty = 12
    elif max_outlier_pct >= 25:
        outlier_penalty = 15

    # 3. Duplicate penalty
    # duplicate_pct = (report["duplicates"]["count"] / report["shape"]["rows"]) * 100.
    # High duplication rates often indicate issues with data collection or ETL processes.
    rows = report["shape"]["rows"]
    duplicate_count = report["duplicates"]["count"]
    duplicate_pct = (duplicate_count / rows * 100) if rows > 0 else 0.0

    duplicate_penalty = 0
    if duplicate_pct == 0:
        duplicate_penalty = 0
    elif 0 < duplicate_pct < 5:
        duplicate_penalty = 10
    elif 5 <= duplicate_pct < 20:
        duplicate_penalty = 15
    elif duplicate_pct >= 20:
        duplicate_penalty = 20

    # Subtract all three penalties from 100
    score = 100 - missing_penalty - outlier_penalty - duplicate_penalty
    
    # Apply a defensive floor: score = max(0, score)
    return int(max(0, score))

def generate_issues(report: dict, quality_score: int) -> list[dict]:
    """
    Generates a list of quality issues based on the analysis report.
    """
    issues = []
    
    # Missing: 5, 20, 50
    for col, col_data in report["columns"].items():
        pct = col_data["missing_pct"]
        if pct >= 5:
            severity = "high" if pct >= 50 else ("medium" if pct >= 20 else "low")
            issues.append({
                "severity": severity,
                "factor": "missing",
                "column": col,
                "message": f"Column '{col}' is {pct:.1f}% missing"
            })
            
    # Outliers: 2, 10, 25
    for col, col_data in report["columns"].items():
        if col_data["outliers"] and col_data["outliers"]["pct"] >= 2:
            pct = col_data["outliers"]["pct"]
            severity = "high" if pct >= 25 else ("medium" if pct >= 10 else "low")
            issues.append({
                "severity": severity,
                "factor": "outliers",
                "column": col,
                "message": f"Column '{col}' has {pct:.1f}% outlier values"
            })
            
    # Duplicates: 0, 5, 20
    rows = report["shape"]["rows"]
    duplicate_count = report["duplicates"]["count"]
    duplicate_pct = (duplicate_count / rows * 100) if rows > 0 else 0.0
    if duplicate_pct > 0:
        severity = "high" if duplicate_pct >= 20 else ("medium" if duplicate_pct >= 5 else "low")
        issues.append({
            "severity": severity,
            "factor": "duplicates",
            "column": None,
            "message": f"{duplicate_pct:.1f}% of rows ({duplicate_count}) are exact duplicates"
        })
        
    severity_order = {"high": 0, "medium": 1, "low": 2}
    issues.sort(key=lambda x: severity_order[x["severity"]])
    return issues


def generate_cleaning_script(report: dict) -> None:
    """
    Generates a standalone, runnable cleaning script and saves it to 'cleaned_data_script.py'.
    """
    script_content = generate_cleaning_script_string(report)
    with open("cleaned_data_script.py", "w") as f:
        f.write(script_content)



def generate_cleaning_script_string(report: dict) -> str:
    """
    Generates a standalone, runnable cleaning script content based on the analysis report.
    """
    # Simply reuse the logic from generate_cleaning_script, but returning the string
    import datetime
    lines = []
    
    # 1. Header
    lines.append(f'# Generated on: {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    lines.append(f'# Data Quality Score: {report["quality_score"]}')
    lines.append('# Issues:')
    if not report.get("issues"):
        lines.append('# - None')
    else:
        for issue in report["issues"]:
            col_info = f" (Column: {issue['column']})" if issue.get("column") else ""
            lines.append(f'# - [{issue["severity"].upper()}] {issue["message"]}{col_info}')
    lines.append('')
    
    # 2. Imports and read_csv
    lines.append('import pandas as pd')
    lines.append('import numpy as np')
    lines.append('')
    lines.append('df = pd.read_csv("your_file.csv")')
    lines.append('')
    
    # 3. Cleaning steps
    # Missing values
    lines.append('# --- Cleaning: Missing Values ---')
    for col, col_data in report["columns"].items():
        if col_data["missing_pct"] > 0:
            if col_data["missing_pct"] > 50:
                lines.append(f'# WARNING: Column "{col}" has >50% missing values. High risk for manual review.')
            
            # Check type more robustly
            if any(t in col_data["dtype"] for t in ['float', 'int', 'number']):
                lines.append(f'df["{col}"] = df["{col}"].fillna(df["{col}"].median())')
            else:
                lines.append(f'df["{col}"] = df["{col}"].fillna("Unknown")')
    lines.append('')
    
    # Duplicates
    lines.append('# --- Checking: Duplicates ---')
    lines.append(f'# Duplicate row count: {report["duplicates"]["count"]}')
    lines.append('')
    
    # Outliers
    lines.append('# --- Checking: Outliers ---')
    for col, col_data in report["columns"].items():
        if col_data.get("outliers") and col_data["outliers"]["count"] > 0:
            # Re-calculating bounds based on description:
            # IQR = Q3 - Q1
            # Lower = Q1 - 1.5 * IQR
            # Upper = Q3 + 1.5 * IQR
            stats = col_data["numeric_stats"]
            iqr = stats["75%"] - stats["25%"]
            lower = stats["25%"] - 1.5 * iqr
            upper = stats["75%"] + 1.5 * iqr
            lines.append(f'# Column "{col}": {col_data["outliers"]["count"]} outliers detected.')
            lines.append(f'# Bounds: {lower:.2f} to {upper:.2f}')
    lines.append('')
    
    # 4. Save
    lines.append('df.to_csv("cleaned_output.csv", index=False)')
    
    return "\n".join(lines)

