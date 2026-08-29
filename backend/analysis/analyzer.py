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
                outlier_pct = float((outlier_count / rows) * 100) if rows > 0 else 0.0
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
