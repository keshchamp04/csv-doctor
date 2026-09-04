# Generated on: 2026-09-04 14:15:54
# Data Quality Score: 52
# Issues:
# - [HIGH] Column 'Status' is 60.6% missing (Column: Status)
# - [HIGH] Column 'AnnualBonus' is 89.0% missing (Column: AnnualBonus)
# - [MEDIUM] Column 'OvertimePay' is 35.6% missing (Column: OvertimePay)
# - [LOW] Column 'OtherPay' is 10.3% missing (Column: OtherPay)
# - [LOW] Column 'Benefits' is 11.7% missing (Column: Benefits)
# - [LOW] Column 'OvertimePay' has 5.9% outlier values (Column: OvertimePay)
# - [LOW] Column 'AnnualBonus' has 5.6% outlier values (Column: AnnualBonus)
# - [LOW] 3.2% of rows (10000) are exact duplicates

import pandas as pd
import numpy as np

df = pd.read_csv(r"D:\csv-doctor\backend\test_data\raw_test_data.csv")

# --- Cleaning: Missing Values ---
df["JobTitle"] = df["JobTitle"].fillna("Unknown")
df["BasePay"] = df["BasePay"].fillna(df["BasePay"].median())
df["OvertimePay"] = df["OvertimePay"].fillna(df["OvertimePay"].median())
df["OtherPay"] = df["OtherPay"].fillna(df["OtherPay"].median())
df["Benefits"] = df["Benefits"].fillna(df["Benefits"].median())
# WARNING: Column "Status" has >50% missing values. High risk for manual review.
df["Status"] = df["Status"].fillna(df["Status"].median())
# WARNING: Column "AnnualBonus" has >50% missing values. High risk for manual review.
df["AnnualBonus"] = df["AnnualBonus"].fillna(df["AnnualBonus"].median())

# --- Checking: Duplicates ---
# Duplicate row count: 10000

# --- Checking: Outliers ---
# Column "OvertimePay": 11812 outliers detected.
# Bounds: -123477.05 to 205795.08
# Column "Notes": 3070 outliers detected.
# Bounds: -5.15 to 15.25
# Column "AnnualBonus": 1919 outliers detected.
# Bounds: -431156.77 to 895264.43

df.to_csv("cleaned_output_data.csv", index=False)