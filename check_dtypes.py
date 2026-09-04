import pandas as pd
df = pd.read_csv("backend/test_data/raw_test_data.csv")
print("Status:", df["Status"].dtype)
print("AnnualBonus:", df["AnnualBonus"].dtype)
print("Notes:", df["Notes"].dtype)
