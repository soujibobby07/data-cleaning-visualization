"""
Generate a realistic 'raw' e-commerce sales dataset with common data
quality issues: missing values, duplicate rows, outliers, inconsistent
text casing/spacing, and mixed date formats.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

n = 600

regions = ["North", "South", "East", "West"]
categories = ["Electronics", "Clothing", "Grocery", "Furniture", "Toys"]
first_names = ["Alex", "Jordan", "Sam", "Taylor", "Casey", "Riley", "Morgan",
               "Jamie", "Avery", "Cameron", "Drew", "Reese", "Quinn", "Skyler"]
last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia",
               "Miller", "Davis", "Rodriguez", "Martinez", "Lee", "Walker"]

# --- base data ---
order_id = np.arange(1001, 1001 + n)
customer_name = [f"{rng.choice(first_names)} {rng.choice(last_names)}" for _ in range(n)]
age = rng.integers(18, 70, size=n).astype(float)
gender = rng.choice(["Male", "Female"], size=n)
region = rng.choice(regions, size=n)
category = rng.choice(categories, size=n)
quantity = rng.integers(1, 6, size=n)
unit_price = np.round(rng.uniform(5, 500, size=n), 2)
rating = rng.integers(1, 6, size=n).astype(float)

# random dates over 2025
start = pd.Timestamp("2025-01-01")
order_date = start + pd.to_timedelta(rng.integers(0, 365, size=n), unit="D")
order_date = order_date.strftime("%Y-%m-%d").astype(str)

df = pd.DataFrame({
    "order_id": order_id,
    "customer_name": customer_name,
    "age": age,
    "gender": gender,
    "region": region,
    "category": category,
    "quantity": quantity,
    "unit_price": unit_price,
    "order_date": order_date,
    "rating": rating,
})

# --- introduce messiness ---

# 1. Missing values (age, unit_price, rating)
for col, frac in [("age", 0.08), ("unit_price", 0.05), ("rating", 0.10)]:
    idx = rng.choice(df.index, size=int(frac * n), replace=False)
    df.loc[idx, col] = np.nan

# 2. Inconsistent casing/whitespace in text columns
def messy_text(val):
    choice = rng.integers(0, 4)
    if choice == 0:
        return val.upper()
    elif choice == 1:
        return val.lower()
    elif choice == 2:
        return f" {val} "
    else:
        return val

df["region"] = df["region"].apply(messy_text)
df["category"] = df["category"].apply(messy_text)

# 3. Outliers in age and unit_price
outlier_idx = rng.choice(df.index, size=8, replace=False)
df.loc[outlier_idx[:4], "age"] = rng.choice([150, -5, 200, 0], size=4)
df.loc[outlier_idx[4:], "unit_price"] = rng.choice([9999.99, 8500.00, -50.0, 7200.0], size=4)

# 4. Duplicate rows
dup_rows = df.sample(15, random_state=1)
df = pd.concat([df, dup_rows], ignore_index=True)

# 5. Mixed date formats for a few rows
mixed_idx = rng.choice(df.index, size=10, replace=False)
df.loc[mixed_idx, "order_date"] = pd.to_datetime(df.loc[mixed_idx, "order_date"]).dt.strftime("%d/%m/%Y")

# Shuffle rows
df = df.sample(frac=1, random_state=2).reset_index(drop=True)

df.to_csv("raw_sales_data.csv", index=False)
print("Saved raw_sales_data.csv with shape:", df.shape)
print(df.head(10))
print("\nMissing values:\n", df.isna().sum())
print("\nDuplicate rows:", df.duplicated().sum())
