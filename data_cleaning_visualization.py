"""
Data Cleaning & Visualization Project
----------------------------------------
Goal: Work on a raw e-commerce sales dataset to clean, process, and
visualize insights.

Steps:
  1. Inspect the raw data (missing values, duplicates, outliers)
  2. Clean text columns (whitespace, inconsistent casing)
  3. Remove duplicate rows
  4. Fix invalid/outlier values (age, unit_price)
  5. Handle missing values (median imputation)
  6. Parse and standardize dates
  7. Engineer a 'total_sales' feature
  8. Visualize insights with Matplotlib/Seaborn
  9. Build a summary dashboard
  10. Save the cleaned dataset
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

# ---------------------------------------------------------------------
# 1. Load and inspect raw data
# ---------------------------------------------------------------------
df = pd.read_csv("raw_sales_data.csv")

print("Raw data shape:", df.shape)
print("\nData types:\n", df.dtypes)
print("\nMissing values per column:\n", df.isna().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("\nSample rows:\n", df.head())

# ---------------------------------------------------------------------
# 2. Visualize missing values (before cleaning)
# ---------------------------------------------------------------------
plt.figure(figsize=(8, 4))
sns.heatmap(df.isna(), cbar=False, cmap="Reds", yticklabels=False)
plt.title("Missing Values Before Cleaning")
plt.tight_layout()
plt.savefig("missing_values_before.png", dpi=150)
plt.close()
print("\nSaved missing_values_before.png")

# ---------------------------------------------------------------------
# 3. Clean text columns: strip whitespace + standardize casing
# ---------------------------------------------------------------------
for col in ["region", "category", "gender", "customer_name"]:
    df[col] = df[col].str.strip().str.title()

print("\nUnique regions after cleaning:", sorted(df["region"].unique()))
print("Unique categories after cleaning:", sorted(df["category"].unique()))

# ---------------------------------------------------------------------
# 4. Remove duplicate rows
# ---------------------------------------------------------------------
before = len(df)
df = df.drop_duplicates().reset_index(drop=True)
print(f"\nRemoved {before - len(df)} duplicate rows. New shape: {df.shape}")

# ---------------------------------------------------------------------
# 5. Fix invalid / outlier values
# ---------------------------------------------------------------------
# Age: realistic range is 0-100. Anything outside becomes missing,
# to be imputed later.
invalid_age = ~df["age"].between(0, 100)
print(f"\nInvalid age values found: {invalid_age.sum()}")
df.loc[invalid_age, "age"] = np.nan

# unit_price: use the IQR method to detect outliers
Q1 = df["unit_price"].quantile(0.25)
Q3 = df["unit_price"].quantile(0.75)
IQR = Q3 - Q1
lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR

price_before = df["unit_price"].copy()
# A price can never be negative, regardless of the IQR bounds
outlier_price = (df["unit_price"] < max(lower, 0)) | (df["unit_price"] > upper)
print(f"unit_price outliers found: {outlier_price.sum()} "
      f"(valid range: {max(lower, 0):.2f} to {upper:.2f})")
df.loc[outlier_price, "unit_price"] = np.nan

# ---------------------------------------------------------------------
# 6. Handle missing values
# ---------------------------------------------------------------------
print("\nMissing values before imputation:\n", df.isna().sum())

# age -> median age
df["age"] = df["age"].fillna(df["age"].median())

# unit_price -> median price per category
df["unit_price"] = df.groupby("category")["unit_price"].transform(
    lambda x: x.fillna(x.median())
)

# rating -> median rating
df["rating"] = df["rating"].fillna(df["rating"].median())

print("\nMissing values after imputation:\n", df.isna().sum())

# ---------------------------------------------------------------------
# 7. Parse and standardize dates
# ---------------------------------------------------------------------
df["order_date"] = pd.to_datetime(df["order_date"], dayfirst=False,
                                   format="mixed", errors="coerce")
print("\nInvalid dates after parsing:", df["order_date"].isna().sum())
df["order_month"] = df["order_date"].dt.to_period("M").astype(str)

# ---------------------------------------------------------------------
# 8. Feature engineering
# ---------------------------------------------------------------------
df["age"] = df["age"].round(0).astype(int)
df["unit_price"] = df["unit_price"].round(2)
df["total_sales"] = (df["quantity"] * df["unit_price"]).round(2)

print("\nCleaned data summary:\n", df.describe(include="all"))

# ---------------------------------------------------------------------
# 9. Visualizations
# ---------------------------------------------------------------------

# 9a. Age & unit_price distributions: before vs after cleaning
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

sns.boxplot(x=price_before, ax=axes[0, 0], color="salmon")
axes[0, 0].set_title("Unit Price - Before Cleaning")

sns.boxplot(x=df["unit_price"], ax=axes[0, 1], color="lightgreen")
axes[0, 1].set_title("Unit Price - After Cleaning")

sns.histplot(df["age"], bins=20, ax=axes[1, 0], color="steelblue")
axes[1, 0].set_title("Age Distribution - After Cleaning")

sns.histplot(df["total_sales"], bins=20, ax=axes[1, 1], color="orange")
axes[1, 1].set_title("Total Sales Distribution")

plt.tight_layout()
plt.savefig("distributions.png", dpi=150)
plt.close()
print("Saved distributions.png")

# 9b. Sales by region
plt.figure(figsize=(7, 5))
region_sales = df.groupby("region")["total_sales"].sum().sort_values(ascending=False)
sns.barplot(x=region_sales.index, y=region_sales.values, hue=region_sales.index, palette="Blues_d", legend=False)
plt.title("Total Sales by Region")
plt.ylabel("Total Sales ($)")
plt.tight_layout()
plt.savefig("sales_by_region.png", dpi=150)
plt.close()
print("Saved sales_by_region.png")

# 9c. Sales by category
plt.figure(figsize=(7, 5))
cat_sales = df.groupby("category")["total_sales"].sum().sort_values(ascending=False)
sns.barplot(x=cat_sales.values, y=cat_sales.index, hue=cat_sales.index, palette="Greens_d", legend=False)
plt.title("Total Sales by Category")
plt.xlabel("Total Sales ($)")
plt.tight_layout()
plt.savefig("sales_by_category.png", dpi=150)
plt.close()
print("Saved sales_by_category.png")

# 9d. Monthly sales trend
plt.figure(figsize=(9, 5))
monthly_sales = df.groupby("order_month")["total_sales"].sum().sort_index()
plt.plot(monthly_sales.index, monthly_sales.values, marker="o", color="purple")
plt.title("Monthly Sales Trend (2025)")
plt.ylabel("Total Sales ($)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("monthly_sales_trend.png", dpi=150)
plt.close()
print("Saved monthly_sales_trend.png")

# 9e. Correlation heatmap
plt.figure(figsize=(6, 5))
numeric_cols = ["age", "quantity", "unit_price", "rating", "total_sales"]
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png", dpi=150)
plt.close()
print("Saved correlation_heatmap.png")

# ---------------------------------------------------------------------
# 10. Summary dashboard (combined view)
# ---------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Sales Data Dashboard", fontsize=16, fontweight="bold")

sns.barplot(x=region_sales.index, y=region_sales.values, ax=axes[0, 0], hue=region_sales.index, palette="Blues_d", legend=False)
axes[0, 0].set_title("Total Sales by Region")
axes[0, 0].set_ylabel("Total Sales ($)")

sns.barplot(x=cat_sales.values, y=cat_sales.index, ax=axes[0, 1], hue=cat_sales.index, palette="Greens_d", legend=False)
axes[0, 1].set_title("Total Sales by Category")
axes[0, 1].set_xlabel("Total Sales ($)")

axes[1, 0].plot(monthly_sales.index, monthly_sales.values, marker="o", color="purple")
axes[1, 0].set_title("Monthly Sales Trend")
axes[1, 0].tick_params(axis="x", rotation=45)

rating_counts = df["rating"].value_counts().sort_index()
sns.barplot(x=rating_counts.index.astype(int), y=rating_counts.values,
            ax=axes[1, 1], hue=rating_counts.index.astype(int),
            palette="Oranges_d", legend=False)
axes[1, 1].set_title("Customer Rating Distribution")
axes[1, 1].set_xlabel("Rating")
axes[1, 1].set_ylabel("Number of Orders")

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("dashboard.png", dpi=150)
plt.close()
print("Saved dashboard.png")

# ---------------------------------------------------------------------
# 11. Save the cleaned dataset
# ---------------------------------------------------------------------
df.to_csv("cleaned_sales_data.csv", index=False)
print("\nSaved cleaned_sales_data.csv with shape:", df.shape)

# ---------------------------------------------------------------------
# 12. Key insights summary
# ---------------------------------------------------------------------
print("\n===== KEY INSIGHTS =====")
print(f"Top region by sales   : {region_sales.idxmax()} (${region_sales.max():,.2f})")
print(f"Top category by sales : {cat_sales.idxmax()} (${cat_sales.max():,.2f})")
print(f"Average order value   : ${df['total_sales'].mean():,.2f}")
print(f"Average customer rating: {df['rating'].mean():.2f} / 5")
print(f"Best sales month      : {monthly_sales.idxmax()} (${monthly_sales.max():,.2f})")
