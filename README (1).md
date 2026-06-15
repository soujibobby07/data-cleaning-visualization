# Data Cleaning & Visualization Project

Work on a raw dataset to clean, process, and visualize insights — using a
synthetic e-commerce sales dataset with realistic data quality issues.

## Project Overview

The raw dataset (`raw_sales_data.csv`, 615 rows) intentionally contains
common real-world problems:

- Missing values in `age`, `unit_price`, and `rating`
- 14 fully duplicated rows
- Inconsistent text casing/whitespace in `region` and `category`
  (e.g. `" north "`, `"NORTH"`, `"North"`)
- Invalid ages (e.g. `-5`, `150`, `200`)
- Extreme price outliers (e.g. `$9999.99`, `-$50`)
- Mixed date formats (`YYYY-MM-DD` and `DD/MM/YYYY`)

## What This Project Does

1. **Inspect** the raw data — shape, dtypes, missing values, duplicates
2. **Clean text columns** — strip whitespace, standardize casing
3. **Remove duplicate rows**
4. **Fix invalid/outlier values** — realistic age range (0-100), IQR-based
   price outlier detection, and rejection of negative prices
5. **Handle missing values** — median imputation (per-category for price)
6. **Parse and standardize dates**
7. **Engineer a `total_sales` feature** (`quantity x unit_price`)
8. **Visualize insights** with Matplotlib/Seaborn
9. **Build a summary dashboard**
10. **Save the cleaned dataset**

## Files

| File | Description |
|---|---|
| `data_cleaning_visualization.ipynb` | Main Jupyter notebook with full code, explanations, and visualizations |
| `data_cleaning_visualization.py` | Standalone Python script version (same logic) |
| `generate_raw_data.py` | Script used to generate the synthetic raw dataset |
| `raw_sales_data.csv` | The raw, messy dataset (input) |
| `cleaned_sales_data.csv` | The cleaned dataset (output) |
| `missing_values_before.png` | Heatmap of missing values before cleaning |
| `distributions.png` | Before/after distributions for price, age, and total sales |
| `sales_by_region.png` | Bar chart of total sales by region |
| `sales_by_category.png` | Bar chart of total sales by category |
| `monthly_sales_trend.png` | Line chart of monthly sales trend |
| `correlation_heatmap.png` | Correlation heatmap of numeric features |
| `dashboard.png` | Combined summary dashboard (4-panel) |
| `requirements.txt` | Python dependencies |

## How to Run

```bash
pip install -r requirements.txt
python generate_raw_data.py          # (optional) regenerate raw data
python data_cleaning_visualization.py
```

Or open `data_cleaning_visualization.ipynb` in Jupyter Notebook / JupyterLab
/ VS Code and run all cells.

## Key Insights

- **Top region by sales**: West (~$129,169)
- **Top category by sales**: Furniture (~$104,639)
- **Average order value**: ~$765
- **Average customer rating**: 2.97 / 5
- **Best sales month**: March 2025 (~$46,423)

## Expected Outcome

Hands-on experience in data preprocessing (handling missing values,
duplicates, and outliers), data visualization, and storytelling with data
through a multi-panel dashboard.
