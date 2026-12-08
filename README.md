# Concrete Compressive Strength Prediction — Multiple Linear Regression

An end-to-end **Multiple Linear Regression** project in Python analyzing how concrete mix ingredients and curing age affect compressive strength (`MPa`), using the Kaggle Concrete Compressive Strength dataset.

---

## 📊 Dataset Overview

- **Source:** [Kaggle — Concrete Compressive Strength Dataset](https://www.kaggle.com/datasets/prathamtripathi/regression-with-neural-networking/data) (`concrete_data.csv`)
- **Raw Records:** 1,030 samples across 9 numerical columns (`8` input features + `1` target variable)
- **Cleaned Records:** 1,005 unique samples (25 duplicate rows removed to avoid train-test leakage)
- **Missing Values:** 0 across all columns

| Feature | Unit | Role |
| :--- | :--- | :--- |
| `Cement` | kg/m³ | Input ($X$) |
| `Blast Furnace Slag` | kg/m³ | Input ($X$) |
| `Fly Ash` | kg/m³ | Input ($X$) |
| `Water` | kg/m³ | Input ($X$) |
| `Superplasticizer` | kg/m³ | Input ($X$) |
| `Coarse Aggregate` | kg/m³ | Input ($X$) |
| `Fine Aggregate` | kg/m³ | Input ($X$) |
| `Age` | Days (1–365) | Input ($X$) |
| `Strength` | MPa | Target ($y$) |

---

## 🛠️ Workflow

1. **Data Loading & Inspection:** Loaded `concrete_data.csv` with Pandas and verified column data types (`float64` / `int64`) and summary ranges.
2. **Data Cleaning:** Checked for null values (`0` found) and dropped `25` duplicate records (`df.drop_duplicates().reset_index(drop=True)`), leaving `1,005` rows.
3. **Exploratory Data Analysis (EDA):**
   - Plotted a scatter plot of `Cement` vs. `Strength` showing a clear positive upward trend.
   - Generated a Pearson correlation heatmap across all 9 variables.
4. **Train-Test Split:** Separated predictors (`X`) and target (`y = Strength`) and split the data 80/20 (`train_test_split(..., test_size=0.2, random_state=42)` → `804` training samples, `201` test samples).
5. **Model Training:** Fitted `LinearRegression()` from `scikit-learn` on `X_train` and `y_train`.
6. **Evaluation & Diagnostics:** Computed $R^2$ and RMSE on `X_test`, and visualized **Actual vs. Predicted Strength** and **Residuals vs. Predicted Values**.

---

## 🔍 Key Findings & Model Results

### 1. Correlation Insights
- **Positive Drivers of Strength:** `Cement` (`+0.49`), `Superplasticizer` (`+0.34`), and `Age` (`+0.34`) show the strongest positive linear relationships with compressive strength.
- **Negative Driver of Strength:** `Water` (`-0.27`) negatively correlates with strength, as excess water increases porosity after curing.
- **Ingredient Interactions:** `Water` and `Superplasticizer` show a strong negative correlation (`-0.65`), reflecting how superplasticizers reduce water demand while maintaining workability.

### 2. Learned Regression Coefficients
| Feature | Coefficient | Effect on Strength (per unit increase) |
| :--- | :---: | :--- |
| `Superplasticizer` | `+0.3315` | Strongest positive weight per kg/m³ |
| `Cement` | `+0.1167` | Positive binder contribution |
| `Age` | `+0.1106` | Strength gain over curing days |
| `Blast Furnace Slag` | `+0.0981` | Positive supplementary binder effect |
| `Fly Ash` | `+0.0846` | Positive supplementary binder effect |
| `Fine Aggregate` | `+0.0206` | Minor positive linear weight |
| `Coarse Aggregate` | `+0.0155` | Minor positive linear weight |
| `Water` | `-0.1314` | Negative impact from excess water |

### 3. Test Set Evaluation Metrics
- **$R^2$ Score:** `0.5802` (~58.0% of variance in compressive strength explained)
- **Root Mean Squared Error (RMSE):** `11.19 MPa`

> **Takeaway:** A baseline linear model captures the core physical directions of concrete mix design (cement and curing age increase strength; excess water reduces it), while residual curvature highlights non-linear hydration behavior over `Age` and water-to-binder interactions.

---

## 📈 Visualizations

Save your notebook plots inside a `charts/` folder to display them here:

```markdown
![Feature Correlation Matrix](charts/correlation_heatmap.png)
![Actual vs Predicted Concrete Strength](charts/actual_vs_predicted.png)
![Residuals vs Predicted Values](charts/residuals_plot.png)
