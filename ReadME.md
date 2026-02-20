# 🏠 Real Estate Price Prediction

Predict housing sale prices using an ensemble of regression models trained on the [Kaggle House Prices dataset](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).

---

## Results

| Model | CV RMSE (log) | Approx. $ Error |
|---|---|---|
| Ridge Regression | 0.1561 | $27,539 |
| Random Forest | 0.1421 | $24,893 |
| Gradient Boosting | 0.1320 | $23,002 |
| XGBoost-style GB | 0.1305 | $22,726 |
| **Weighted Ensemble** | **~0.128** | **~$22,200** |

Evaluated with 5-fold cross-validation. Final predictions use a weighted ensemble (weights ∝ 1/RMSE).

---

## Project Structure

```
├── real_estate_ml.py       # Full pipeline: EDA → features → training → submission
├── streamlit_app.py        # Interactive price predictor web app
├── submission.csv          # Kaggle-ready predictions
├── eda_dashboard.png       # 8-panel exploratory data analysis
├── model_evaluation.png    # CV comparison + feature importances
├── predictions_plot.png    # Actual vs predicted for all models
└── README.md
```

---

## Quickstart

```bash
# Install dependencies
pip install scikit-learn pandas numpy matplotlib seaborn

# Run the full ML pipeline
python real_estate_ml.py

# Launch the interactive web app
pip install streamlit
streamlit run streamlit_app.py
```

---

## Pipeline Overview

**1. Data Cleaning**
- Categorical NAs filled with `'None'` (representing absent features like no pool, no garage)
- Numeric NAs filled with `0` for area/count columns
- `LotFrontage` imputed using neighborhood median

**2. Feature Engineering** — 81 raw → 92 total features

| Feature | Description |
|---|---|
| `TotalSF` | Basement + 1st floor + 2nd floor area |
| `TotalBath` | Full + half baths (weighted) across all floors |
| `HouseAge` | Year sold minus year built |
| `RemodelAge` | Years since last remodel |
| `QualSF` | Overall quality × total SF (interaction term) |
| `QualCond` | Overall quality × overall condition |
| `PorchSF` | Sum of all porch types |
| `IsRemodeled` | Binary flag for remodeled homes |
| `HasPool / HasGarage / HasBsmt / HasFireplace` | Binary presence flags |

Quality columns (`ExterQual`, `KitchenQual`, etc.) are ordinally encoded: `Ex=5 > Gd=4 > TA=3 > Fa=2 > Po=1 > None=0`.

**3. Target Transformation**

`SalePrice` is log-transformed (`log1p`) before training to normalize the right-skewed distribution and reduce the influence of outliers.

**4. Models**

- **Ridge Regression** — regularized linear baseline
- **Random Forest** — 200 trees, max depth 15
- **Gradient Boosting** — 300 estimators, learning rate 0.05
- **XGBoost-style GB** — 500 estimators, learning rate 0.03, subsampling

**5. Ensemble**

Predictions are blended using inverse-RMSE weights so better-performing models contribute more:

```python
weights = 1 / cv_rmse_per_model
weights = weights / weights.sum()
final_prediction = sum(w * model.predict(X) for w, model in zip(weights, models))
```

---

## Top Predictors

Based on Gradient Boosting feature importances:

1. `OverallQual` — build quality rating
2. `GrLivArea` — above-ground living area
3. `TotalSF` — total finished square footage
4. `QualSF` — quality × area interaction
5. `Neighborhood` — location
6. `YearBuilt` — construction year
7. `GarageCars` — garage capacity
8. `TotalBsmtSF` — basement size

---

## Skills Covered

- Regression modeling (linear, tree-based, boosting)
- Missing value imputation strategies
- Ordinal and label encoding
- Feature engineering and interaction terms
- Cross-validation and model evaluation
- Ensemble / model blending
- Deployment with Streamlit