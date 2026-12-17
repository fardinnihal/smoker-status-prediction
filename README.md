# Smoker Status Prediction from Bio-Signals: Tuned XGBoost Reaching 0.888 ROC-AUC

Binary classification of smoking status from health check-up measurements
(blood pressure, cholesterol, liver enzymes, body measurements, etc.), using data
in the style of the Kaggle Playground Series S3E24 competition.

The tuned XGBoost model reaches **0.888 ROC-AUC and 0.806 accuracy** on a held-out
validation set. That is a strong result for this task. It has not been scored on the
official competition test set, so it is not directly comparable with the Kaggle leaderboard.

## Approach

**Models compared**
- Logistic Regression (with standard scaling)
- Random Forest
- XGBoost

**Feature configurations**
1. **All Features**: every original column (except `id`)
2. **Removed Features**: drops age, height, weight, waist, eyesight and hearing
3. **Correlation matrix**: drops the features with near-zero correlation to the target (hearing left/right, urine protein)
4. **Feature Engineered**: adds clinical features (BMI, waist-height ratio, pulse pressure, mean arterial pressure, LDL/HDL, TG/HDL, cholesterol/HDL, non-HDL cholesterol, AST/ALT, GTP/ALT)
5. **Feature Engineered with Correlation Matrix**: configurations 3 and 4 combined

**Evaluation**
- Stratified 80/20 hold-out split, scored with accuracy and ROC-AUC
- 5-fold stratified cross-validation on identical folds for every configuration
- XGBoost hyperparameter tuning with `RandomizedSearchCV` (40 candidates × 5 folds)
- The final model is retrained on all training rows and used to predict the test set

## Results (hold-out validation, 3,000 rows)

ROC-AUC by model and feature configuration:

| Model               | Removed Features | All Features | Correlation matrix |
|---------------------|-----------------:|-------------:|-------------------:|
| Logistic Regression | 0.860 | 0.868 | 0.868 |
| Random Forest       | 0.870 | 0.878 | 0.880 |
| XGBoost             | 0.871 | 0.882 | **0.884** |

Tuned XGBoost (correlation features):

|                 | Accuracy | ROC-AUC |
|-----------------|---------:|--------:|
| Untuned XGBoost | 0.800 | 0.884 |
| Tuned XGBoost   | **0.806** | **0.888** |

**Findings**
- XGBoost was the best model in every feature configuration.
- Removing age, height, weight and waist lowered ROC-AUC by about 0.01 for every model, so these features carry real signal.
- Correlation-based selection matched or slightly beat the full feature set: a simpler model with no loss in performance.
- Tuning chose shallower trees (`max_depth=4`) and stronger regularization (`reg_lambda=10`, `min_child_weight=5`), which suggests the untuned model was overfitting slightly.

## Files

| File | Description |
|------|-------------|
| `smoker_classification.py` | Full pipeline, cleaned up: EDA, feature configurations, model comparison, cross-validation, tuning, final predictions |
| `idk.py` | Original working script that produced the results, the predictions and the saved model |
| `predictions.csv` | Predicted probability of smoking for each test `id` (10,000 rows) |
| `tuned_xgboost.json` | Final tuned XGBoost model (300 trees), trained on the "Correlation matrix" features |

## Using the saved model

```python
import pandas as pd
import xgboost as xgb

model = xgb.XGBClassifier()
model.load_model("tuned_xgboost.json")

df = pd.read_csv("smoker_test.csv")
X = df.drop(columns=['id', 'hearing(left)', 'hearing(right)', 'Urine protein'])
X = X[model.get_booster().feature_names]   # same columns, same order as training
proba = model.predict_proba(X)[:, 1]
```

## How to run

```bash
pip install numpy pandas scikit-learn xgboost matplotlib seaborn
python smoker_classification.py
```

The script expects `smoker_train.csv` and `smoker_test.csv` in the same folder.
They are not included in this repository.
