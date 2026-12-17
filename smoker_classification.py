"""
Binary Prediction of Smoker Status from Bio-Signals
====================================================
Compares Logistic Regression, Random Forest and XGBoost across five
feature configurations, evaluates with accuracy and ROC-AUC (hold-out
validation + 5-fold cross-validation), tunes the best XGBoost with
RandomizedSearchCV, and produces predictions for the test set.
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import (RandomizedSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 250)

TRAIN_PATH = "smoker_train.csv"
TEST_PATH = "smoker_test.csv"
TARGET = 'smoking'

# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
train_data = pd.read_csv(TRAIN_PATH).drop_duplicates(subset="id")
test_data = pd.read_csv(TEST_PATH)

# ---------------------------------------------------------------------------
# 2. Exploratory analysis: correlation matrix
# ---------------------------------------------------------------------------
corr_matrix = train_data.corr(numeric_only=True)

plt.figure(figsize=(20, 16))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, vmin=-1, vmax=1, linewidths=0.5)
plt.title("Correlation Matrix - Smoking Dataset")
plt.tight_layout()
plt.savefig("correlation_matrix.png", dpi=150)
plt.close()

target_corr = corr_matrix[TARGET].drop([TARGET, 'id']).sort_values()
print("Correlation of each feature with smoking:\n", target_corr, "\n")

# ---------------------------------------------------------------------------
# 3. Feature configurations
# ---------------------------------------------------------------------------
# (a) Removed Features: drop anthropometric / sensory features
removed_cols = ['age', 'height(cm)', 'weight(kg)', 'waist(cm)',
                'eyesight(left)', 'eyesight(right)',
                'hearing(left)', 'hearing(right)']
train_removed = train_data.drop(removed_cols, axis=1)
test_removed = test_data.drop(removed_cols, axis=1)

# (b) Correlation matrix: drop features with near-zero correlation to target
low_corr_cols = ['hearing(left)', 'hearing(right)', 'Urine protein']
train_corr = train_data.drop(low_corr_cols, axis=1)
test_corr = test_data.drop(low_corr_cols, axis=1)


# (c) Feature engineering: clinically motivated derived features
def feature_engineering(df):
    df = df.copy()
    eps = 1e-8
    df['bmi'] = df['weight(kg)'] / (df['height(cm)'] / 100) ** 2
    df['waist_height_ratio'] = df['waist(cm)'] / df['height(cm)']
    df['pulse_pressure'] = df['systolic'] - df['relaxation']
    df['MAP'] = (df['systolic'] + 2 * df['relaxation']) / 3
    df['LDL_HDL_ratio'] = df['LDL'] / (df['HDL'] + eps)
    df['TG_HDL_ratio'] = df['triglyceride'] / (df['HDL'] + eps)
    df['cholesterol_HDL_ratio'] = df['Cholesterol'] / (df['HDL'] + eps)
    df['non_HDL_cholesterol'] = df['Cholesterol'] - df['HDL']
    df['AST_ALT_ratio'] = df['AST'] / (df['ALT'] + eps)
    df['Gtp_ALT_ratio'] = df['Gtp'] / (df['ALT'] + eps)
    return df


train_fe = feature_engineering(train_data)
test_fe = feature_engineering(test_data)
train_fe_corr = feature_engineering(train_corr)
test_fe_corr = feature_engineering(test_corr)

configs = {
    "Removed Features": (train_removed, test_removed),
    "All Features": (train_data, test_data),
    "Correlation matrix": (train_corr, test_corr),
    "Feature Engineered": (train_fe, test_fe),
    "Feature Engineered with Correlation Matrix": (train_fe_corr, test_fe_corr),
}


def split_xy(df):
    return df.drop([TARGET, 'id'], axis=1), df[TARGET]


# ---------------------------------------------------------------------------
# 4. Models
# ---------------------------------------------------------------------------
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000)),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, n_jobs=-1, random_state=42, max_features='sqrt'),
    "XGBoost": xgb.XGBClassifier(
        n_estimators=500, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric='logloss', random_state=42),
}

# ---------------------------------------------------------------------------
# 5. Hold-out validation (80/20 stratified split)
# ---------------------------------------------------------------------------
splits = {}
acc_results, auc_results = {}, {}

for config, (train_df, _) in configs.items():
    X, y = split_xy(train_df)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y)
    splits[config] = (X_tr, X_val, y_tr, y_val)

    print(f"===== {config} =====")
    for name, model in models.items():
        model.fit(X_tr, y_tr)
        pred = model.predict(X_val)
        proba = model.predict_proba(X_val)[:, 1]
        acc = accuracy_score(y_val, pred)
        auc = roc_auc_score(y_val, proba)
        acc_results.setdefault(name, {})[config] = acc
        auc_results.setdefault(name, {})[config] = auc
        print(f"{name:20s} accuracy: {acc:.5f}   ROC-AUC: {auc:.5f}")

acc_df = pd.DataFrame(acc_results).T
auc_df = pd.DataFrame(auc_results).T
print("\nAccuracy:\n", acc_df)
print("\nROC-AUC:\n", auc_df)

best_model, best_features = auc_df.stack().idxmax()
print(f"\nBest (by ROC-AUC): {best_model} with {best_features}, "
      f"AUC = {auc_df.loc[best_model, best_features]:.5f}, "
      f"accuracy = {acc_df.loc[best_model, best_features]:.5f}")

# ---------------------------------------------------------------------------
# 6. 5-fold stratified cross-validation (same folds for every configuration)
# ---------------------------------------------------------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_rows = []
for config, (train_df, _) in configs.items():
    X, y = split_xy(train_df)
    for name, model in models.items():
        s = cross_validate(model, X, y, cv=cv,
                           scoring=['accuracy', 'roc_auc'], n_jobs=-1)
        cv_rows.append({
            "Model": name, "Features": config,
            "Acc mean": s['test_accuracy'].mean(), "Acc std": s['test_accuracy'].std(),
            "AUC mean": s['test_roc_auc'].mean(), "AUC std": s['test_roc_auc'].std(),
        })

cv_df = pd.DataFrame(cv_rows).sort_values("AUC mean", ascending=False)
print("\n=== 5-fold CV results (sorted by ROC-AUC) ===")
print(cv_df.to_string(index=False, float_format="%.5f"))

# ---------------------------------------------------------------------------
# 7. Hyperparameter tuning of XGBoost on the best configuration
# ---------------------------------------------------------------------------
param_dist = {
    'n_estimators': [300, 500, 800],
    'max_depth': [4, 6, 8],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.7, 0.8, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'reg_alpha': [0, 0.001, 0.01, 0.1, 1],     # L1 regularization
    'reg_lambda': [0.5, 1, 2, 3, 5, 10],       # L2 regularization
    'min_child_weight': [1, 3, 5],
}

xt, xv, yt, yv = splits[best_features]
search = RandomizedSearchCV(
    xgb.XGBClassifier(eval_metric='logloss', random_state=42),
    param_dist, n_iter=40, scoring='roc_auc', cv=5,
    n_jobs=-1, random_state=42, verbose=1)
search.fit(xt, yt)

best = search.best_estimator_
pred = best.predict(xv)
best_proba = best.predict_proba(xv)[:, 1]
print("Best params:", search.best_params_)
print(f"Tuned XGBoost   accuracy: {accuracy_score(yv, pred):.5f}, "
      f"F1: {f1_score(yv, pred):.5f}, ROC-AUC: {roc_auc_score(yv, best_proba):.5f}")
print(f"Untuned XGBoost accuracy: {acc_df.loc['XGBoost', best_features]:.5f}, "
      f"ROC-AUC: {auc_df.loc['XGBoost', best_features]:.5f}")

# ---------------------------------------------------------------------------
# 8. Final model: retrain on all training rows, predict test set, save
# ---------------------------------------------------------------------------
train_df, test_df = configs[best_features]
X_full, y_full = split_xy(train_df)

final_model = xgb.XGBClassifier(eval_metric='logloss', random_state=42,
                                **search.best_params_)
final_model.fit(X_full, y_full)
final_model.save_model("tuned_xgboost.json")
with open("tuned_xgboost_features.json", "w") as f:
    json.dump(list(X_full.columns), f)

X_test = test_df.drop(columns=['id', TARGET], errors='ignore')[X_full.columns]
test_proba = final_model.predict_proba(X_test)[:, 1]

if TARGET in test_df.columns:
    y_test = test_df[TARGET]
    test_pred = final_model.predict(X_test)
    print(f"\n=== TEST SET ({best_features}) ===")
    print(f"Accuracy: {accuracy_score(y_test, test_pred):.5f}")
    print(f"F1:       {f1_score(y_test, test_pred):.5f}")
    print(f"ROC-AUC:  {roc_auc_score(y_test, test_proba):.5f}")
else:
    pd.DataFrame({'id': test_df['id'], TARGET: test_proba}).to_csv(
        "predictions.csv", index=False)
    print(f"\nTest labels not available; saved {len(test_df)} predictions to predictions.csv")
