import numpy as np
import pandas as pd
from mpmath.math2 import sqrt2
from sklearn.model_selection import train_test_split
import xgboost as xgb
from sklearn.metrics import accuracy_score,f1_score,roc_auc_score,roc_curve
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
import seaborn as sns
import matplotlib.pyplot as plt

train_data = pd.read_csv("smoker_train.csv")
train_data=train_data.drop_duplicates(subset="id")
test_data = pd.read_csv("smoker_test.csv")
test_data= test_data.drop_duplicates(subset="id")
train_data_1= train_data.drop(['age','height(cm)','weight(kg)','waist(cm)','eyesight(left)','eyesight(right)','hearing(left)','hearing(right)'],axis=1)
test_data_1 = test_data.drop(['age','height(cm)','weight(kg)','waist(cm)','eyesight(left)','eyesight(right)','hearing(left)','hearing(right)'],axis=1)

train_data = pd.read_csv("smoker_train.csv")
test_data = pd.read_csv("smoker_test.csv")

print("Original train shape:", train_data.shape)
print("Original test shape:", test_data.shape)

print("Duplicate test IDs:", test_data['id'].duplicated().sum())
print("Minimum test ID:", test_data['id'].min())
print("Maximum test ID:", test_data['id'].max())
sub = pd.read_csv("predictions.csv")
print(sub.shape)
print(sub.head())
#correlation matrix
corr_matrix = train_data.corr(numeric_only=True)

plt.figure(figsize=(20, 16))

sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    linewidths=0.5
)

plt.title("Correlation Matrix - Smoking Dataset")
plt.tight_layout()


#another train and test data, by removing features which has less impact judged by correlation_matrix
train_data_corr=train_data.drop(['hearing(left)','hearing(right)','Urine protein'],axis=1)
test_data_corr = test_data.drop(['hearing(left)','hearing(right)','Urine protein'],axis=1)

#Feature Engineering
def feature_engineering(train_data):
    train_data=train_data.copy()
#bmi
    train_data['bmi']=train_data['weight(kg)'] / (train_data['height(cm)'] / 100)**2
#pulse pressure
    train_data['pulse_pressure']=(train_data['systolic']-train_data['relaxation'])
#waist-height ratio
    train_data['waist_height_ratio']=(train_data['waist(cm)']/train_data['height(cm)'])
    train_data['LDL_HDL_ratio'] = (
        train_data['LDL'] / (train_data['HDL'] + 1e-8)
    )
    train_data['MAP'] = (
                    train_data['systolic'] + 2 * train_data['relaxation']
            ) / 3
    train_data['TG_HDL_ratio'] = (
        train_data['triglyceride'] / (train_data['HDL'] + 1e-8)
    )

    train_data['cholesterol_HDL_ratio'] = (
        train_data['Cholesterol'] / (train_data['HDL'] + 1e-8)
    )

    train_data['non_HDL_cholesterol'] = (
        train_data['Cholesterol'] - train_data['HDL']
    )

    # Liver enzyme measurements
    train_data['AST_ALT_ratio'] = (
        train_data['AST'] / (train_data['ALT'] + 1e-8)
    )

    train_data['Gtp_ALT_ratio'] = (
        train_data['Gtp'] / (train_data['ALT'] + 1e-8)
    )

    return train_data
#only feature engineering the dataset,without removing features from correlational matrix
train_data_fe= feature_engineering(train_data)
test_data_fe= feature_engineering(test_data)
#with both correlation matrix and feature engineering
train_data_fe_corr=feature_engineering(train_data_corr)
test_data_fe_corr=feature_engineering(test_data_corr)
target= 'smoking'

x= train_data_1.drop(['smoking','id'],axis=1)
y= train_data_1[target]
x_train,x_val,y_train,y_val = train_test_split(x,y,test_size=0.20,random_state=42,stratify=y)
x_1=train_data.drop(['smoking','id'],axis=1)
y_1=train_data[target]
x_1_train,x_1_val,y_1_train,y_1_val=train_test_split(x_1,y_1,test_size=0.20,random_state=42,stratify=y_1)
x_corr = train_data_corr.drop(['smoking','id'],axis=1)
y_corr=train_data_corr[target]
x_corr_train,x_corr_val,y_corr_train,y_corr_val=train_test_split(x_corr,y_corr,test_size=0.20,random_state=42,stratify=y_corr)
x_fe=train_data_fe.drop(['smoking','id'],axis=1)
y_fe=train_data_fe[target]
x_fe_train,x_fe_val,y_fe_train,y_fe_val=train_test_split(x_fe,y_fe,test_size=0.20,random_state=42,stratify=y_fe)
x_fe_corr=train_data_fe_corr.drop(['smoking','id'],axis=1)
y_fe_corr=train_data_fe_corr[target]
x_fe_corr_train,x_fe_corr_val,y_fe_corr_train,y_fe_corr_val=train_test_split(x_fe_corr,y_fe_corr,test_size=0.20,random_state=42,stratify=y_fe_corr)
models= {
    "Logistic Regression":make_pipeline(
        StandardScaler(),LogisticRegression(max_iter=1000)
    ),
    "Random Forest":RandomForestClassifier(
        n_estimators=100,n_jobs=1,random_state=42,max_features='sqrt',max_depth=None,min_samples_split=2
    ),
    "XGBoost":xgb.XGBClassifier(
    n_estimators=500, learning_rate=0.05, max_depth=6,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric='logloss', random_state=42)
}
results = {}
auc_results= {}
print("------By removing some features in this dataset, let's see how the models perform----")
for name,model in models.items():
    model.fit(x_train,y_train)
    pred= model.predict(x_val)
    proba = model.predict_proba(x_val)[:, 1]
    accuracy=  accuracy_score(y_val,pred)
    auc=roc_auc_score(y_val,proba)
    results[name] = {"Removed Features": accuracy}
    auc_results[name]= {"Removed Features": auc}
    print(f"For model {name},accuracy is: {accuracy:.5f},roc-auc score is: {auc:.5f}")
print("----By keeping the features as it is, let's see how the models perform------")
for name,model in models.items():
    model.fit(x_1_train,y_1_train)
    pred_1= model.predict(x_1_val)
    proba_1 = model.predict_proba(x_1_val)[:, 1]
    accuracy= accuracy_score(y_1_val,pred_1)
    auc=roc_auc_score(y_1_val,proba_1)
    results[name]["All Features"] = accuracy
    auc_results[name]["All Features"]=auc
    print(f"For model {name},accuracy is: {accuracy:.5f}, roc-auc score is: {auc:.5f}")
print("===By removing features judging from correlation matrix===")
for name,model in models.items():
    model.fit(x_corr_train,y_corr_train)
    pred_corr= model.predict(x_corr_val)
    proba_corr = model.predict_proba(x_corr_val)[:, 1]
    accuracy= accuracy_score(y_corr_val,pred_corr)
    auc=roc_auc_score(y_corr_val,proba_corr)
    results[name]["Correlation matrix"] = accuracy
    auc_results[name]["Correlation matrix"] = auc
    print(f"For model {name},accuracy is: {accuracy:.5f}, roc-auc score is: {auc: .5f}")

print("===By Feature Engineering")
for name,model in models.items():
    model.fit(x_fe_train,y_fe_train)
    pred_fe= model.predict(x_fe_val)
    proba_fe = model.predict_proba(x_fe_val)[:, 1]
    accuracy= accuracy_score(y_fe_val,pred_fe)
    auc=roc_auc_score(y_fe_val,proba_fe)
    results[name]["Feature Engineered"] = accuracy
    auc_results[name]["Feature Engineered"]=auc
    print(f"For model {name},accuracy is: {accuracy:.5f}, roc-auc score is: {auc:.5f}")
print("====By feature Engineering the dataset with removed features based on Correlation Matrix==")
for name,model in models.items():
    model.fit(x_fe_corr_train,y_fe_corr_train)
    pred_fe_corr= model.predict(x_fe_corr_val)
    proba_fe_corr = model.predict_proba(x_fe_corr_val)[:, 1]
    accuracy= accuracy_score(y_fe_corr_val,pred_fe_corr)
    auc=roc_auc_score(y_fe_corr_val,proba_fe_corr)
    results[name]["Feature Engineered with Correlation Matrix"] = accuracy
    auc_results[name]["Feature Engineered with Correlation Matrix"]=auc
    print(f"For model {name},accuracy is: {accuracy:.5f}, roc-auc score is: {auc:.5f}")
results_df = pd.DataFrame(results).T
auc_df = pd.DataFrame(auc_results).T
print("\nAccuracy:\n", results_df)
print("\nROC-AUC:\n", auc_df)


# best by accuracy
best_model, best_features = results_df.stack().idxmax()
best_accuracy = results_df.stack().max()
print(f"\nBest model (accuracy): {best_model}")
print(f"Best feature configuration: {best_features}")
print(f"Best accuracy: {best_accuracy:.5f}")

# best by ROC-AUC
best_auc_model, best_auc_features = auc_df.stack().idxmax()
best_roc_auc_score = auc_df.stack().max()
print(f"\nBest model (ROC-AUC): {best_auc_model}")
print(f"Best feature configuration: {best_auc_features}")
print(f"Best ROC-AUC score: {best_roc_auc_score:.5f}")


from sklearn.model_selection import RandomizedSearchCV

param_dist = {
    'n_estimators': [300, 500, 800],
    'max_depth': [4, 6, 8],
    'learning_rate': [0.01, 0.05, 0.1],
    'subsample': [0.7, 0.8, 1.0],
    'colsample_bytree': [0.6, 0.8, 1.0],
    'reg_alpha': [0, 0.001, 0.01, 0.1, 1], #for L1 regularization
    'reg_lambda': [0.5, 1, 2, 3, 5, 10],
    'min_child_weight': [1, 3, 5],
}
if best_features == "All Features":
    xt, xv, yt, yv = x_1_train, x_1_val, y_1_train, y_1_val
elif best_features=="Removed Features":
    xt, xv, yt, yv = x_train, x_val, y_train, y_val
elif best_features=="Feature Engineered":
    xt, xv, yt, yv = x_fe_train, x_fe_val, y_fe_train, y_fe_val
elif best_features=="Feature Engineered with Correlation Matrix":
    xt, xv, yt, yv = x_fe_corr_train, x_fe_corr_val, y_fe_corr_train, y_fe_corr_val
else:
    xt,xv,yt,yv= x_corr_train,x_corr_val,y_corr_train,y_corr_val

search = RandomizedSearchCV(
    xgb.XGBClassifier(eval_metric='logloss', random_state=42),
    param_dist, n_iter=40, scoring='accuracy', cv=5,
    n_jobs=-1, random_state=42, verbose=1)
search.fit(xt, yt)
best = search.best_estimator_
pred = best.predict(xv)
best_proba = best.predict_proba(xv)[:, 1]
print("Best params:", search.best_params_)
print(f"Tuned XGBoost accuracy: {accuracy_score(yv, pred):.5f}, F1: {f1_score(yv, pred):.5f}, "
      f"roc-auc: {roc_auc_score(yv, best_proba):.5f}")
print(f"Untuned XGBoost accuracy: {results_df.loc['XGBoost', best_features]:.5f}, "
      f"roc-auc: {auc_df.loc['XGBoost', best_features]:.5f}")

# inspired from anthropics claude opus5.5
# ===== Final evaluation on the test set =====
full_train = {
    "Removed Features":   (x, y, test_data_1),
    "All Features":       (x_1, y_1, test_data),
    "Correlation matrix": (x_corr, y_corr, test_data_corr),
    "Feature Engineered": (x_fe, y_fe, test_data_fe),
    "Feature Engineered with Correlation Matrix": (x_fe_corr, y_fe_corr, test_data_fe_corr),
}
X_full, y_full, test_df = full_train[best_features]

# retrain the tuned model on ALL training rows (train + validation)
final_model = xgb.XGBClassifier(eval_metric='logloss', random_state=42, **search.best_params_)
final_model.fit(X_full, y_full)

# same columns, same order as training
X_test = test_df.drop(columns=['id', target], errors='ignore')[X_full.columns]

test_pred = final_model.predict(X_test)
test_proba = final_model.predict_proba(X_test)[:, 1]

if target in test_df.columns:
    y_test = test_df[target]
    print(f"\n=== TEST SET ({best_features}) ===")
    print(f"Accuracy: {accuracy_score(y_test, test_pred):.5f}")
    print(f"F1:       {f1_score(y_test, test_pred):.5f}")
    print(f"ROC-AUC:  {roc_auc_score(y_test, test_proba):.5f}")
else:
    print("\nTest file has no 'smoking' column, saving predictions instead.")
    pd.DataFrame({'id': test_df['id'], 'smoking': test_proba}).to_csv("predictions.csv", index=False)
    print("Saved to predictions.csv")
final_model.save_model("tuned_xgboost.json")
print("Model saved to tuned_xgboost.json")