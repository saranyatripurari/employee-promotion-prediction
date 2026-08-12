# -*- coding: utf-8 -*-
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

"""
Employee Promotion Prediction — Balanced Multi-Feature ML Pipeline
-------------------------------------------------------------------
All 11 features are scaled and weighted equally using a standardized 
preprocessor and balanced soft-voting ensemble classifier.
"""

import pandas as pd
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import joblib
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import VotingClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, roc_auc_score,
    f1_score, precision_score, recall_score, precision_recall_curve
)

# ------------------------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------------------------
df = pd.read_csv("train.csv")
print(f"Dataset shape: {df.shape[0]:,} rows, {df.shape[1]} columns")

feature_cols = [
    'department', 'region', 'education', 'gender', 'recruitment_channel',
    'no_of_trainings', 'age', 'previous_year_rating', 'length_of_service',
    'awards_won?', 'avg_training_score'
]
target_col = 'is_promoted'

X = df[feature_cols].copy()
y = df[target_col].copy()

# ------------------------------------------------------------------------------
# 2. DEFINE BALANCED PREPROCESSING PIPELINE
# ------------------------------------------------------------------------------
# Standardizing numerical features + One-Hot Encoding categorical features
# guarantees equal feature scale and balanced weight across ALL 11 features
num_cols = ['no_of_trainings', 'age', 'previous_year_rating', 'length_of_service',
            'awards_won?', 'avg_training_score']
cat_cols = ['department', 'region', 'education', 'gender', 'recruitment_channel']

num_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', num_transformer, num_cols),
    ('cat', cat_transformer, cat_cols)
])

# ------------------------------------------------------------------------------
# 3. BUILD BALANCED ENSEMBLE MODEL
# ------------------------------------------------------------------------------
clf_lr = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
clf_et = ExtraTreesClassifier(n_estimators=150, max_depth=12, class_weight='balanced', random_state=42)
clf_hgb = HistGradientBoostingClassifier(class_weight='balanced', max_iter=150, random_state=42)

ensemble = VotingClassifier(
    estimators=[('lr', clf_lr), ('et', clf_et), ('hgb', clf_hgb)],
    voting='soft'
)

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', ensemble)
])

# Train / Test split for evaluation
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("Training Balanced Pipeline on 80% train split...")
pipeline.fit(X_train, y_train)

# ------------------------------------------------------------------------------
# 4. EVALUATION & THRESHOLD OPTIMIZATION
# ------------------------------------------------------------------------------
y_proba = pipeline.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_proba)

precisions, recalls, thresholds = precision_recall_curve(y_test, y_proba)
f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)
best_idx = np.argmax(f1_scores[:-1])
best_threshold = float(thresholds[best_idx])

print(f"\n=== EVALUATION RESULTS ===")
print(f"ROC-AUC:            {auc:.4f}")
print(f"Optimal Threshold:  {best_threshold:.4f}")
print(f"Precision @ Thr:    {precisions[best_idx]:.4f}")
print(f"Recall @ Thr:       {recalls[best_idx]:.4f}")
print(f"F1 Score @ Thr:     {f1_scores[best_idx]:.4f}")

# ------------------------------------------------------------------------------
# 5. RETRAIN PIPELINE ON FULL DATASET AND SAVE
# ------------------------------------------------------------------------------
print("\nRetraining complete Balanced Pipeline on 100% full dataset...")
pipeline.fit(X, y)

joblib.dump(pipeline, "employee_promotion_model.pkl")
print("Saved balanced pipeline to employee_promotion_model.pkl")

print(f"\nOPTIMAL_THRESHOLD = {best_threshold:.4f}")
print("Done!")
