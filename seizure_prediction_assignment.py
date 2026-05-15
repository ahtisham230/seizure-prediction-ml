#!/usr/bin/env python
# coding: utf-8

"""
SEIZURE PREDICTION MAJOR ASSIGNMENT
Professional Machine Learning Project
"""

import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    learning_curve
)

from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler
)

from sklearn.decomposition import PCA

from sklearn.feature_selection import SelectKBest, chi2

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    average_precision_score,
    precision_score,
    recall_score
)

from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

warnings.filterwarnings('ignore')

# ============================================================
# DATASET LOADING
# ============================================================

DATA_PATH = 'data.csv'

df = pd.read_csv(DATA_PATH)

print("Dataset Shape:", df.shape)

# ============================================================
# DATA CLEANING
# ============================================================

df['y'] = df['y'].apply(lambda x: 1 if x == 1 else 0)

X = df.drop('y', axis=1)

if 'Unnamed' in X.columns[0]:
    X = X.iloc[:, 1:]

y = df['y']

# ============================================================
# EDA
# ============================================================

print(y.value_counts())

plt.figure(figsize=(6,4))
y.value_counts().plot(kind='bar')
plt.title('Class Distribution')
plt.show()

# ============================================================
# TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================================================
# PIPELINE A
# ============================================================

scaler_A = StandardScaler()

X_train_A = scaler_A.fit_transform(X_train)
X_test_A = scaler_A.transform(X_test)

X_train_A = np.clip(X_train_A, -3, 3)
X_test_A = np.clip(X_test_A, -3, 3)

selector = SelectKBest(score_func=chi2, k=50)

X_train_A = selector.fit_transform(np.abs(X_train_A), y_train)
X_test_A = selector.transform(np.abs(X_test_A))

# ============================================================
# PIPELINE B
# ============================================================

scaler_B = MinMaxScaler()

X_train_B = scaler_B.fit_transform(X_train)
X_test_B = scaler_B.transform(X_test)

pca = PCA(n_components=50)

X_train_B = pca.fit_transform(X_train_B)
X_test_B = pca.transform(X_test_B)

# ============================================================
# BASELINE MODEL
# ============================================================

baseline_model = LogisticRegression(max_iter=2000)

baseline_model.fit(X_train_A, y_train)

y_pred = baseline_model.predict(X_test_A)
y_prob = baseline_model.predict_proba(X_test_A)[:,1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("PR-AUC:", average_precision_score(y_test, y_prob))

# ============================================================
# REGULARIZATION STUDY
# ============================================================

models = {
    'L1': LogisticRegression(
        penalty='l1',
        solver='saga',
        max_iter=5000
    ),

    'L2': LogisticRegression(
        penalty='l2',
        solver='lbfgs',
        max_iter=5000
    ),

    'ElasticNet': LogisticRegression(
        penalty='elasticnet',
        solver='saga',
        l1_ratio=0.5,
        max_iter=5000
    )
}

for name, model in models.items():

    model.fit(X_train_A, y_train)

    pred = model.predict(X_test_A)
    prob = model.predict_proba(X_test_A)[:,1]

    print("\\n", name)
    print("Accuracy:", accuracy_score(y_test, pred))
    print("F1:", f1_score(y_test, pred))
    print("PR-AUC:", average_precision_score(y_test, prob))

# ============================================================
# SMOTE
# ============================================================

smote = SMOTE(random_state=42)

X_smote, y_smote = smote.fit_resample(X_train_A, y_train)

smote_model = LogisticRegression(max_iter=5000)

smote_model.fit(X_smote, y_smote)

pred_smote = smote_model.predict(X_test_A)

print("\\nSMOTE F1 Score:", f1_score(y_test, pred_smote))

# ============================================================
# LEARNING CURVE
# ============================================================

train_sizes, train_scores, val_scores = learning_curve(
    LogisticRegression(max_iter=2000),
    X_train_A,
    y_train,
    cv=5,
    scoring='accuracy',
    train_sizes=np.linspace(0.1,1.0,10)
)

train_mean = np.mean(train_scores, axis=1)
val_mean = np.mean(val_scores, axis=1)

plt.figure(figsize=(8,5))
plt.plot(train_sizes, train_mean, label='Training Accuracy')
plt.plot(train_sizes, val_mean, label='Validation Accuracy')
plt.title('Learning Curve')
plt.xlabel('Training Samples')
plt.ylabel('Accuracy')
plt.legend()
plt.grid()
plt.show()

print("\\nProject Completed Successfully")
