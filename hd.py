import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import random

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, confusion_matrix, roc_curve

from sdv.single_table import GaussianCopulaSynthesizer
from sdv.metadata import SingleTableMetadata

SEED = 42
LATENT_DIM = 64
EPOCHS = 150
BATCH_SIZE = 32
LR = 1e-3
EXIST = True
BASELINE_SUP_DAE_ACC = 0.8433
BASELINE_SPARSE_DAE_ACC = 0.8678

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# DATA LOADING & PREPROCESSING
df = pd.read_csv("heart.csv")
X = df.drop("HeartDisease", axis=1)
y = df["HeartDisease"].values

# Stratified split
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, stratify=y, random_state=SEED
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.15, stratify=y_temp, random_state=SEED
)

categorical = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
numerical = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak", "FastingBS"]

preprocessor = ColumnTransformer([
    ("num", RobustScaler(), numerical),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical)
])

X_train_p = preprocessor.fit_transform(X_train)
X_val_p = preprocessor.transform(X_val)
X_test_p = preprocessor.transform(X_test)

ohe_features = preprocessor.named_transformers_['cat'].get_feature_names_out(categorical)
all_features = numerical + list(ohe_features)

print("\n" + "=" * 50)
print("RESULT AFTER ROBUST SCALER + ONE HOT ENCODING")
print("=" * 50)

print("\nExpanded Feature List:")
for i, feature in enumerate(all_features, 1):
    print(f"Feature {i}: {feature}")

print("\nTotal Features After Expansion:", len(all_features))
print("\nSample Preprocessed Data (First 5 Rows):")
print(pd.DataFrame(X_train_p, columns=all_features).head())

# PROBABILISTIC DATA AUGMENTATION
train_df = X_train.copy()
train_df["HeartDisease"] = y_train

metadata = SingleTableMetadata()
metadata.detect_from_dataframe(train_df)

copula = GaussianCopulaSynthesizer(metadata)
copula.fit(train_df)

synthetic_df = copula.sample(num_rows=450)
aug_df = pd.concat([train_df, synthetic_df], ignore_index=True)

X_aug_p = preprocessor.transform(aug_df.drop("HeartDisease", axis=1))
y_aug = aug_df["HeartDisease"].values
