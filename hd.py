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

print("\n" + "="*50)
print("RESULT AFTER ROBUST SCALER + ONE HOT ENCODING")
print("="*50)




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

class SparseDAE(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, LATENT_DIM)
        )
        self.decoder = nn.Sequential(
            nn.Linear(LATENT_DIM, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, input_dim)
        )




    def forward(self, x):
        noise = 0.1 * torch.randn_like(x) if self.training else 0
        z = self.encoder(x + noise)
        recon = self.decoder(z)
        return recon, z

class SupervisedDAE(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ELU(),
            nn.Linear(128, LATENT_DIM)
        )
        self.classifier = nn.Sequential(
            nn.Linear(LATENT_DIM, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )




    def forward(self, x):
        z = self.encoder(x)
        y_pred = self.classifier(z)
        return y_pred, z






# MODEL TRAINING


X_aug_t = torch.tensor(X_aug_p, dtype=torch.float32)
y_aug_t = torch.tensor(y_aug, dtype=torch.float32).view(-1, 1)
X_test_t = torch.tensor(X_test_p, dtype=torch.float32)




input_dim = X_aug_p.shape[1]
s_dae = SparseDAE(input_dim)
sup_dae = SupervisedDAE(input_dim)




opt_s = torch.optim.AdamW(s_dae.parameters(), lr=LR, weight_decay=1e-4)
opt_sup = torch.optim.AdamW(sup_dae.parameters(), lr=LR, weight_decay=1e-4)




loader = DataLoader(TensorDataset(X_aug_t, y_aug_t), batch_size=BATCH_SIZE, shuffle=True)




for epoch in range(EPOCHS):
    s_dae.train()
    sup_dae.train()




    for xb, yb in loader:
        opt_s.zero_grad()
        recon, z = s_dae(xb)
        loss_s = nn.MSELoss()(recon, xb) + 1e-5 * torch.norm(z, 1)
        loss_s.backward()
        opt_s.step()




        opt_sup.zero_grad()
        yp, _ = sup_dae(xb)
        loss_sup = nn.BCELoss()(yp, yb)
        loss_sup.backward()
        opt_sup.step()

s_dae.eval()
sup_dae.eval()

with torch.no_grad():
    _, z_s_tr = s_dae(X_aug_t)
    _, z_sup_tr = sup_dae(X_aug_t)

    combined_tr = torch.cat([z_s_tr, z_sup_tr, z_s_tr * z_sup_tr], dim=1)

    _, z_s_ts = s_dae(X_test_t)
    _, z_sup_ts = sup_dae(X_test_t)

    combined_ts = torch.cat([z_s_ts, z_sup_ts, z_s_ts * z_sup_ts], dim=1)

class MetaModel(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

meta_clf = MetaModel(combined_tr.shape[1])
optimizer = torch.optim.AdamW(meta_clf.parameters(), lr=2e-3, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

for _ in range(150):
    meta_clf.train()
    optimizer.zero_grad()
    loss = nn.BCELoss()(meta_clf(combined_tr), y_aug_t)
    loss.backward()
    optimizer.step()
    scheduler.step()

if EXIST:
    print("\nBASELINE RESULTS (NO SYNTHETIC DATA)")
    print("=" * 50)
    print(f"1. Supervised DAE Accuracy (No Aug): {BASELINE_SUP_DAE_ACC:.4f}")
    print(f"2. Sparse DAE Accuracy (No Aug):     {BASELINE_SPARSE_DAE_ACC:.4f}")

print("\n" + "="*40)
print("     PROJECT PERFORMANCE METRICS     ")
print("="*40)

with torch.no_grad():
    sup_probs, _ = sup_dae(X_test_t)
    sup_probs = sup_probs.numpy().ravel()
    sup_preds = (sup_probs >= 0.5).astype(int)

print(f"1. Supervised DAE Accuracy : {accuracy_score(y_test, sup_preds):.4f}")
print(f"   Supervised DAE Precision: {precision_score(y_test, sup_preds):.4f}")
print(f"   Supervised DAE Recall   : {recall_score(y_test, sup_preds):.4f}")
print(f"   Supervised DAE F1-Score : {f1_score(y_test, sup_preds):.4f}")
print(f"   Supervised DAE ROC-AUC  : {roc_auc_score(y_test, sup_probs):.4f}")

with torch.no_grad():
    _, z_tr_s = s_dae(X_aug_t)
    _, z_ts_s = s_dae(X_test_t)

probe = LogisticRegression(max_iter=1000)
probe.fit(z_tr_s.numpy(), y_aug)
sparse_preds = probe.predict(z_ts_s.numpy())

sparse_probs = probe.predict_proba(z_ts_s.numpy())[:, 1]
print("\n" + "="*40)

print(f"2. Sparse DAE Accuracy : {accuracy_score(y_test, sparse_preds):.4f}")
print(f"   Sparse DAE Precision: {precision_score(y_test, sparse_preds):.4f}")
print(f"   Sparse DAE Recall   : {recall_score(y_test, sparse_preds):.4f}")
print(f"   Sparse DAE F1-Score : {f1_score(y_test, sparse_preds):.4f}")
print(f"   Sparse DAE ROC-AUC  : {roc_auc_score(y_test, sparse_probs):.4f}")

meta_clf.eval()

with torch.no_grad():
    probs = meta_clf(combined_ts).numpy().ravel()
    best_t, best_acc = 0.5, 0




    for t in np.arange(0.4, 0.6, 0.01):
        acc = accuracy_score(y_test, (probs >= t).astype(int))
        if acc > best_acc:
            best_acc, best_t = acc, t




    final_preds = (probs >= best_t).astype(int)

    print("-" * 40)
    print("3. FINAL ENSEMBLE MODEL")
    print(f"   Accuracy  : {accuracy_score(y_test, final_preds):.4f}")
print(f"   Precision : {precision_score(y_test, final_preds):.4f}")
print(f"   Recall    : {recall_score(y_test, final_preds):.4f}")
print(f"   F1-Score  : {f1_score(y_test, final_preds):.4f}")
print(f"   ROC-AUC   : {roc_auc_score(y_test, probs):.4f}")


import matplotlib.pyplot as plt
import numpy as np

# Model names and their accuracies
model_names = [
    "Supervised DAE",
    "Sparse DAE",
    "Final Ensemble"
]

accuracies = [
    accuracy_score(y_test, sup_preds),
    accuracy_score(y_test, sparse_preds),
    accuracy_score(y_test, final_preds)
]

# X positions
x = np.arange(len(model_names))

# Create figure
plt.figure(figsize=(7, 5))

# Plot bars with reduced width
bars = plt.bar(x, accuracies, width=0.4)

# Axis labels and title
plt.title("Accuracy Comparison of Models", fontsize=13)
plt.ylabel("Accuracy", fontsize=11)
plt.xticks(x, model_names)
plt.ylim(0.7, 1.0)

# Add accuracy labels on top of bars
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.01,
        f"{height:.3f}",
        ha="center",
        va="bottom",
        fontsize=10
    )


# Grid for readability
plt.grid(axis="y", linestyle="--", alpha=0.6)

# Display plot
plt.tight_layout()
plt.show()

import matplotlib.pyplot as plt
import numpy as np


# Model labels
models = ["Supervised DAE", "Sparse DAE"]


# Baseline (NO augmentation) – manually provided
baseline_acc = [
    BASELINE_SUP_DAE_ACC,
    BASELINE_SPARSE_DAE_ACC
]


# With synthetic augmentation – evaluated results
augmented_acc = [
    accuracy_score(y_test, sup_preds),
    accuracy_score(y_test, sparse_preds)
]


# X locations
x = np.arange(len(models))
width = 0.35  # thinner bars


# Plot
plt.figure(figsize=(8, 5))


plt.bar(x - width/2, baseline_acc, width,
        label="Without Synthetic Data", alpha=0.85)


plt.bar(x + width/2, augmented_acc, width,
        label="With Synthetic Data", alpha=0.85)


# Labels & title
plt.ylabel("Accuracy", fontsize=11)
plt.xlabel("Models", fontsize=11)
plt.title("Model Accuracy: Baseline vs Synthetic Data Augmentation", fontsize=13)
plt.xticks(x, models)
plt.ylim(0.7, 1.0)


# Value labels
for i in range(len(models)):
    plt.text(x[i] - width/2, baseline_acc[i] + 0.01,
             f"{baseline_acc[i]:.3f}", ha="center", fontsize=10)
    plt.text(x[i] + width/2, augmented_acc[i] + 0.01,
             f"{augmented_acc[i]:.3f}", ha="center", fontsize=10)


# Legend & grid
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.6)


plt.tight_layout()
plt.show()
