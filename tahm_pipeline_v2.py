import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# =========================
# 1. SETTINGS & DEVICE
# =========================
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# 2. ADVANCED FEATURE ENGINEERING
# =========================

seniority_map = {
    "intern": 1, "junior": 2, "engineer": 3, "senior": 4, "lead": 5,
    "manager": 6, "director": 7, "vp": 8, "chief": 9, "cto": 9, "ceo": 9
}

def get_seniority(role):
    role = str(role).lower()
    for k in seniority_map:
        if k in role: return seniority_map[k]
    return 3

def is_top_company(company):
    TOP = ["google", "meta", "apple", "amazon", "microsoft"]
    return 1 if any(c in str(company).lower() for c in TOP) else 0

def preprocess_sequential(exp_df, labels_df, max_len=8):
    exp_df = exp_df.copy()
    exp_df["start_date"] = pd.to_datetime(exp_df["start_date"])
    exp_df["end_date"] = pd.to_datetime(exp_df["end_date"])
    exp_df["duration"] = (exp_df["end_date"] - exp_df["start_date"]).dt.days / 365.0
    exp_df["seniority"] = exp_df["role"].apply(get_seniority)
    exp_df["prestige"] = exp_df["company"].apply(is_top_company)
    
    # Sort
    exp_df = exp_df.sort_values(["founder_id", "start_date"])
    
    sequences = []
    targets = []
    
    for fid, group in exp_df.groupby("founder_id"):
        # Enrich features per job
        # 1. Seniority, 2. Duration, 3. Prestige, 4. Cumulative Promotions, 5. Seniority Gain
        feats = []
        cum_promotions = 0
        prev_seniority = None
        
        for i, row in group.iterrows():
            if prev_seniority is not None and row["seniority"] > prev_seniority:
                cum_promotions += 1
            
            seniority_gain = row["seniority"] - group.iloc[0]["seniority"]
            
            feats.append([
                row["seniority"],
                row["duration"],
                row["prestige"],
                cum_promotions,
                seniority_gain
            ])
            prev_seniority = row["seniority"]
            
        # Pad/Truncate
        if len(feats) > max_len:
            feats = feats[-max_len:]
        else:
            feats = [[0] * 5] * (max_len - len(feats)) + feats
            
        sequences.append(feats)
        
        target = labels_df[labels_df["founder_id"] == fid]["success"].values
        targets.append(target[0] if len(target) > 0 else 0)
            
    return np.array(sequences, dtype=np.float32), np.array(targets, dtype=np.float32)

# =========================
# 3. MODEL (TAHM v2)
# =========================

class SelfAttention(nn.Module):
    def __init__(self, hidden_dim):
        super(SelfAttention, self).__init__()
        self.projection = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1))

    def forward(self, x):
        energy = self.projection(x)
        weights = torch.softmax(energy, dim=1)
        return (x * weights).sum(dim=1), weights

class TAHM(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(TAHM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        self.attention = SelfAttention(hidden_dim * 2)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_out, weights = self.attention(lstm_out)
        return self.classifier(attn_out), weights

# =========================
# 4. TRAINING PIPELINE
# =========================

def train_tahm():
    exp = pd.read_csv("data/experiences.csv")
    labels = pd.read_csv("data/labels.csv")
    X, y = preprocess_sequential(exp, labels)
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    fold_results = []
    
    print("Training Research-Grade TAHM Pipeline...")
    
    for fold, (t_idx, v_idx) in enumerate(skf.split(X, y)):
        X_t, X_v = X[t_idx], X[v_idx]
        y_t, y_v = y[t_idx], y[v_idx]
        
        # Scale
        scaler = StandardScaler()
        X_t = scaler.fit_transform(X_t.reshape(-1, 5)).reshape(X_t.shape)
        X_v = scaler.transform(X_v.reshape(-1, 5)).reshape(X_v.shape)
        
        # Handle Imbalance
        pos_weight = torch.tensor([(len(y_t) - sum(y_t)) / sum(y_t)]).to(DEVICE)
        
        train_loader = DataLoader(torch.utils.data.TensorDataset(torch.tensor(X_t), torch.tensor(y_t).unsqueeze(1)), batch_size=32, shuffle=True)
        val_loader = DataLoader(torch.utils.data.TensorDataset(torch.tensor(X_v), torch.tensor(y_v).unsqueeze(1)), batch_size=32)
        
        model = TAHM(5, 64).to(DEVICE)
        optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight) # Better stability with pos_weight
        
        # Actual training uses raw logits for BCEWithLogitsLoss, but we need sigmoid for inference
        # Redefining forward to return logits for training
        
        for epoch in range(25):
            model.train()
            for bX, by in train_loader:
                bX, by = bX.to(DEVICE), by.to(DEVICE)
                optimizer.zero_grad()
                # We need a modified forward that doesn't use sigmoid for training
                lstm_out, _ = model.lstm(bX)
                attn_out, _ = model.attention(lstm_out)
                logits = model.classifier[0](attn_out)
                logits = model.classifier[1](logits)
                logits = model.classifier[2](logits)
                logits = model.classifier[3](logits) # Final linear layer
                loss = criterion(logits, by)
                loss.backward()
                optimizer.step()
        
        model.eval()
        probs, targets = [], []
        with torch.no_grad():
            for bX, by in val_loader:
                p, _ = model(bX.to(DEVICE))
                probs.extend(p.cpu().numpy())
                targets.extend(by.numpy())
        
        probs = np.array(probs).flatten()
        targets = np.array(targets).flatten()
        k = max(1, int(0.05 * len(probs)))
        p_at_k = targets[np.argsort(probs)[-k:]].mean()
        fold_results.append(p_at_k)
        print(f"Fold {fold+1} Precision@Top5%: {p_at_k:.3f}")
        
    print(f"\nTAHM Final Mean Precision@Top5%: {np.mean(fold_results):.3f}")

if __name__ == "__main__":
    train_tahm()
