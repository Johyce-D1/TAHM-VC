import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
from tahm_pipeline_v2 import TAHM, preprocess_sequential, get_seniority, is_top_company
import json
from datetime import datetime, timedelta

# Settings
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def generate_private_predictions():
    print("--- Generating Private Predictions ---")
    
    # 1. Load Public Data for Training
    exp_pub = pd.read_csv("data/experiences.csv")
    labels_pub = pd.read_csv("data/labels.csv")
    
    # 2. Train Models on 100% of Public Data
    print("Training final models on 100% public data...")
    
    # LGBM
    def get_lgbm_feats(exp_df):
        feats = []
        print(f"Calculating LGBM features for {len(exp_df)} rows...")
        for fid, group in exp_df.groupby("founder_id"):
            group = group.sort_values("start_date")
            durations = (pd.to_datetime(group["end_date"]) - pd.to_datetime(group["start_date"])).dt.days / 365.0
            feats.append({
                "founder_id": fid,
                "num_roles": len(group),
                "career_length": durations.sum(),
                "num_top": group["company"].apply(is_top_company).sum()
            })
        return pd.DataFrame(feats)

    df_pub = get_lgbm_feats(exp_pub).merge(labels_pub, on="founder_id")
    X_pub_l = df_pub.drop(columns=["founder_id", "success"])
    y_pub_l = df_pub["success"]
    print("Fitting LightGBM...")
    lgbm = lgb.LGBMClassifier(n_estimators=100, scale_pos_weight=5, verbosity=-1)
    lgbm.fit(X_pub_l, y_pub_l)
    print("LightGBM ready.")
    
    # TAHM
    print("Preprocessing TAHM features...")
    X_pub_t, y_pub_t = preprocess_sequential(exp_pub, labels_pub)
    print(f"TAHM features shape: {X_pub_t.shape}")
    # Handle NaNs
    if np.isnan(X_pub_t).any():
        print("Warning: NaNs found in TAHM features. Filling with 0.")
        X_pub_t = np.nan_to_num(X_pub_t)
        
    print("Scaling TAHM features...")
    scaler = StandardScaler()
    X_pub_t = scaler.fit_transform(X_pub_t.reshape(-1, 5)).reshape(X_pub_t.shape)
    
    model = TAHM(5, 64).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.BCELoss()
    model.train()
    for epoch in range(30): # More epochs for final model
        optimizer.zero_grad()
        outputs, _ = model(torch.tensor(X_pub_t).to(DEVICE))
        loss = criterion(outputs, torch.tensor(y_pub_t).unsqueeze(1).to(DEVICE))
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/30 Loss: {loss.item():.4f}")
    print("TAHM ready.")
    
    # 3. Load and Prepare Private Data
    print("Preparing private data for inference...")
    df_priv = pd.read_csv("data/vcbench_final_private.csv")
    
    print(f"Private data loaded: {len(df_priv)} rows")
    
    # We need to transform private JSON to sequential format
    # Using a similar logic to prepare_data.py but without labels
    duration_map = {"<2": 1.0, "2-3": 2.5, "4-5": 4.5, "6-9": 7.5, ">9": 10.0}
    priv_exp_list = []
    print("Flattening private jobs...")
    for idx, row in df_priv.iterrows():
        fid = row["founder_uuid"]
        try:
            jobs = json.loads(row["jobs_json"])
        except: continue
        curr = datetime(2024, 1, 1)
        for job in jobs:
            dur = duration_map.get(job.get("duration"), 2.0)
            end = curr
            start = end - timedelta(days=int(dur * 365))
            priv_exp_list.append({
                "founder_id": fid, "role": job.get("role", "Engineer"),
                "company": "Private_Co", "start_date": start.strftime("%Y-%m-%d"),
                "end_date": end.strftime("%Y-%m-%d"), "industry": job.get("industry", "Unknown")
            })
            curr = start - timedelta(days=30)
    
    exp_priv = pd.DataFrame(priv_exp_list)
    print(f"Flattened private experiences: {len(exp_priv)} rows")
    # Dummy labels for the preprocess function
    labels_dummy = pd.DataFrame({"founder_id": df_priv["founder_uuid"], "success": 0})
    
    print("Preprocessing sequential features for private data...")
    X_priv_t, _ = preprocess_sequential(exp_priv, labels_dummy)
    print("Sequential features ready.")
    X_priv_t = scaler.transform(X_priv_t.reshape(-1, 5)).reshape(X_priv_t.shape)
    
    # 4. Generate Predictions
    print("Generating predictions...")
    model.eval()
    with torch.no_grad():
        tahm_probs, _ = model(torch.tensor(X_priv_t).to(DEVICE))
        tahm_probs = tahm_probs.cpu().numpy().flatten()
    
    # LGBM Predictions
    df_priv_l = get_lgbm_feats(exp_priv)
    # Ensure columns match
    lgbm_probs = lgbm.predict_proba(df_priv_l.drop(columns=["founder_id"]))[:, 1]
    
    # 5. Save Results
    print("Aligning predictions with original founders...")
    tahm_map = dict(zip(df_priv["founder_uuid"].unique(), [0.0]*len(df_priv))) # Initialize
    # Actually, we need to map the IDs that WERE processed
    # For TAHM, the IDs are the ones in exp_priv grouped by founder_id
    processed_ids = exp_priv["founder_id"].unique()
    for i, fid in enumerate(processed_ids):
        if i < len(tahm_probs):
            tahm_map[fid] = float(tahm_probs[i])
            
    lgbm_map = dict(zip(df_priv["founder_uuid"].unique(), [0.0]*len(df_priv)))
    # For LGBM, we can get the IDs from df_priv_l
    for i, row in df_priv_l.iterrows():
        lgbm_map[row["founder_id"]] = float(lgbm_probs[i])
        
    results = pd.DataFrame({
        "founder_uuid": df_priv["founder_uuid"],
        "tahm_success_prob": df_priv["founder_uuid"].map(tahm_map),
        "lgbm_success_prob": df_priv["founder_uuid"].map(lgbm_map)
    })
    
    results.to_csv("data/private_predictions.csv", index=False)
    print("Predictions saved to data/private_predictions.csv")

if __name__ == "__main__":
    generate_private_predictions()
