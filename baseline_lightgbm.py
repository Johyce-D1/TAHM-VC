import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score
import lightgbm as lgb
import matplotlib.pyplot as plt

# =========================
# 1. LOAD DATA
# =========================
print("Loading data...")
exp = pd.read_csv("data/experiences.csv")
labels = pd.read_csv("data/labels.csv")

# Convert dates
exp["start_date"] = pd.to_datetime(exp["start_date"])
exp["end_date"] = pd.to_datetime(exp["end_date"])

# Fill missing end_date with today
exp["end_date"] = exp["end_date"].fillna(pd.Timestamp.today())

# =========================
# 2. HELPER MAPPINGS
# =========================

seniority_map = {
    "intern": 1, "junior": 2, "engineer": 3, "senior": 4, "lead": 5,
    "manager": 6, "director": 7, "vp": 8, "chief": 9, "cto": 9, "ceo": 9
}

def get_seniority(role):
    role = str(role).lower()
    for k in seniority_map:
        if k in role:
            return seniority_map[k]
    return 3  # default mid-level

TOP_COMPANIES = ["google", "meta", "apple", "amazon", "microsoft"]
TOP_SCHOOLS = ["stanford", "mit", "harvard"]

def is_top_company(company):
    return any(c in str(company).lower() for c in TOP_COMPANIES)

# =========================
# 3. FEATURE ENGINEERING
# =========================

def build_features(df):
    features = []
    print("Building features...")
    for fid, group in df.groupby("founder_id"):
        group = group.sort_values("start_date")

        durations = (group["end_date"] - group["start_date"]).dt.days / 365

        num_roles = len(group)
        career_length = durations.sum()
        avg_tenure = durations.mean()

        # Seniority
        seniority = group["role"].apply(get_seniority).values
        seniority_slope = seniority[-1] - seniority[0] if len(seniority) > 1 else 0
        num_promotions = np.sum(np.diff(seniority) > 0) if len(seniority) > 1 else 0

        # Prestige
        num_top_companies = group["company"].apply(is_top_company).sum()

        # Mobility
        num_industries = group["industry"].nunique()
        num_locations = group["location"].nunique()

        # Transitions
        bigtech_to_startup = 0
        for i in range(len(group)-1):
            c1 = str(group.iloc[i]["company"]).lower()
            c2 = str(group.iloc[i+1]["company"]).lower()
            if is_top_company(c1) and not is_top_company(c2):
                bigtech_to_startup = 1

        features.append({
            "founder_id": fid,
            "num_roles": num_roles,
            "career_length": career_length,
            "avg_tenure": avg_tenure,
            "seniority_slope": seniority_slope,
            "num_promotions": num_promotions,
            "num_top_companies": num_top_companies,
            "num_industries": num_industries,
            "num_locations": num_locations,
            "bigtech_to_startup": bigtech_to_startup
        })

    return pd.DataFrame(features)

features = build_features(exp)
data = features.merge(labels, on="founder_id")

# =========================
# 4. TRAIN / TEST SPLIT
# =========================

X = data.drop(columns=["founder_id", "success"])
y = data["success"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 5. MODEL (LightGBM)
# =========================

print("Training LightGBM model...")
model = lgb.LGBMClassifier(
    objective="binary",
    n_estimators=200,
    learning_rate=0.05,
    scale_pos_weight=(len(y_train) - sum(y_train)) / (sum(y_train) if sum(y_train) > 0 else 1),
    verbosity=-1
)

model.fit(X_train, y_train)

# =========================
# 6. EVALUATION (Top-K)
# =========================

y_pred = model.predict_proba(X_test)[:, 1]

# Top 5%
k = max(1, int(0.05 * len(y_pred)))
top_k_idx = np.argsort(y_pred)[-k:]

precision_at_k = y_test.iloc[top_k_idx].mean()

print(f"\nBaseline Precision@Top5%: {precision_at_k:.3f}")

# =========================
# 7. FEATURE IMPORTANCE
# =========================

lgb.plot_importance(model, max_num_features=10)
plt.savefig("feature_importance.png")
print("Feature importance plot saved as feature_importance.png")
