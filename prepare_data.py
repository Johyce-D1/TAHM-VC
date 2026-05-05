import pandas as pd
import json
from datetime import datetime, timedelta

def prepare_data(input_file):
    df = pd.read_csv(input_file)
    
    experiences = []
    labels = []
    
    duration_map = {
        "<2": 1.0,
        "2-3": 2.5,
        "4-5": 4.5,
        "6-9": 7.5,
        ">9": 10.0
    }
    
    for idx, row in df.iterrows():
        fid = row["founder_uuid"]
        success = row["success"]
        
        # Labels
        labels.append({"founder_id": fid, "success": success})
        
        # Jobs
        try:
            jobs = json.loads(row["jobs_json"])
        except:
            continue
            
        current_date = datetime(2024, 1, 1)
        
        # Sort jobs if possible, but they seem to be in order or we assume reverse order (latest first)?
        # Looking at the sample, it's not clear. Let's assume they are in reverse chronological order (latest first)
        # and we subtract durations to get start dates.
        
        for job in jobs:
            duration_str = job.get("duration")
            duration_years = duration_map.get(duration_str, 2.0)
            
            end_date = current_date
            start_date = end_date - timedelta(days=int(duration_years * 365))
            
            experiences.append({
                "founder_id": fid,
                "role": job.get("role", "Engineer"),
                "company": "Company_" + str(hash(job.get("company_size", "")) % 1000), # placeholder
                "start_date": start_date.strftime("%Y-%m-%d"),
                "end_date": end_date.strftime("%Y-%m-%d"),
                "industry": job.get("industry", "Unknown"),
                "location": "Global" # placeholder
            })
            
            # Move current_date back for the next (previous) job
            current_date = start_date - timedelta(days=30) # 1 month gap
            
    exp_df = pd.DataFrame(experiences)
    labels_df = pd.DataFrame(labels)
    
    exp_df.to_csv("data/experiences.csv", index=False)
    labels_df.to_csv("data/labels.csv", index=False)
    print(f"Generated data/experiences.csv ({len(exp_df)} rows) and data/labels.csv ({len(labels_df)} rows)")

if __name__ == "__main__":
    prepare_data("data/vcbench_final_public.csv")
