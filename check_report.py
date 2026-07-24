import json
import glob
import os

def check_report():
    report_path = "/home/robertom/Programs/AntiGravitySw/Madrid/SensorDatasets/quality_report.json"
    with open(report_path, 'r') as f:
        report = json.load(f)
        
    shards_dir = "/home/robertom/Programs/AntiGravitySw/Madrid/SensorDatasets/shards"
    shard_files = glob.glob(os.path.join(shards_dir, "*.csv"))
    shard_ids = {os.path.splitext(os.path.basename(f))[0] for f in shard_files}
    
    print(f"Number of keys in quality_report.json: {len(report)}")
    print(f"Number of CSV shards in shards folder: {len(shard_ids)}")
    
    missing_in_report = shard_ids - set(report.keys())
    print(f"Number of shards missing from report: {len(missing_in_report)}")
    if missing_in_report:
        print("Examples of missing shard IDs:", list(missing_in_report)[:10])
        
    extra_in_report = set(report.keys()) - shard_ids
    print(f"Number of extra keys in report: {len(extra_in_report)}")
    
    # Analyze distribution of missing_pct in quality_report.json
    qualities = {}
    pct_ranges = {"0%": 0, "0-10%": 0, ">10%": 0}
    for sid, info in report.items():
        q = info.get("quality")
        qualities[q] = qualities.get(q, 0) + 1
        
        pct = info.get("missing_pct", 0)
        if pct == 0:
            pct_ranges["0%"] += 1
        elif pct <= 10:
            pct_ranges["0-10%"] += 1
        else:
            pct_ranges[">10%"] += 1
            
    print("\nQuality categories in report:")
    for q, count in qualities.items():
        print(f"  {q}: {count}")
        
    print("\nMissing Pct distribution in report:")
    for r, count in pct_ranges.items():
        print(f"  {r}: {count}")

if __name__ == "__main__":
    check_report()
