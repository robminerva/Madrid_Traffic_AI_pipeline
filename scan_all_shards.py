import csv
import glob
import os

def scan():
    shards_dir = "/home/robertom/Programs/AntiGravitySw/Madrid/SensorDatasets/shards"
    shard_files = sorted(glob.glob(os.path.join(shards_dir, "*.csv")))
    
    unique_errors = set()
    null_counts = {}
    total_files = len(shard_files)
    small_files = []
    
    print(f"Scanning {total_files} files...")
    
    for i, filepath in enumerate(shard_files):
        filename = os.path.basename(filepath)
        size = os.path.getsize(filepath)
        if size < 500:
            small_files.append((filename, size))
            
        # We only scan every 50th file in full detail, or scan them to find unique errors
        # Actually, let's open and read a few lines or read the whole file if we can do it fast.
        # But wait, let's do a fast scan of all files to collect errors and nulls.
        try:
            with open(filepath, mode='r', encoding='utf-8') as f:
                reader = csv.reader(f, delimiter=';')
                header = next(reader)
                
                # Check headers
                for col in header:
                    if col not in null_counts:
                        null_counts[col] = 0
                        
                error_idx = header.index('error') if 'error' in header else -1
                
                for row in reader:
                    if len(row) == 0:
                        continue
                    if error_idx != -1 and error_idx < len(row):
                        unique_errors.add(row[error_idx])
                    for j, val in enumerate(row):
                        if j < len(header):
                            col_name = header[j]
                            if val == '' or val.lower() == 'null' or val.upper() == 'NAN':
                                null_counts[col_name] += 1
        except Exception as e:
            print(f"Error reading {filename}: {e}")
            
        if (i+1) % 1000 == 0:
            print(f"Processed {i+1}/{total_files} files...")
            
    print("\n=== Scan Results ===")
    print("Unique errors found in 'error' column:", unique_errors)
    print("Total missing values per column:", null_counts)
    print(f"Number of small files (<500 bytes): {len(small_files)}")
    print("Examples of small files:")
    for f, s in small_files[:10]:
        print(f"  {f}: {s} bytes")

if __name__ == "__main__":
    scan()
