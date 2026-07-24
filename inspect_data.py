import csv
import glob
import os
import sys

def inspect_metadata():
    csv_path = "/home/robertom/Programs/AntiGravitySw/Madrid/SensorDatasets/ubicacion_trafico.csv"
    print("=== Metadata columns ===")
    
    with open(csv_path, mode='r', encoding='latin1') as f:
        # Detect delimiter or just check the first line
        first_line = f.readline()
        print("First line:", repr(first_line))
        f.seek(0)
        
        reader = csv.reader(f, delimiter=';')
        header = next(reader)
        print("Header fields:", header)
        
        rows = [next(reader) for _ in range(5)]
        print("First 5 rows:")
        for r in rows:
            print(r)
            
def inspect_shards():
    shards_dir = "/home/robertom/Programs/AntiGravitySw/Madrid/SensorDatasets/shards"
    shard_files = sorted(glob.glob(os.path.join(shards_dir, "*.csv")))
    print(f"\nFound {len(shard_files)} shard files.")
    
    for filepath in shard_files[:5]:
        filename = os.path.basename(filepath)
        print(f"\n=== Shard: {filename} ===")
        with open(filepath, mode='r', encoding='utf-8') as f:
            reader = csv.reader(f, delimiter=';')
            try:
                header = next(reader)
                print("Header:", header)
                
                # Analyze a few rows and check column counts
                row_count = 0
                error_idx = header.index('error') if 'error' in header else -1
                error_counts = {}
                missing_values = {col: 0 for col in header}
                
                for row in reader:
                    row_count += 1
                    if len(row) != len(header):
                        print(f"Row {row_count} has length {len(row)} instead of {len(header)}!")
                    for i, val in enumerate(row):
                        col_name = header[i]
                        # Check for empty values
                        if val == '' or val.upper() == 'NULL' or val.upper() == 'NaN':
                            missing_values[col_name] += 1
                    if error_idx != -1:
                        err_val = row[error_idx] if error_idx < len(row) else None
                        error_counts[err_val] = error_counts.get(err_val, 0) + 1
                        
                print(f"Total rows: {row_count}")
                print("Missing values per column:", missing_values)
                print("Error value counts:", error_counts)
            except Exception as e:
                print(f"Error reading {filename}: {e}")

if __name__ == "__main__":
    inspect_metadata()
    inspect_shards()
