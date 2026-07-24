import csv
import glob
import os

def check_linkage():
    csv_path = "/home/robertom/Programs/AntiGravitySw/Madrid/SensorDatasets/ubicacion_trafico.csv"
    shards_dir = "/home/robertom/Programs/AntiGravitySw/Madrid/SensorDatasets/shards"
    
    shard_files = glob.glob(os.path.join(shards_dir, "*.csv"))
    shard_ids = {os.path.splitext(os.path.basename(f))[0] for f in shard_files}
    
    metadata_ids = set()
    coord_errors = 0
    missing_coords = 0
    
    with open(csv_path, mode='r', encoding='latin1') as f:
        reader = csv.reader(f, delimiter=';')
        header = next(reader)
        
        id_idx = header.index('id')
        lon_idx = header.index('longitud') if 'longitud' in header else -1
        lat_idx = header.index('latitud') if 'latitud' in header else -1
        
        for row in reader:
            if len(row) == 0:
                continue
            sid = row[id_idx]
            metadata_ids.add(sid)
            
            # Check coordinates
            if lon_idx != -1 and lat_idx != -1:
                lon = row[lon_idx]
                lat = row[lat_idx]
                if not lon or not lat:
                    missing_coords += 1
                else:
                    try:
                        float(lon)
                        float(lat)
                    except ValueError:
                        coord_errors += 1
                        
    print(f"Total IDs in metadata: {len(metadata_ids)}")
    print(f"Total IDs in shards: {len(shard_ids)}")
    
    shards_not_in_metadata = shard_ids - metadata_ids
    metadata_not_in_shards = metadata_ids - shard_ids
    
    print(f"Shards NOT in metadata: {len(shards_not_in_metadata)}")
    print(f"Metadata IDs NOT in shards: {len(metadata_not_in_shards)}")
    
    print(f"Missing coordinates count: {missing_coords}")
    print(f"Coordinate float parsing error count: {coord_errors}")
    
    if shards_not_in_metadata:
        print("Examples of shards NOT in metadata:", list(shards_not_in_metadata)[:10])
    if metadata_not_in_shards:
        print("Examples of metadata IDs NOT in shards:", list(metadata_not_in_shards)[:10])

if __name__ == "__main__":
    check_linkage()
