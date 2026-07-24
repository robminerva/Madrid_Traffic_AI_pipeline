import os
import glob
import pandas as pd
import numpy as np
import shutil

IS_HF_SPACE = "SPACE_ID" in os.environ

SHARDS_DIR = "SensorDatasets/shards"
METADATA_PATH = "SensorDatasets/ubicacion_trafico.csv"
CURATED_DIR = "curated_shards"

# Time boundaries
START_DATE = "2025-09-01 00:00:00"
END_DATE = "2025-12-31 23:45:00"
EXPECTED_SLOTS = 11712  # (122 days * 96 slots/day)

def clean_curated_directory():
    """Purge and recreate the curated directory on startup."""
    if os.path.exists(CURATED_DIR):
        shutil.rmtree(CURATED_DIR)
    os.makedirs(CURATED_DIR, exist_ok=True)

def load_sensor_locations():
    """Load metadata of sensors, including coordinates and names."""
    df = pd.read_csv(METADATA_PATH, sep=";", encoding="latin1")
    df['id'] = df['id'].astype(str)
    return df

def get_shard_path(sensor_id):
    """Get the file path for a specific sensor's raw shard."""
    return os.path.join(SHARDS_DIR, f"{sensor_id}.csv")

def check_shard_exists(sensor_id):
    """Check if the CSV shard exists for the sensor."""
    if IS_HF_SPACE:
        return True
    return os.path.exists(get_shard_path(sensor_id))

def analyze_sensor_quality(sensor_id):
    """
    Determine the quality of a sensor shard.
    Returns a dict with rows, missing_slots, invalid_values, issue_pct, and color.
    """
    filepath = get_shard_path(sensor_id)
    if not os.path.exists(filepath):
        return {
            "rows": 0,
            "missing_slots": EXPECTED_SLOTS,
            "invalid_values": 0,
            "issue_pct": 100.0,
            "color": "gray"  # No data
        }
        
    try:
        # Check file size. If extremely small, classify immediately
        size = os.path.getsize(filepath)
        if size < 500:
            # Check row count
            df = pd.read_csv(filepath, sep=";")
            rows = len(df)
            return {
                "rows": rows,
                "missing_slots": EXPECTED_SLOTS - rows,
                "invalid_values": 0,
                "issue_pct": 100.0 if rows == 0 else 99.9,
                "color": "red"
            }
            
        df = pd.read_csv(filepath, sep=";")
        df['fecha'] = pd.to_datetime(df['fecha'])
        
        # 1. Row count issues
        actual_rows = len(df)
        missing_slots = max(0, EXPECTED_SLOTS - actual_rows)
        
        # 2. Invalid value counts in existing rows
        # Wrong data conditions:
        # - null/NaN in numeric columns
        # - error is not 'N' or is empty
        # - negative values in intensity, occupancy, load, speed
        invalid_mask = (
            df['intensidad'].isna() | (df['intensidad'] < 0) |
            df['ocupacion'].isna() | (df['ocupacion'] < 0) | (df['ocupacion'] > 100) |
            df['carga'].isna() | (df['carga'] < 0) | (df['carga'] > 100) |
            df['vmed'].isna() | (df['vmed'] < 0) |
            df['error'].isna() | (df['error'] != 'N')
        )
        invalid_rows = int(invalid_mask.sum())
        
        total_issues = missing_slots + invalid_rows
        issue_pct = min(100.0, (total_issues / EXPECTED_SLOTS) * 100.0)
        
        # Classification
        if total_issues == 0:
            color = "green"
        elif issue_pct <= 10.0:
            color = "blue"
        else:
            color = "red"
            
        return {
            "rows": actual_rows,
            "missing_slots": missing_slots,
            "invalid_values": invalid_rows,
            "issue_pct": round(issue_pct, 2),
            "color": color
        }
    except Exception as e:
        print(f"Error analyzing {sensor_id}: {e}")
        return {
            "rows": 0,
            "missing_slots": EXPECTED_SLOTS,
            "invalid_values": 0,
            "issue_pct": 100.0,
            "color": "red"
        }

def get_preprocessed_dataframe(sensor_id, detect_outliers=True, outlier_threshold=3.0):
    """
    Load a shard, reindex to the full 15-minute datetime grid,
    mask wrong/invalid values as NaN, perform outlier detection,
    and return a dataframe ready for imputation, carrying mask metadata.
    """
    filepath = get_shard_path(sensor_id)
    if IS_HF_SPACE and not os.path.exists(filepath):
        from huggingface_hub import hf_hub_download
        os.makedirs(SHARDS_DIR, exist_ok=True)
        try:
            hf_hub_download(
                repo_id="minervar/Madrid-Traffic-SensorDatasets",
                repo_type="dataset",
                filename=f"SensorDatasets/shards/{sensor_id}.csv",
                local_dir="."
            )
        except Exception as e:
            print(f"Failed to download {sensor_id}: {e}")
            
    if not os.path.exists(filepath):
        df = pd.DataFrame(columns=['fecha', 'intensidad', 'ocupacion', 'carga', 'vmed', 'error', 'tipo_elem', 'periodo_integracion', 'id'])
    else:
        df = pd.read_csv(filepath, sep=";", na_values=['NULL', 'null', 'NaN', 'nan', ''])
    df['fecha'] = pd.to_datetime(df['fecha'])
    df = df.sort_values('fecha').drop_duplicates('fecha')
    
    # Store indices of original rows
    original_dates = set(df['fecha'])
    
    # Create the complete 15-minute grid
    full_idx = pd.date_range(start=START_DATE, end=END_DATE, freq="15min")
    df = df.set_index('fecha').reindex(full_idx)
    df.index.name = 'fecha'
    
    # Initialize missing mask for key metrics
    missing_mask = pd.DataFrame(index=df.index, columns=['intensidad', 'vmed'], dtype=bool)
    for col in ['intensidad', 'vmed']:
        # True if row didn't exist in the CSV file
        missing_mask[col] = ~df.index.isin(original_dates)
        
    # Mask invalid values
    numeric_cols = ['intensidad', 'ocupacion', 'carga', 'vmed', 'periodo_integracion']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        # Mark as missing if negative
        if col in ['intensidad', 'vmed']:
            missing_mask[col] = missing_mask[col] | df[col].isna() | (df[col] < 0)
        df.loc[df[col] < 0, col] = np.nan
        
    # Occupancy and Load must be between 0 and 100
    df.loc[df['ocupacion'] > 100, 'ocupacion'] = np.nan
    df.loc[df['carga'] > 100, 'carga'] = np.nan
    
    # Error column must be 'N'
    if 'error' in df.columns:
        for col in ['intensidad', 'vmed']:
            # Non-'N' errors are missing gaps
            invalid_error = (df['error'] != 'N') | df['error'].isna()
            missing_mask[col] = missing_mask[col] | invalid_error
        df.loc[df['error'] != 'N', ['intensidad', 'ocupacion', 'carga', 'vmed']] = np.nan
        df['error'] = df['error'].fillna('N')
    else:
        df['error'] = 'N'
        
    # Set the sensor ID and type
    df['id'] = df['id'].fillna(int(sensor_id)).astype(int)
    df['tipo_elem'] = df['tipo_elem'].ffill().bfill().fillna('URB')
    df['periodo_integracion'] = df['periodo_integracion'].fillna(5)
    
    # Initialize outlier mask
    outlier_mask = pd.DataFrame(False, index=df.index, columns=['intensidad', 'vmed'], dtype=bool)
    
    # Outlier detection: Rolling Median Absolute Deviation (MAD) / Hampel Filter (window size of 15 periods)
    if detect_outliers:
        for col in ['intensidad', 'vmed']:
            valid_series = df[col].copy()
            
            # Step 1: Rolling Median
            rolling_median = valid_series.rolling(window=15, min_periods=1, center=True).median()
            
            # Step 2: Absolute deviation from rolling median
            abs_dev = (valid_series - rolling_median).abs()
            
            # Step 3: Rolling Median of Absolute Deviations (MAD)
            rolling_mad = abs_dev.rolling(window=15, min_periods=1, center=True).median()
            
            # Scale factor for normal distribution consistency is 1.4826
            scale_factor = 1.4826
            rolling_std = scale_factor * rolling_mad
            
            # Clip rolling standard deviation to avoid division by zero or high sensitivity in flat sequences
            rolling_std = rolling_std.clip(lower=2.0)
            
            # Flag outliers where the absolute deviation is larger than threshold * rolling_std
            is_outlier = (abs_dev > outlier_threshold * rolling_std) & (~missing_mask[col])
            outlier_mask[col] = is_outlier
            
            # Mask outliers as NaN in df
            df.loc[is_outlier, col] = np.nan
            
    df.attrs['missing_mask'] = missing_mask
    df.attrs['outlier_mask'] = outlier_mask
    
    return df

def apply_forward_fill(df):
    """Apply Forward Fill (LOCF) then Backfill for initial gaps."""
    res_df = df.copy()
    numeric_cols = ['intensidad', 'ocupacion', 'carga', 'vmed']
    res_df[numeric_cols] = res_df[numeric_cols].ffill().bfill()
    # Round metrics to appropriate types
    res_df['intensidad'] = res_df['intensidad'].fillna(0).round().astype(int)
    res_df['ocupacion'] = res_df['ocupacion'].round(2)
    res_df['carga'] = res_df['carga'].round(2)
    res_df['vmed'] = res_df['vmed'].fillna(0).round().astype(int)
    return res_df

def apply_linear_interpolation(df):
    """Apply Time-Weighted Linear Interpolation."""
    res_df = df.copy()
    numeric_cols = ['intensidad', 'ocupacion', 'carga', 'vmed']
    # 'time' method uses the index timestamps to compute slope
    res_df[numeric_cols] = res_df[numeric_cols].interpolate(method='time').ffill().bfill()
    res_df['intensidad'] = res_df['intensidad'].fillna(0).round().astype(int)
    res_df['ocupacion'] = res_df['ocupacion'].round(2)
    res_df['carga'] = res_df['carga'].round(2)
    res_df['vmed'] = res_df['vmed'].fillna(0).round().astype(int)
    return res_df

def apply_seasonal_imputation(df):
    """
    Apply Seasonal Imputation: Learn average weekly profile
    (day_of_week, time_of_day) and fill missing entries.
    """
    res_df = df.copy()
    numeric_cols = ['intensidad', 'ocupacion', 'carga', 'vmed']
    
    # Extract temporal features
    res_df['day_of_week'] = res_df.index.dayofweek
    res_df['time_of_day'] = res_df.index.time
    
    # Compute the weekly profiles (group by day of week and time of day)
    profiles = {}
    for col in numeric_cols:
        # We group by weekday (0-6) and time, taking the median of valid records
        profiles[col] = res_df.groupby(['day_of_week', 'time_of_day'])[col].transform('median')
        # If there are still NaNs in the profile (no data at all for a slot), fill with overall time-of-day median
        tod_fallback = res_df.groupby('time_of_day')[col].transform('median')
        profiles[col] = profiles[col].fillna(tod_fallback)
        # Global median as final fallback
        global_fallback = res_df[col].median()
        if pd.isna(global_fallback):
            global_fallback = 0.0
        profiles[col] = profiles[col].fillna(global_fallback)
        
        # Fill missing values in series with profile value
        res_df[col] = res_df[col].fillna(profiles[col])
        
    res_df = res_df.drop(columns=['day_of_week', 'time_of_day'])
    res_df['intensidad'] = res_df['intensidad'].fillna(0).round().astype(int)
    res_df['ocupacion'] = res_df['ocupacion'].round(2)
    res_df['carga'] = res_df['carga'].round(2)
    res_df['vmed'] = res_df['vmed'].fillna(0).round().astype(int)
    return res_df

def curate_and_save_sensor(sensor_id):
    """
    Perform curation for a sensor using all 3 methods.
    Saves results to separate files and returns statistics.
    """
    # 1. Load and construct preprocessed data with NaNs and outlier detection
    df_raw = get_preprocessed_dataframe(sensor_id, detect_outliers=True)
    
    missing_mask = df_raw.attrs['missing_mask']
    outlier_mask = df_raw.attrs['outlier_mask']
    
    # Target masks for overall metrics (using intensidad if URB, vmed if M30)
    is_urb = (df_raw['tipo_elem'].iloc[0] == 'URB') if len(df_raw) > 0 else True
    rep_col = 'intensidad' if is_urb else 'vmed'
    is_missing = missing_mask[rep_col]
    is_outlier = outlier_mask[rep_col]
    
    missing_count = int(is_missing.sum())
    outlier_count = int(is_outlier.sum())
    total_slots = len(df_raw)
    
    # Calculate max consecutive gaps for vmed and intensidad
    altered_vmed = missing_mask['vmed'] | outlier_mask['vmed']
    altered_int = missing_mask['intensidad'] | outlier_mask['intensidad']
    
    max_gap_vmed = int(altered_vmed.groupby((~altered_vmed).cumsum()).sum().max()) if altered_vmed.any() else 0
    max_gap_int = int(altered_int.groupby((~altered_int).cumsum()).sum().max()) if altered_int.any() else 0
    
    # Calculate raw variances (only on valid, un-altered slots)
    raw_var_vmed = df_raw.loc[~altered_vmed, 'vmed'].var()
    raw_var_int = df_raw.loc[~altered_int, 'intensidad'].var()
    raw_var_vmed = 0.0 if pd.isna(raw_var_vmed) else raw_var_vmed
    raw_var_int = 0.0 if pd.isna(raw_var_int) else raw_var_int
    
    # Apply methods
    df_ffill = apply_forward_fill(df_raw)
    df_interp = apply_linear_interpolation(df_raw)
    df_seasonal = apply_seasonal_imputation(df_raw)
    
    # Curated variances
    ffill_var_vmed = df_ffill['vmed'].var()
    ffill_var_int = df_ffill['intensidad'].var()
    interp_var_vmed = df_interp['vmed'].var()
    interp_var_int = df_interp['intensidad'].var()
    seasonal_var_vmed = df_seasonal['vmed'].var()
    seasonal_var_int = df_seasonal['intensidad'].var()
    
    # Delta variances
    delta_var_ffill_vmed = ffill_var_vmed - raw_var_vmed
    delta_var_ffill_int = ffill_var_int - raw_var_int
    delta_var_interp_vmed = interp_var_vmed - raw_var_vmed
    delta_var_interp_int = interp_var_int - raw_var_int
    delta_var_seasonal_vmed = seasonal_var_vmed - raw_var_vmed
    delta_var_seasonal_int = seasonal_var_int - raw_var_int
    
    # Proxy Model MAE (Seasonal Lag Model)
    def compute_proxy_mae(series, mask=None):
        pred = series.shift(96)
        errors = (series - pred).abs()
        if mask is not None:
            mask_bool = mask.astype(bool)
            shifted_mask = mask_bool.shift(96).fillna(True).astype(bool)
            valid_mask = (~mask_bool) & (~shifted_mask)
            valid_errors = errors[valid_mask]
            return float(valid_errors.mean()) if not valid_errors.empty else 0.0
        else:
            valid_errors = errors.iloc[96:]
            return float(valid_errors.mean()) if not valid_errors.empty else 0.0
            
    proxy_mae_raw_vmed = compute_proxy_mae(df_raw['vmed'], altered_vmed)
    proxy_mae_raw_int = compute_proxy_mae(df_raw['intensidad'], altered_int)
    
    proxy_mae_ffill_vmed = compute_proxy_mae(df_ffill['vmed'])
    proxy_mae_ffill_int = compute_proxy_mae(df_ffill['intensidad'])
    
    proxy_mae_interp_vmed = compute_proxy_mae(df_interp['vmed'])
    proxy_mae_interp_int = compute_proxy_mae(df_interp['intensidad'])
    
    proxy_mae_seasonal_vmed = compute_proxy_mae(df_seasonal['vmed'])
    proxy_mae_seasonal_int = compute_proxy_mae(df_seasonal['intensidad'])
    
    # Save the curated shards to CSV
    os.makedirs(CURATED_DIR, exist_ok=True)
    
    ffill_path = os.path.join(CURATED_DIR, f"{sensor_id}_ffill.csv")
    interp_path = os.path.join(CURATED_DIR, f"{sensor_id}_interpolate.csv")
    seasonal_path = os.path.join(CURATED_DIR, f"{sensor_id}_seasonal.csv")
    
    df_ffill.reset_index().to_csv(ffill_path, sep=";", index=False)
    df_interp.reset_index().to_csv(interp_path, sep=";", index=False)
    df_seasonal.reset_index().to_csv(seasonal_path, sep=";", index=False)
    
    # Return stats for display
    return {
        "sensor_id": sensor_id,
        "total_slots": total_slots,
        "imputed_slots": missing_count,
        "replaced_slots": outlier_count,
        "imputation_pct": round((missing_count / total_slots) * 100.0, 2),
        "replacement_pct": round((outlier_count / total_slots) * 100.0, 2),
        "max_gap_vmed": max_gap_vmed,
        "max_gap_int": max_gap_int,
        "raw_mean_vmed": round(df_raw['vmed'].mean(), 2) if not df_raw['vmed'].isna().all() else 0.0,
        "raw_mean_int": round(df_raw['intensidad'].mean(), 2) if not df_raw['intensidad'].isna().all() else 0.0,
        
        # Variances
        "raw_var_vmed": round(raw_var_vmed, 2),
        "raw_var_int": round(raw_var_int, 2),
        
        # FFill Stats
        "ffill_mean_vmed": round(df_ffill['vmed'].mean(), 2),
        "ffill_mean_int": round(df_ffill['intensidad'].mean(), 2),
        "ffill_var_vmed": round(ffill_var_vmed, 2),
        "ffill_var_int": round(ffill_var_int, 2),
        "ffill_delta_var_vmed": round(delta_var_ffill_vmed, 2),
        "ffill_delta_var_int": round(delta_var_ffill_int, 2),
        "ffill_proxy_mae_vmed": round(proxy_mae_ffill_vmed, 2),
        "ffill_proxy_mae_int": round(proxy_mae_ffill_int, 2),
        
        # Interpolate Stats
        "interp_mean_vmed": round(df_interp['vmed'].mean(), 2),
        "interp_mean_int": round(df_interp['intensidad'].mean(), 2),
        "interp_var_vmed": round(interp_var_vmed, 2),
        "interp_var_int": round(interp_var_int, 2),
        "interp_delta_var_vmed": round(delta_var_interp_vmed, 2),
        "interp_delta_var_int": round(delta_var_interp_int, 2),
        "interp_proxy_mae_vmed": round(proxy_mae_interp_vmed, 2),
        "interp_proxy_mae_int": round(proxy_mae_interp_int, 2),
        
        # Seasonal Stats
        "seasonal_mean_vmed": round(df_seasonal['vmed'].mean(), 2),
        "seasonal_mean_int": round(df_seasonal['intensidad'].mean(), 2),
        "seasonal_var_vmed": round(seasonal_var_vmed, 2),
        "seasonal_var_int": round(seasonal_var_int, 2),
        "seasonal_delta_var_vmed": round(delta_var_seasonal_vmed, 2),
        "seasonal_delta_var_int": round(delta_var_seasonal_int, 2),
        "seasonal_proxy_mae_vmed": round(proxy_mae_seasonal_vmed, 2),
        "seasonal_proxy_mae_int": round(proxy_mae_seasonal_int, 2),
        
        "raw_proxy_mae_vmed": round(proxy_mae_raw_vmed, 2),
        "raw_proxy_mae_int": round(proxy_mae_raw_int, 2),
        
        "paths": {
            "ffill": ffill_path,
            "interpolate": interp_path,
            "seasonal": seasonal_path
        }
    }

def get_comparative_plot_data(sensor_id):
    """
    Find the largest consecutive gap in the sensor's timeline,
    and return sliced data centered on that gap for plotting.
    """
    df_raw = get_preprocessed_dataframe(sensor_id, detect_outliers=True)
    df_ffill = apply_forward_fill(df_raw)
    df_interp = apply_linear_interpolation(df_raw)
    df_seasonal = apply_seasonal_imputation(df_raw)
    
    # Locate largest gap
    missing_mask = df_raw.attrs['missing_mask']
    outlier_mask = df_raw.attrs['outlier_mask']
    altered_vmed = missing_mask['vmed'] | outlier_mask['vmed']
    
    if not altered_vmed.any():
        # Fallback to middle of dataset if no gaps
        start_idx = len(df_raw) // 2 - 50
        num_points = 100
    else:
        is_gap = altered_vmed.values
        max_len = 0
        max_start = 0
        curr_len = 0
        curr_start = 0
        
        for i, val in enumerate(is_gap):
            if val:
                if curr_len == 0:
                    curr_start = i
                curr_len += 1
            else:
                if curr_len > max_len:
                    max_len = curr_len
                    max_start = curr_start
                curr_len = 0
                
        if curr_len > max_len:
            max_len = curr_len
            max_start = curr_start
            
        padding = 24
        start_idx = max(0, max_start - padding)
        end_idx = min(len(df_raw), max_start + max_len + padding)
        num_points = end_idx - start_idx
        
    # Select slice
    df_raw_no_outliers = get_preprocessed_dataframe(sensor_id, detect_outliers=False)
    slice_raw_no_outliers = df_raw_no_outliers.iloc[start_idx:start_idx+num_points]
    
    slice_raw = df_raw.iloc[start_idx:start_idx+num_points]
    slice_ffill = df_ffill.iloc[start_idx:start_idx+num_points]
    slice_interp = df_interp.iloc[start_idx:start_idx+num_points]
    slice_seasonal = df_seasonal.iloc[start_idx:start_idx+num_points]
    
    slice_missing = missing_mask.iloc[start_idx:start_idx+num_points]
    slice_outlier = outlier_mask.iloc[start_idx:start_idx+num_points]
    
    return {
        "timestamps": [t.strftime("%Y-%m-%d %H:%M") for t in slice_raw.index],
        "raw_intensity": slice_raw['intensidad'].tolist(),
        "raw_intensity_pre_mask": slice_raw_no_outliers['intensidad'].tolist(),
        "ffill_intensity": slice_ffill['intensidad'].tolist(),
        "interp_intensity": slice_interp['intensidad'].tolist(),
        "seasonal_intensity": slice_seasonal['intensidad'].tolist(),
        "raw_vmed": slice_raw['vmed'].tolist(),
        "raw_vmed_pre_mask": slice_raw_no_outliers['vmed'].tolist(),
        "ffill_vmed": slice_ffill['vmed'].tolist(),
        "interp_vmed": slice_interp['vmed'].tolist(),
        "seasonal_vmed": slice_seasonal['vmed'].tolist(),
        "is_missing_vmed": slice_missing['vmed'].tolist(),
        "is_outlier_vmed": slice_outlier['vmed'].tolist(),
        "is_missing_int": slice_missing['intensidad'].tolist(),
        "is_outlier_int": slice_outlier['intensidad'].tolist()
    }
