import time
import datetime
import json
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# File path constants
CURATED_DIR = "curated_shards"
LEADERBOARD_HISTORY_PATH = "leaderboard_history.json"

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

class TrafficDataset(Dataset):
    def __init__(self, sequences, targets):
        self.sequences = torch.tensor(sequences, dtype=torch.float32).unsqueeze(-1) # (N, L, 1)
        self.targets = torch.tensor(targets, dtype=torch.float32) # (N,)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]

# --- Loss Functions ---
class AsymmetricMSELoss(nn.Module):
    def __init__(self, alpha=0.8):
        super().__init__()
        self.alpha = alpha

    def forward(self, preds, targets):
        error = targets - preds
        # Heavy penalty (alpha) for under-prediction (error > 0), 1-alpha for over-prediction
        loss = torch.where(error > 0, self.alpha * (error ** 2), (1 - self.alpha) * (error ** 2))
        return loss.mean()

def get_loss_function(name):
    name = name.lower()
    if name == "mae":
        return nn.L1Loss()
    elif name == "huber":
        return nn.HuberLoss()
    elif "asymmetric" in name:
        return AsymmetricMSELoss(alpha=0.8)
    else: # Default to MSE
        return nn.MSELoss()

# --- 1. MLP Model ---
class TrafficMLP(nn.Module):
    def __init__(self, lookback, hidden_dims, activation="ReLU"):
        super().__init__()
        layers = []
        in_dim = lookback
        
        # Select activation function
        act_func = nn.ReLU()
        if activation == "GELU":
            act_func = nn.GELU()
        elif activation == "Sigmoid":
            act_func = nn.Sigmoid()
            
        for out_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, out_dim))
            layers.append(act_func)
            in_dim = out_dim
        layers.append(nn.Linear(in_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        # Input shape: (batch_size, seq_len, 1) -> squeeze last dim and pass to linear
        x = x.squeeze(-1)
        return self.network(x).squeeze(-1)

# --- 2. LSTM Model ---
class TrafficLSTM(nn.Module):
    def __init__(self, hidden_dim, num_layers):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_dim, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        # Input shape: (batch_size, seq_len, 1)
        lstm_out, _ = self.lstm(x) # (batch_size, seq_len, hidden_dim)
        last_hidden = lstm_out[:, -1, :] # (batch_size, hidden_dim)
        return self.fc(last_hidden).squeeze(-1)

# --- 3. PatchTST Model ---
class TrafficPatchTST(nn.Module):
    def __init__(self, lookback, patch_len, stride, d_model=64, nhead=4, num_layers=2):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        
        # Calculate number of patches
        # L_in: lookback
        # W_p: patch_len
        # S: stride
        self.num_patches = (lookback - patch_len) // stride + 1
        if self.num_patches <= 0:
            raise ValueError(f"Lookback window ({lookback}) must be larger than patch length ({patch_len}) to generate patches with stride ({stride}).")
            
        self.patch_proj = nn.Linear(patch_len, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches, d_model))
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=d_model * 4, 
            batch_first=True,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc = nn.Linear(self.num_patches * d_model, 1)

    def forward(self, x):
        # Input shape: (batch, seq_len, 1)
        x = x.squeeze(-1) # (batch, seq_len)
        
        # Extract patches using unfold
        # x.unfold(dimension, size, step) -> (batch, num_patches, patch_len)
        patches = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        
        # Linearly project patches
        enc_out = self.patch_proj(patches) # (batch, num_patches, d_model)
        
        # Add positional encoding
        enc_out = enc_out + self.pos_embed
        
        # Pass to transformer
        tf_out = self.transformer(enc_out) # (batch, num_patches, d_model)
        
        # Flatten and predict
        tf_out = tf_out.reshape(tf_out.size(0), -1)
        return self.fc(tf_out).squeeze(-1)

# --- Metric Calculations ---
def calculate_metrics(y_true, y_pred):
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    
    # R2 Score
    y_bar = np.mean(y_true)
    ss_tot = np.sum((y_true - y_bar) ** 2)
    ss_res = np.sum((y_true - y_pred) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
    
    return float(mae), float(rmse), float(r2)

# --- Data Preparation ---
def prepare_data(sensor_ids, lookback):
    """
    Load seasonal curated dataset for each sensor in the list, scale,
    generate sequences, and concatenate them.
    """
    if isinstance(sensor_ids, str):
        sensor_ids = [sensor_ids]
        
    all_train_seq = []
    all_train_tar = []
    all_val_seq = []
    all_val_tar = []
    
    sensor_meta = []
    
    for idx, sensor_id in enumerate(sensor_ids):
        filepath = os.path.join(CURATED_DIR, f"{sensor_id}_seasonal.csv")
        if not os.path.exists(filepath):
            import curation_engine as engine
            engine.curate_and_save_sensor(sensor_id)
            
        df = pd.read_csv(filepath, sep=";")
        series = df['intensidad'].values.astype(np.float32)
        
        min_val = float(series.min())
        max_val = float(series.max())
        denom = (max_val - min_val) if (max_val - min_val) > 0 else 1.0
        scaled_series = (series - min_val) / denom
        
        # Create lookback sequences
        sequences = []
        targets = []
        for i in range(len(scaled_series) - lookback):
            sequences.append(scaled_series[i : i + lookback])
            targets.append(scaled_series[i + lookback])
            
        sequences = np.array(sequences, dtype=np.float32)
        targets = np.array(targets, dtype=np.float32)
        
        split_idx = int(len(sequences) * 0.8)
        
        train_seq, train_tar = sequences[:split_idx], targets[:split_idx]
        val_seq, val_tar = sequences[split_idx:], targets[split_idx:]
        
        all_train_seq.append(train_seq)
        all_train_tar.append(train_tar)
        all_val_seq.append(val_seq)
        all_val_tar.append(val_tar)
        
        sensor_meta.append({
            "sensor_id": sensor_id,
            "min_val": min_val,
            "max_val": max_val,
            "val_len": len(val_tar),
            "N": len(series)
        })
            
    concat_train_seq = np.concatenate(all_train_seq, axis=0)
    concat_train_tar = np.concatenate(all_train_tar, axis=0)
    concat_val_seq = np.concatenate(all_val_seq, axis=0)
    concat_val_tar = np.concatenate(all_val_tar, axis=0)
    
    return concat_train_seq, concat_train_tar, concat_val_seq, concat_val_tar, sensor_meta

# --- Train Model Utility ---
def train_model(model_type, sensor_ids, lookback, epochs, batch_size, lr, arch_params):
    """
    Train specified model on concatenated sensor datasets, measure time, and evaluate performance.
    """
    start_time = time.time()
    
    # Ensure sensor_ids is a list
    if isinstance(sensor_ids, str):
        sensor_ids = [sensor_ids]
    elif isinstance(sensor_ids, np.ndarray):
        sensor_ids = list(sensor_ids)
        
    sensor_id_str = ",".join(str(x) for x in sensor_ids)
    
    # Prepare data
    try:
        train_seq, train_tar, val_seq, val_tar, sensor_meta = prepare_data(sensor_ids, lookback)
    except Exception as e:
        return f"Data preparation failed: {e}", None, None
        
    train_dataset = TrafficDataset(train_seq, train_tar)
    val_dataset = TrafficDataset(val_seq, val_tar)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if model_type == "MLP":
        hidden_dims = arch_params.get("hidden_dims", [64, 32])
        activation = arch_params.get("activation", "ReLU")
        model = TrafficMLP(lookback, hidden_dims, activation)
    elif model_type == "LSTM":
        hidden_dim = arch_params.get("hidden_dim", 64)
        num_layers = arch_params.get("num_layers", 2)
        model = TrafficLSTM(hidden_dim, num_layers)
    elif model_type == "PatchTST":
        patch_len = arch_params.get("patch_len", 16)
        stride = arch_params.get("stride", 8)
        nhead = arch_params.get("nhead", 4)
        try:
            model = TrafficPatchTST(lookback, patch_len, stride, d_model=64, nhead=nhead, num_layers=2)
        except Exception as e:
            return f"Failed to instantiate PatchTST model: {e}", None, None
    else:
        return f"Unknown model type: {model_type}", None, None
        
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    
    loss_function_name = arch_params.get("loss_function", "MSE")
    criterion = get_loss_function(loss_function_name)
    
    # Training Loop
    model.train()
    for epoch in range(epochs):
        for seqs, targs in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            seqs, targs = seqs.to(device), targs.to(device)
            optimizer.zero_grad()
            preds = model(seqs)
            loss = criterion(preds, targs)
            loss.backward()
            
            # Add gradient clipping to prevent exploding gradients (crucial for LSTM and PatchTST)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                
            optimizer.step()
            
    # Evaluation
    model.eval()
    val_preds = []
    with torch.no_grad():
        for seqs, targs in tqdm(val_loader, desc="Evaluating"):
            seqs = seqs.to(device)
            preds = model(seqs)
            val_preds.extend(preds.cpu().numpy())
            
    val_preds = np.array(val_preds, dtype=np.float32)
    
    # Reconstruct unscaled predictions and targets for each sensor
    all_unscaled_targets = []
    all_unscaled_preds = []
    
    curr_idx = 0
    for idx, meta in enumerate(sensor_meta):
        val_len = meta["val_len"]
        s_min = meta["min_val"]
        s_max = meta["max_val"]
        s_denom = (s_max - s_min) if (s_max - s_min) > 0 else 1.0
        
        s_preds = val_preds[curr_idx : curr_idx + val_len]
        s_targets = val_tar[curr_idx : curr_idx + val_len]
        
        s_unscaled_preds = s_preds * s_denom + s_min
        s_unscaled_targets = s_targets * s_denom + s_min
        
        all_unscaled_preds.append(s_unscaled_preds)
        all_unscaled_targets.append(s_unscaled_targets)
        
        curr_idx += val_len
        
    # Concatenate all unscaled targets and predictions for metric calculation
    joint_unscaled_preds = np.concatenate(all_unscaled_preds)
    joint_unscaled_targets = np.concatenate(all_unscaled_targets)
    
    # Calculate joint metrics
    mae, rmse, r2 = calculate_metrics(joint_unscaled_targets, joint_unscaled_preds)
    
    if np.isnan(mae) or np.isnan(rmse) or np.isnan(r2):
        return f"Training encountered numerical instability (NaN values). The learning rate ({lr}) may be too high or the model architecture unstable.", None, None
    
    elapsed_time = round(time.time() - start_time, 2)
    
    # Sliced test sequence of the first sensor for visual plot
    # We use a fixed absolute chronological index from the end of the series
    # to ensure all models align perfectly on the exact same time window,
    # regardless of how their `lookback` shifts the validation split.
    first_unscaled_targets = all_unscaled_targets[0]
    first_unscaled_preds = all_unscaled_preds[0]
    
    N = sensor_meta[0]["N"]
    target_start_idx = N - 1500  # Fixed chronological offset
    
    split_idx = int((N - lookback) * 0.8)
    abs_start = split_idx + lookback
    
    slice_idx = max(0, target_start_idx - abs_start)
    plot_points = min(150, len(first_unscaled_targets) - slice_idx)
    
    plot_data = {
        "actual": first_unscaled_targets[slice_idx : slice_idx + plot_points].tolist(),
        "predicted": first_unscaled_preds[slice_idx : slice_idx + plot_points].tolist(),
        "timestamps": [f"t-{plot_points-i}" for i in range(plot_points)]
    }
    
    # Save history result using string description of sensor list
    save_run_history(model_type, sensor_id_str, lookback, epochs, batch_size, lr, arch_params, elapsed_time, mae, rmse, r2, plot_data)
    
    metrics = {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "time": elapsed_time
    }
    
    return None, metrics, plot_data

def get_actual_traffic_for_plot(sensor_str):
    if not sensor_str:
        return None
    import ast
    try:
        sensor_list = ast.literal_eval(sensor_str)
    except Exception:
        sensor_list = str(sensor_str).split(",")
    if not sensor_list:
        return None
    
    sensor_id = str(sensor_list[0]).strip()
    filepath = os.path.join(CURATED_DIR, f"{sensor_id}_seasonal.csv")
    if not os.path.exists(filepath):
        return None
        
    try:
        df = pd.read_csv(filepath, sep=";")
        series = df['intensidad'].values.astype(np.float32)
        N = len(series)
        
        target_start_idx = N - 1500
        plot_points = 150
        
        # Guard against short series
        if target_start_idx < 0:
            target_start_idx = 0
            plot_points = min(150, N)
            
        return series[target_start_idx : target_start_idx + plot_points].tolist()
    except Exception:
        return None

# --- History Tracking & Leaderboard Sync ---
def save_run_history(model_type, sensor_id, lookback, epochs, batch_size, lr, arch_params, elapsed_time, mae, rmse, r2, plot_data):
    """
    Save the training attempt to a JSON history log.
    """
    history = []
    if os.path.exists(LEADERBOARD_HISTORY_PATH):
        try:
            with open(LEADERBOARD_HISTORY_PATH, "r") as f:
                history = json.load(f)
        except Exception:
            history = []
            
    # Add new entry
    run_num = len([x for x in history if x.get("model_type") == model_type]) + 1
    
    entry = {
        "timestamp": datetime.datetime.now().isoformat(),
        "run_num": run_num,
        "model_type": model_type,
        "sensor_id": sensor_id,
        "lookback": lookback,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "arch_params": arch_params,
        "elapsed_time": elapsed_time,
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "r2": round(r2, 4),
        "plot_data": plot_data
    }
    
    history.append(entry)
    
    with open(LEADERBOARD_HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=4)

def clean_old_history(days=5):
    """Delete history entries older than specified calendar days."""
    if not os.path.exists(LEADERBOARD_HISTORY_PATH):
        return
    try:
        with open(LEADERBOARD_HISTORY_PATH, "r") as f:
            history = json.load(f)
            
        now = datetime.datetime.now()
        new_history = []
        for entry in history:
            ts_str = entry.get("timestamp")
            keep = True
            if ts_str:
                try:
                    ts = datetime.datetime.fromisoformat(ts_str)
                    if (now - ts).days >= days:
                        keep = False
                except Exception:
                    pass
            if keep:
                new_history.append(entry)
                
        if len(new_history) < len(history):
            with open(LEADERBOARD_HISTORY_PATH, "w") as f:
                json.dump(new_history, f, indent=4)
    except Exception:
        pass

def get_history_table(model_type):
    """
    Retrieve run history as list of lists for Gradio Table.
    """
    if not os.path.exists(LEADERBOARD_HISTORY_PATH):
        return []
        
    try:
        with open(LEADERBOARD_HISTORY_PATH, "r") as f:
            history = json.load(f)
    except Exception:
        return []
        
    model_runs = [x for x in history if x["model_type"] == model_type]
    table_data = []
    
    for r in model_runs:
        arch_str = str(r["arch_params"])
        table_data.append([
            f"Run #{r['run_num']}",
            str(r.get("sensor_id", "Unknown")),
            r["lookback"],
            r["epochs"],
            r["batch_size"],
            r["lr"],
            arch_str,
            r["elapsed_time"],
            r["mae"],
            r["rmse"],
            r["r2"]
        ])
    return table_data

def get_best_overall_sensor_list():
    if not os.path.exists(LEADERBOARD_HISTORY_PATH):
        return None
    try:
        with open(LEADERBOARD_HISTORY_PATH, "r") as f:
            history = json.load(f)
            
        best_r2 = -999999.0
        best_sensors = None
        for entry in history:
            r2 = entry.get("r2", float('-inf'))
            if not np.isnan(r2) and r2 > best_r2:
                best_r2 = r2
                best_sensors = str(entry.get("sensor_id", ""))
                
        return best_sensors
    except Exception:
        return None

def get_best_run_for_model(model_type, sensor_id=None):
    if not os.path.exists(LEADERBOARD_HISTORY_PATH):
        return None
    try:
        with open(LEADERBOARD_HISTORY_PATH, "r") as f:
            history = json.load(f)
            
        best_run = None
        for entry in history:
            if entry["model_type"] != model_type:
                continue
            if sensor_id and entry.get("sensor_id", "") != sensor_id:
                continue
                
            r2 = entry.get("r2", float('-inf'))
            if not np.isnan(r2):
                if best_run is None or r2 > best_run.get("r2", float('-inf')):
                    best_run = entry
        return best_run
    except Exception:
        return None

def get_worst_run_for_model(model_type):
    if not os.path.exists(LEADERBOARD_HISTORY_PATH):
        return None
    try:
        with open(LEADERBOARD_HISTORY_PATH, "r") as f:
            history = json.load(f)
            
        worst_run = None
        for entry in history:
            if entry["model_type"] != model_type:
                continue
            r2 = entry.get("r2", float('inf'))
            if not np.isnan(r2) and r2 >= 0.7:
                if worst_run is None or r2 < worst_run.get("r2", float('inf')):
                    worst_run = entry
        return worst_run
    except Exception:
        return None

def get_all_runs_for_dropdown():
    if not os.path.exists(LEADERBOARD_HISTORY_PATH):
        return []
    try:
        with open(LEADERBOARD_HISTORY_PATH, "r") as f:
            history = json.load(f)
        choices = []
        for i, entry in enumerate(history):
            choices.append(f"[{i}] {entry['model_type']} | R²: {entry.get('r2')} | Sens: {entry.get('sensor_id')}")
        return choices
    except Exception:
        return []

def get_model_runs_for_dropdown(model_type):
    if not os.path.exists(LEADERBOARD_HISTORY_PATH):
        return []
    try:
        with open(LEADERBOARD_HISTORY_PATH, "r") as f:
            history = json.load(f)
        choices = []
        for i, entry in enumerate(history):
            if entry['model_type'] == model_type:
                choices.append(f"[{i}] R²: {entry.get('r2')} | Sens: {entry.get('sensor_id')}")
        return choices
    except Exception:
        return []

def delete_run(choice_str):
    if not choice_str:
        return False
    import re
    match = re.search(r"\[(\d+)\]", choice_str)
    if not match:
        return False
    idx = int(match.group(1))
    
    if os.path.exists(LEADERBOARD_HISTORY_PATH):
        try:
            with open(LEADERBOARD_HISTORY_PATH, "r") as f:
                history = json.load(f)
            if 0 <= idx < len(history):
                deleted = history.pop(idx)
                mtype = deleted["model_type"]
                with open(LEADERBOARD_HISTORY_PATH, "w") as f:
                    json.dump(history, f, indent=4)
                    
                return True
        except Exception:
            pass
    return False

def clear_all_runs(model_type):
    if os.path.exists(LEADERBOARD_HISTORY_PATH):
        try:
            with open(LEADERBOARD_HISTORY_PATH, "r") as f:
                history = json.load(f)
            
            new_history = [entry for entry in history if entry["model_type"] != model_type]
            with open(LEADERBOARD_HISTORY_PATH, "w") as f:
                json.dump(new_history, f, indent=4)
                
            return True
        except Exception:
            pass
    return False

def get_leaderboard_data(target_sensors=None):
    """
    Analyze all history runs and retrieve the best run (sorted by R2) for MLP, LSTM, and PatchTST.
    If target_sensors is provided, only considers runs that match this sensor list string exactly.
    """
    if not os.path.exists(LEADERBOARD_HISTORY_PATH):
        return []
        
    try:
        with open(LEADERBOARD_HISTORY_PATH, "r") as f:
            history = json.load(f)
    except Exception:
        return []
        
    best_runs = {}
    worst_runs = {}
    
    import ast
    target_set = set()
    if target_sensors is not None and target_sensors != "":
        try:
            target_list = ast.literal_eval(target_sensors)
            target_set = set([str(x) for x in target_list])
        except Exception:
            pass

    for entry in history:
        sensor_id = str(entry.get("sensor_id", "Unknown"))
        if target_set:
            try:
                entry_list = ast.literal_eval(sensor_id)
                entry_set = set([str(x) for x in entry_list])
            except Exception:
                entry_set = set([sensor_id])
            if entry_set != target_set:
                continue
                
        mtype = entry["model_type"]
        # Skip NaNs
        if np.isnan(entry.get("r2", float('nan'))):
            continue
            
        if mtype not in best_runs or entry["r2"] > best_runs[mtype]["r2"]:
            best_runs[mtype] = entry
            
        if mtype not in worst_runs or entry["r2"] < worst_runs[mtype]["r2"]:
            worst_runs[mtype] = entry
            
    leaderboard = []
    for mtype in ["MLP", "LSTM", "PatchTST"]:
        if mtype in best_runs:
            br = best_runs[mtype]
            wr = worst_runs[mtype]
            leaderboard.append([
                mtype,
                str(br.get("sensor_id", "Unknown")),
                f"LB: {br['lookback']}, Ep: {br['epochs']}, Batch: {br['batch_size']}, LR: {br['lr']}, Arch: {br['arch_params']}",
                br["elapsed_time"],
                br["mae"],
                br["rmse"],
                br["r2"],
                wr["mae"],
                wr["rmse"],
                wr["r2"]
            ])
        else:
            leaderboard.append([mtype, "-", "No runs yet matching criteria", "-", "-", "-", "-", "-", "-", "-"])
            
    return leaderboard
