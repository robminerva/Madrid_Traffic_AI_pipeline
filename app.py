import matplotlib
matplotlib.use("Agg")
import os
import json
import pandas as pd
import numpy as np
import folium
from folium.plugins import MarkerCluster
import matplotlib.pyplot as plt
import gradio as gr
import curation_engine as engine
import prediction_engine as pe

# --- Startup Initialization ---
if getattr(engine, "IS_HF_SPACE", False):
    # In HF Spaces, start from a clean slate each session to save space
    if os.path.exists(pe.LEADERBOARD_HISTORY_PATH):
        try:
            os.remove(pe.LEADERBOARD_HISTORY_PATH)
        except Exception:
            pass
else:
    # Locally, clean up history older than 5 days
    pe.clean_old_history(days=5)

# Clean directories at startup
engine.clean_curated_directory()

# Load metadata and quality report on startup
metadata_df = engine.load_sensor_locations()

# Read quality_report.json
QUALITY_REPORT_PATH = "SensorDatasets/quality_report.json"
with open(QUALITY_REPORT_PATH, 'r') as f:
    quality_report = json.load(f)

# Classify all sensors and merge with metadata
sensor_records = []
green_count = 0
blue_count = 0
red_count = 0
gray_count = 0

for _, row in metadata_df.iterrows():
    sid = row['id']
    name = row['nombre']
    district = row['distrito']
    lat = float(row['latitud'])
    lon = float(row['longitud'])
    elem_type = row['tipo_elem']
    
    # Check if shard exists
    has_shard = engine.check_shard_exists(sid)
    
    if not has_shard:
        color = "gray"
        quality_label = "No Data"
        missing_pct = 100.0
        rows = 0
        gray_count += 1
    else:
        if sid in quality_report:
            rep = quality_report[sid]
            missing_pct = float(rep.get("missing_pct", 0.0))
            rows = int(rep.get("rows", 0))
        else:
            stats = engine.analyze_sensor_quality(sid)
            missing_pct = stats["issue_pct"]
            rows = stats["rows"]
        # Color coding
        if missing_pct == 0:
            color = "green"
            quality_label = "Perfect (0% Gaps)"
            green_count += 1
        elif missing_pct <= 10.0:
            color = "blue"
            quality_label = "Good (\u2264 10% Gaps)"
            blue_count += 1
        else:
            color = "red"
            quality_label = "Poor (> 10% Gaps)"
            red_count += 1
            
    sensor_records.append({
        "id": sid,
        "nombre": name,
        "distrito": district,
        "latitud": lat,
        "longitud": lon,
        "tipo_elem": elem_type,
        "missing_pct": missing_pct,
        "rows": rows,
        "quality": quality_label,
        "color": color
    })

sensors_full_df = pd.DataFrame(sensor_records)

# Track curated sensors in memory during session
curated_session_stats = []

def generate_leaflet_map_html(df):
    """Generate the Leaflet map with clustered circle markers and interactive click selection."""
    sensor_list = []
    for _, r in df.iterrows():
        # Clean quotes from name to prevent JS string breakage
        name_clean = str(r["nombre"]).replace("'", "\\'").replace('"', '\\"')
        sensor_list.append({
            "id": str(r["id"]),
            "name": name_clean,
            "district": str(r["distrito"]),
            "type": str(r["tipo_elem"]),
            "lat": float(r["latitud"]),
            "lon": float(r["longitud"]),
            "missing": float(r["missing_pct"]),
            "quality": str(r["quality"]),
            "color": str(r["color"])
        })
        
    sensors_json = json.dumps(sensor_list)
    
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
        <link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.4.1/dist/MarkerCluster.css" />
        <link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.4.1/dist/MarkerCluster.Default.css" />
        <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
        <script src="https://unpkg.com/leaflet.markercluster@1.4.1/dist/leaflet.markercluster.js"></script>
        <style>
            #map {{
                height: 520px;
                width: 100%;
                border-radius: 10px;
            }}
            .leaflet-popup-content {{
                font-family: 'Inter', sans-serif;
                font-size: 12px;
                line-height: 1.4;
            }}
        </style>
    </head>
    <body>
        <div id="map"></div>
        <script>
            const sensorsData = {sensors_json};
            
            const map = L.map('map').setView([40.416775, -3.703790], 12);
            L.tileLayer('https://{{s}}.basemaps.cartocdn.com/light_all/{{z}}/{{x}}/{{y}}{{r}}.png', {{
                attribution: '&copy; OpenStreetMap &copy; CartoDB'
            }}).addTo(map);
            
            const markers = {{}};
            const markerCluster = L.markerClusterGroup({{
                maxClusterRadius: 40,
                showCoverageOnHover: false
            }});
            
            const colorMap = {{
                "green": "#2ecc71",
                "blue": "#3498db",
                "red": "#e74c3c",
                "gray": "#95a5a6"
            }};
            
            let selectedSensors = [];
            
            function getMarkerOptions(sensor, isSelected) {{
                const color = colorMap[sensor.color] || "#95a5a6";
                return {{
                    radius: isSelected ? 9 : 5,
                    fillColor: color,
                    color: isSelected ? "#f1c40f" : "#ffffff",
                    weight: isSelected ? 3 : 1,
                    opacity: 1,
                    fillOpacity: isSelected ? 0.95 : 0.75
                }};
            }}
            
            sensorsData.forEach(s => {{
                const popupContent = `
                    <div style="width: 200px;">
                        <h4 style="margin: 0 0 5px 0; color: #2c3e50;">Sensor ${{s.id}}</h4>
                        <b>Name:</b> ${{s.name}}<br/>
                        <b>District:</b> ${{s.district}}<br/>
                        <b>Type:</b> ${{s.type}}<br/>
                        <hr style="margin: 5px 0; border: 0; border-top: 1px solid #eee;"/>
                        <b>Quality:</b> <span style="color: ${{colorMap[s.color]}}; font-weight: bold;">${{s.quality}}</span><br/>
                        <b>Missing Pct:</b> ${{s.missing}}%<br/>
                        <p style="margin: 5px 0 0 0; font-size: 10px; color: #f39c12; font-weight: bold;">
                            Click to Select/Deselect for curation
                        </p>
                    </div>
                `;
                
                const marker = L.circleMarker([s.lat, s.lon], getMarkerOptions(s, false));
                marker.bindPopup(popupContent);
                
                marker.on('click', function(e) {{
                    const idx = selectedSensors.indexOf(s.id);
                    if (idx > -1) {{
                        selectedSensors.splice(idx, 1);
                    }} else {{
                        if (selectedSensors.length >= 5) {{
                            alert("You can select up to 5 sensors for curation.");
                            return;
                        }}
                        selectedSensors.push(s.id);
                    }}
                    
                    // Update Gradio textbox
                    let textbox = document.querySelector('#selected-sensors-input textarea');
                    if (!textbox) {{
                        textbox = window.parent.document.querySelector('#selected-sensors-input textarea');
                    }}
                    if (textbox) {{
                        textbox.value = selectedSensors.join(',');
                        textbox.dispatchEvent(new Event('input', {{ bubbles: true }}));
                    }}
                    
                    updateMarkerStyles();
                }});
                
                markers[s.id] = marker;
                markerCluster.addLayer(marker);
            }});
            
            map.addLayer(markerCluster);
            
            function updateMarkerStyles() {{
                sensorsData.forEach(s => {{
                    const marker = markers[s.id];
                    if (marker) {{
                        const isSelected = selectedSensors.includes(s.id);
                        marker.setStyle(getMarkerOptions(s, isSelected));
                    }}
                }});
            }}
            
            // Sync state from Gradio to Map
            setInterval(() => {{
                let textbox = document.querySelector('#selected-sensors-input textarea');
                if (!textbox) {{
                    textbox = window.parent.document.querySelector('#selected-sensors-input textarea');
                }}
                if (textbox) {{
                    const val = textbox.value;
                    const valArray = val ? val.split(',') : [];
                    
                    if (valArray.length !== selectedSensors.length || !valArray.every(v => selectedSensors.includes(v))) {{
                        selectedSensors = valArray;
                        updateMarkerStyles();
                    }}
                }}
            }}, 500);
        </script>
    </body>
    </html>
    """
    return html

import html

# Generate the map HTML once on startup
raw_map_html = generate_leaflet_map_html(sensors_full_df)
map_html_cache = f'<iframe srcdoc="{html.escape(raw_map_html)}" style="width: 100%; height: 550px; border: none; border-radius: 10px;"></iframe>'

def update_selected_preview(selected_ids):
    """Dynamic callback to compare metadata of selected sensors in a preview table."""
    if not selected_ids:
        return pd.DataFrame(columns=["Sensor ID", "Name", "District", "Type", "Missing Pct", "Quality"])
    
    filtered_df = sensors_full_df[sensors_full_df['id'].isin(selected_ids)].copy()
    display_df = filtered_df[['id', 'nombre', 'distrito', 'tipo_elem', 'missing_pct', 'quality']].copy()
    display_df.columns = ["Sensor ID", "Name", "District", "Type", "Missing Pct", "Quality"]
    display_df = display_df.set_index("Sensor ID").reindex(selected_ids).reset_index()
    return display_df

def run_curation_for_sensors(selected_ids):
    """Run the curation pipeline on selected sensors."""
    global curated_session_stats
    if not selected_ids:
        return "No sensors selected.", None, None
        
    if len(selected_ids) > 5:
        return "Warning: You can curate a maximum of 5 sensors. Please reduce selection.", None, None
        
    # Clear previously curated data before processing new sensors
    engine.clean_curated_directory()
    if getattr(engine, "IS_HF_SPACE", False):
        if os.path.exists(engine.SHARDS_DIR):
            import glob
            for f in glob.glob(os.path.join(engine.SHARDS_DIR, "*.csv")):
                os.remove(f)
                
    curated_session_stats = []
    stats_list = []
    
    for sid in selected_ids:
        # Run curation
        stats = engine.curate_and_save_sensor(sid)
        curated_session_stats.append(stats)
        
        stats_list.append([
            stats["sensor_id"],
            f"{stats['imputed_slots']} ({stats['imputation_pct']}%)",
            f"{stats['replaced_slots']} ({stats['replacement_pct']}%)",
            stats["max_gap_int"],
            stats["raw_var_int"],
            f"{stats['ffill_delta_var_int']} ({stats['ffill_proxy_mae_int']} MAE)",
            f"{stats['interp_delta_var_int']} ({stats['interp_proxy_mae_int']} MAE)",
            f"{stats['seasonal_delta_var_int']} ({stats['seasonal_proxy_mae_int']} MAE)"
        ])
        
    # Generate statistics text
    status_text = f"Successfully curated {len(selected_ids)} sensors!\nShards saved to directory: {engine.CURATED_DIR}\n\nFiles created:\n"
    for stats in curated_session_stats:
        status_text += f"- Sensor {stats['sensor_id']}:\n"
        status_text += f"  * Forward Fill: {os.path.basename(stats['paths']['ffill'])}\n"
        status_text += f"  * Interpolation: {os.path.basename(stats['paths']['interpolate'])}\n"
        status_text += f"  * Seasonal: {os.path.basename(stats['paths']['seasonal'])}\n"
        
    # Print out a snippet of the dataframe before and after the imputation step
    primary_sensor = selected_ids[0]
    df_raw = engine.get_preprocessed_dataframe(primary_sensor, detect_outliers=True)
    altered_mask = df_raw.attrs['missing_mask']['intensidad'] | df_raw.attrs['outlier_mask']['intensidad']
    gap_indices = df_raw.index[altered_mask]
    
    status_text += f"\n=== Data Verification for Sensor {primary_sensor} ===\n"
    if len(gap_indices) > 0:
        sample_idx = gap_indices[:5]
        status_text += "Sample of Altered Rows (Before vs. After Curation):\n"
        status_text += f"{'Timestamp':<20} | {'Raw (NaN)':<10} | {'FFill':<8} | {'Linear':<8} | {'Seasonal':<8}\n"
        status_text += "-" * 65 + "\n"
        
        df_ff = engine.apply_forward_fill(df_raw)
        df_li = engine.apply_linear_interpolation(df_raw)
        df_se = engine.apply_seasonal_imputation(df_raw)
        
        for t in sample_idx:
            val_raw = df_raw.loc[t, 'intensidad']
            val_ff = df_ff.loc[t, 'intensidad']
            val_li = df_li.loc[t, 'intensidad']
            val_se = df_se.loc[t, 'intensidad']
            status_text += f"{t.strftime('%Y-%m-%d %H:%M'):<20} | {str(val_raw):<10} | {val_ff:<8} | {val_li:<8} | {val_se:<8}\n"
    else:
        status_text += "No gaps or outliers found to impute.\n"
        
    stats_df = pd.DataFrame(
        stats_list,
        columns=[
            "Sensor ID", 
            "Imputed Gaps", 
            "Replaced Outliers", 
            "Max Consecutive Gap", 
            "Raw Variance", 
            "FFill (ΔVar / MAE)", 
            "Interpolation (ΔVar / MAE)", 
            "Seasonal (ΔVar / MAE)"
        ]
    )
    
    # Generate comparative plots for the first selected sensor
    primary_sensor = selected_ids[0]
    fig = create_curation_plots(primary_sensor)
    
    # Get all curated sensor options to update training tab selectors
    curated_choices = get_curated_sensor_options()
    
    return (
        status_text, 
        stats_df, 
        fig, 
        gr.Dropdown(choices=curated_choices, value=selected_ids),
        gr.Dropdown(choices=curated_choices, value=selected_ids),
        gr.Dropdown(choices=curated_choices, value=selected_ids)
    )

def create_curation_plots(sensor_id):
    """Generate Matplotlib plots comparing the raw and imputed time series using a 3-panel layout."""
    plot_data = engine.get_comparative_plot_data(sensor_id)
    stats = engine.curate_and_save_sensor(sensor_id)
    
    x = range(len(plot_data["timestamps"]))
    
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 11))
    
    c_raw_line = "#7f8c8d"   # Light grey/neutral for valid raw background
    c_raw_missing = "#e74c3c" # Alizarin red for missing gaps
    c_raw_outlier = "#e67e22" # Orange for outliers
    c_ff = "#f1c40f"         # Yellow for Forward Fill
    c_int = "#3498db"        # Blue for Linear Interpolation
    c_seas = "#2ecc71"       # Green for Seasonal Imputation
    
    # -------------------------------------------------------------
    # PANEL 1: Outlier and Missing Gaps Highlight (Visual Audit)
    # -------------------------------------------------------------
    raw_intensity = plot_data["raw_intensity"]
    ax1.plot(x, raw_intensity, color="#34495e", label="Raw Valid Data", linewidth=1.5, zorder=2)
    
    # Highlight missing gaps as red background spans
    is_missing = plot_data["is_missing_int"]
    in_missing_gap = False
    start_missing = 0
    for i, val in enumerate(is_missing):
        if val and not in_missing_gap:
            start_missing = i
            in_missing_gap = True
        elif not val and in_missing_gap:
            ax1.axvspan(start_missing, i - 0.5, color=c_raw_missing, alpha=0.3, label="Missing Gap" if "Missing Gap" not in ax1.get_legend_handles_labels()[1] else "", zorder=1)
            ax2.axvspan(start_missing, i - 0.5, color="#f5f6fa", alpha=0.5, zorder=1)
            in_missing_gap = False
    if in_missing_gap:
        ax1.axvspan(start_missing, len(is_missing) - 1, color=c_raw_missing, alpha=0.3, label="Missing Gap" if "Missing Gap" not in ax1.get_legend_handles_labels()[1] else "", zorder=1)
        ax2.axvspan(start_missing, len(is_missing) - 1, color="#f5f6fa", alpha=0.5, zorder=1)
        
    # Highlight outliers as orange dots (using raw values before they were masked as NaNs)
    outlier_x = [i for i, val in enumerate(plot_data["is_outlier_int"]) if val]
    outlier_y = [plot_data["raw_intensity_pre_mask"][i] for i in outlier_x]
    if outlier_x:
        ax1.scatter(outlier_x, outlier_y, color=c_raw_outlier, marker="x", s=50, label="Outliers Removed", zorder=3)
        
    ax1.set_title(f"Panel 1: Raw Data Audit Trail (Sensor {sensor_id}) - Red Spans: Gaps | Orange X: Outliers", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Intensity (Vehicles/Hour)", fontsize=9)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper right", frameon=True)
    
    # -------------------------------------------------------------
    # PANEL 2: Imputation Overlay
    # -------------------------------------------------------------
    ax2.plot(x, raw_intensity, color=c_raw_line, label="Raw Valid Background", linewidth=1.5, zorder=2)
    ax2.plot(x, plot_data["ffill_intensity"], color=c_ff, linestyle="--", label="Forward Fill (LOCF)", linewidth=1.5, zorder=3)
    ax2.plot(x, plot_data["interp_intensity"], color=c_int, linestyle="-.", label="Linear Interpolation", linewidth=1.5, zorder=4)
    ax2.plot(x, plot_data["seasonal_intensity"], color=c_seas, linestyle="-", label="Seasonal Imputation", linewidth=1.8, zorder=5)
    
    ax2.set_title("Panel 2: Imputed Gaps Overlay (Differentiating Curation Algorithms)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Intensity (Vehicles/Hour)", fontsize=9)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper right", frameon=True)
    
    # -------------------------------------------------------------
    # PANEL 3: Downstream Model Proxy residual testing
    # -------------------------------------------------------------
    methods = ["Raw (No Curation)", "Forward Fill", "Linear Interp", "Seasonal Impute"]
    mae_values = [
        stats["raw_proxy_mae_int"],
        stats["ffill_proxy_mae_int"],
        stats["interp_proxy_mae_int"],
        stats["seasonal_proxy_mae_int"]
    ]
    colors = ["#95a5a6", c_ff, c_int, c_seas]
    
    bars = ax3.barh(methods, mae_values, color=colors, height=0.5, edgecolor="#7f8c8d", linewidth=0.8)
    ax3.set_xlabel("Downstream Proxy Model MAE (Vehicles/Hour) - Lower is Better", fontsize=9)
    ax3.set_title("Panel 3: Residual Prediction Test (Seasonal Lag Autoregressive Proxy)", fontsize=11, fontweight="bold")
    ax3.grid(True, linestyle=":", alpha=0.5, axis="x")
    
    # Add value labels to bars
    for bar in bars:
        width = bar.get_width()
        ax3.text(
            width + 1.0,
            bar.get_y() + bar.get_height()/2,
            f"{width:.1f} veh/h",
            va='center',
            ha='left',
            fontsize=8,
            fontweight='bold'
        )
        
    # Set tick labels for time series panels
    step = max(1, len(x) // 10)
    ax2.set_xticks(list(x)[::step])
    ax2.set_xticklabels(plot_data["timestamps"][::step], rotation=15, ha="right", fontsize=8)
    
    ax1.set_xticks(list(x)[::step])
    ax1.set_xticklabels([]) # hide top tick labels to reduce clutter
    
    plt.tight_layout()
    return fig

# --- Neural Network Prediction Helper Functions and Callbacks ---
def update_lookback_preset(choice, current_custom):
    if choice == "1 Hour (4 steps)":
        return 4
    elif choice == "1 Day (96 steps)":
        return 96
    elif choice == "1 Week (672 steps)":
        return 672
    return current_custom

def make_prediction_plot(plot_data, title="Model Predictions vs Actual Curated Traffic"):
    import matplotlib.pyplot as plt
    plt.close('all')
    if not plot_data or "actual" not in plot_data or "predicted" not in plot_data:
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.text(0.5, 0.5, "No training run completed yet.", ha='center', va='center', fontsize=12)
        plt.tight_layout()
        return fig
        
    actual = plot_data["actual"]
    predicted = plot_data["predicted"]
    
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(actual, label="Actual Curated Traffic (Seasonal)", color="#2c3e50", alpha=0.8, linewidth=2)
    ax.plot(predicted, label="Model Prediction", color="#e74c3c", linestyle="--", linewidth=2)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=15)
    ax.set_xlabel("Time step", fontsize=10)
    ax.set_ylabel("Traffic Intensity", fontsize=10)
    ax.legend(frameon=True, facecolor="white", edgecolor="none")
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    return fig

def make_model_plot(model_type, best=True, expanded=False):
    import matplotlib.pyplot as plt
    plt.close('all')
    figsize = (16, 7) if expanded else (10, 4)
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = {
        "MLP": "#e67e22",
        "LSTM": "#9b59b6",
        "PatchTST": "#2ecc71"
    }
    
    run = pe.get_best_run_for_model(model_type) if best else pe.get_worst_run_for_model(model_type)
    if run and "plot_data" in run:
        data = run["plot_data"]
        title = f"{'Best' if best else 'Worst'} {model_type} Model"
        title += f" | Sensors: {run.get('sensor_id', 'Unknown')} | R²: {run.get('r2', 'N/A')}"
        
        ax.plot(data["actual"], label=f"Actual Curated Traffic", color="#2c3e50", linewidth=2.5, alpha=0.9)
        ax.plot(data["predicted"], label=f"{model_type} Prediction", color=colors.get(model_type, "#e74c3c"), linestyle="--", linewidth=2)
        
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel("Traffic Intensity")
        ax.legend(frameon=True, facecolor="white", edgecolor="none")
        ax.grid(True, linestyle=":", alpha=0.6)
        
        # X-axis ticks
        ticks = range(len(data["timestamps"]))
        ax.set_xticks(ticks[::max(1, len(ticks)//6)])
        ax.set_xticklabels(data["timestamps"][::max(1, len(ticks)//6)], rotation=15, ha="right", fontsize=8)
    else:
        ax.text(0.5, 0.5, f"No runs yet for {model_type}", ha='center', va='center')
        
    plt.tight_layout()
    return fig

def run_mlp_training(sensor_ids, lookback, epochs, batch_size, lr, mlp_loss_function, mlp_activation, mlp_hidden_dim, mlp_layers, progress=gr.Progress(track_tqdm=True)):
    try:
        hidden_dims = [int(mlp_hidden_dim)] * int(mlp_layers)
    except Exception as e:
        return f"Error with hidden layer dimensions: {str(e)}", [], None
        
    err, metrics, plot_data = pe.train_model(
        model_type="MLP",
        sensor_ids=sensor_ids,
        lookback=int(lookback),
        epochs=int(epochs),
        batch_size=int(batch_size),
        lr=float(lr),
        arch_params={
            "hidden_dims": hidden_dims,
            "loss_function": mlp_loss_function,
            "activation": mlp_activation
        }
    )
    
    if err:
        return f"Training failed: {err}", [], None, ""
        
    status = f"Training completed successfully!\nVal MAE: {metrics['mae']}\nVal RMSE: {metrics['rmse']}\nVal R²: {metrics['r2']}\nWall-clock Time: {metrics['time']}s"
    history_table = pe.get_history_table("MLP")
    fig = make_prediction_plot(plot_data, "MLP Predictions vs Actual Curated Traffic")
    suggestion = generate_suggestion("MLP", metrics['r2'], metrics['mae'], int(epochs), int(lookback), float(lr), int(batch_size), {"hidden_dims": hidden_dims})
    
    return status, history_table, fig, suggestion

def run_lstm_training(sensor_ids, lookback, epochs, batch_size, lr, lstm_loss_function, hidden_dim, num_layers, progress=gr.Progress(track_tqdm=True)):
    err, metrics, plot_data = pe.train_model(
        model_type="LSTM",
        sensor_ids=sensor_ids,
        lookback=int(lookback),
        epochs=int(epochs),
        batch_size=int(batch_size),
        lr=float(lr),
        arch_params={
            "hidden_dim": int(hidden_dim), 
            "num_layers": int(num_layers),
            "loss_function": lstm_loss_function
        }
    )
    
    if err:
        return f"Training failed: {err}", [], None, ""
        
    status = f"Training completed successfully!\nVal MAE: {metrics['mae']}\nVal RMSE: {metrics['rmse']}\nVal R²: {metrics['r2']}\nWall-clock Time: {metrics['time']}s"
    history_table = pe.get_history_table("LSTM")
    fig = make_prediction_plot(plot_data, "LSTM Predictions vs Actual Curated Traffic")
    suggestion = generate_suggestion("LSTM", metrics['r2'], metrics['mae'], int(epochs), int(lookback), float(lr), int(batch_size), {"hidden_dim": int(hidden_dim), "num_layers": int(num_layers)})
    
    return status, history_table, fig, suggestion

def run_patchtst_training(sensor_ids, lookback, epochs, batch_size, lr, ptst_loss_function, patch_len, stride, nhead, progress=gr.Progress(track_tqdm=True)):
    if int(lookback) < int(patch_len):
        return f"Lookback window ({lookback}) must be larger than patch length ({patch_len}) to generate patches.", [], None
        
    err, metrics, plot_data = pe.train_model(
        model_type="PatchTST",
        sensor_ids=sensor_ids,
        lookback=int(lookback),
        epochs=int(epochs),
        batch_size=int(batch_size),
        lr=float(lr),
        arch_params={
            "patch_len": int(patch_len), 
            "stride": int(stride), 
            "nhead": int(nhead),
            "loss_function": ptst_loss_function
        }
    )
    
    if err:
        return f"Training failed: {err}", [], None, ""
        
    status = f"Training completed successfully!\nVal MAE: {metrics['mae']}\nVal RMSE: {metrics['rmse']}\nVal R²: {metrics['r2']}\nWall-clock Time: {metrics['time']}s"
    history_table = pe.get_history_table("PatchTST")
    fig = make_prediction_plot(plot_data, "PatchTST Predictions vs Actual Curated Traffic")
    suggestion = generate_suggestion("PatchTST", metrics['r2'], metrics['mae'], int(epochs), int(lookback), float(lr), int(batch_size), {"patch_len": int(patch_len), "stride": int(stride), "nhead": int(nhead)})
    
    return status, history_table, fig, suggestion

def generate_suggestion(mtype, r2, mae, epochs, lookback, lr, batch_size, arch_params):
    import numpy as np
    if np.isnan(r2) or np.isnan(mae):
        return "⚠️ **NaN detected in metrics.** This usually means the learning rate is too high or the model diverged. Try a lower learning rate (e.g. 0.0001)."
    
    suggestions = []
    if r2 < 0.8:
        suggestions.append(f"🔴 **Low R² Score ({r2:.3f})**: The model is struggling to capture the pattern.")
        if epochs < 10:
            suggestions.append(f"- **Epochs**: Too few ({epochs}). Try increasing to 15 or 20 to give the model more time to converge.")
        if lr >= 0.01:
            suggestions.append(f"- **Learning Rate**: High ({lr}). Consider lowering it to 0.001 or 0.0001 for more stable gradient steps.")
        
        if mtype == "MLP":
            if lookback < 24:
                suggestions.append("- **Lookback**: Try increasing the lookback window (> 24) so the MLP can see more historical context.")
            if len(arch_params["hidden_dims"]) < 3:
                suggestions.append("- **Architecture**: Try adding more hidden layers. Shallow networks struggle with complex seasonality.")
            elif arch_params["hidden_dims"][0] < 64:
                suggestions.append("- **Architecture**: Try increasing the nodes per hidden layer (e.g., 64 or 128).")
                
        elif mtype == "LSTM":
            if arch_params["num_layers"] == 1:
                suggestions.append("- **Architecture**: Try increasing the number of LSTM layers to 2 to capture deeper temporal dependencies.")
            if arch_params["hidden_dim"] < 32:
                suggestions.append("- **Architecture**: Try increasing the hidden dimension size (e.g., to 64).")
                
        elif mtype == "PatchTST":
            if arch_params["patch_len"] > lookback // 2:
                suggestions.append("- **Architecture**: Patch length is too large compared to lookback. Try a smaller patch length (e.g., 16 or 8).")
            if arch_params["stride"] >= arch_params["patch_len"]:
                suggestions.append("- **Architecture**: Stride is equal or greater than patch length (no overlap). Try overlapping patches (stride = patch_len // 2).")
            if arch_params["nhead"] < 4:
                suggestions.append("- **Architecture**: Try increasing the number of attention heads to 4 or 8.")
                
    elif r2 < 0.9:
        suggestions.append(f"🟡 **Moderate R² Score ({r2:.3f})**: The model is learning, but could be optimized.")
        suggestions.append("- **Fine-tuning**: Try slightly lowering the learning rate.")
        if batch_size < 32:
            suggestions.append("- **Batch Size**: Try increasing batch size to 32 or 64 for smoother gradients.")
        if epochs < 15:
            suggestions.append("- **Epochs**: Try letting it train for a few more epochs.")
    else:
        suggestions.append(f"🟢 **Excellent R² Score ({r2:.3f})**: The model is performing very well!")
        suggestions.append("- If you want to push it further, try slight tweaks to the learning rate or evaluate it on a different set of sensors.")
        
    return "\n".join(suggestions)

def make_leaderboard_combined_plot(sensor_str=""):
    import matplotlib.pyplot as plt
    plt.close('all')
    fig, ax = plt.subplots(figsize=(16, 6))
    
    colors = {
        "MLP": "#e67e22",
        "LSTM": "#9b59b6",
        "PatchTST": "#2ecc71"
    }
    
    actual_data = None
    runs_to_plot = []
    
    for mtype in ["MLP", "LSTM", "PatchTST"]:
        run = pe.get_best_run_for_model(mtype, sensor_id=sensor_str if sensor_str else None)
        if run and "plot_data" in run:
            r2 = run.get("r2", float('-inf'))
            if r2 >= 0.7:
                runs_to_plot.append((mtype, run["plot_data"], r2))
                if not actual_data:
                    actual_data = run["plot_data"]["actual"]
                    
    if not actual_data:
        actual_data = pe.get_actual_traffic_for_plot(sensor_str)
        
    if not actual_data:
        ax.text(0.5, 0.5, "No traffic data available. Curate the sensors first.", ha='center', va='center', fontsize=14)
        ax.axis('off')
    else:
        ax.plot(actual_data, label="Actual Curated Traffic", color="#2c3e50", linewidth=3, alpha=0.9)
        for mtype, pdata, r2 in runs_to_plot:
            ax.plot(pdata["predicted"], label=f"{mtype} Prediction (R²: {r2:.2f})", color=colors[mtype], linestyle="--", linewidth=2)
            
        title_str = f"Combined Model Predictions vs Actual Traffic"
        if sensor_str:
            title_str += f" (Sensors: {sensor_str})"
        ax.set_title(title_str, fontsize=14, fontweight="bold")
        ax.set_ylabel("Traffic Intensity")
        ax.set_xlabel("Time Steps (Validation Set)")
        ax.legend(frameon=True, facecolor="white", edgecolor="none", fontsize=11)
        ax.grid(True, linestyle=":", alpha=0.6)
        
    plt.tight_layout()
    return fig

def update_leaderboard(target_sensors):
    if not target_sensors or len(target_sensors) == 0:
        best_sensors_str = pe.get_best_overall_sensor_list()
        if best_sensors_str:
            import ast
            try:
                eval_list = ast.literal_eval(best_sensors_str)
                target_sensors = [str(x) for x in eval_list]
            except Exception:
                target_sensors = []
                
    sensor_str = str(target_sensors) if target_sensors else ""
    leaderboard = pe.get_leaderboard_data(sensor_str)
    
    combined_plot = make_leaderboard_combined_plot(sensor_str)
    
    return leaderboard, gr.update(value=target_sensors), combined_plot

def handle_delete_mlp_run(choice_str):
    success = pe.delete_run(choice_str)
    msg = "Successfully deleted run!" if success else "Failed to delete run or invalid choice."
    return msg, pe.get_history_table("MLP"), gr.update(choices=pe.get_model_runs_for_dropdown("MLP"), value=None)

def handle_clear_mlp_runs():
    success = pe.clear_all_runs("MLP")
    msg = "Successfully cleared all MLP runs!" if success else "Failed to clear runs."
    return msg, pe.get_history_table("MLP"), gr.update(choices=pe.get_model_runs_for_dropdown("MLP"))

def handle_delete_lstm_run(choice_str):
    success = pe.delete_run(choice_str)
    msg = "Successfully deleted run!" if success else "Failed to delete run or invalid choice."
    return msg, pe.get_history_table("LSTM"), gr.update(choices=pe.get_model_runs_for_dropdown("LSTM"), value=None)

def handle_clear_lstm_runs():
    success = pe.clear_all_runs("LSTM")
    msg = "Successfully cleared all LSTM runs!" if success else "Failed to clear runs."
    return msg, pe.get_history_table("LSTM"), gr.update(choices=pe.get_model_runs_for_dropdown("LSTM"))

def handle_delete_ptst_run(choice_str):
    success = pe.delete_run(choice_str)
    msg = "Successfully deleted run!" if success else "Failed to delete run or invalid choice."
    return msg, pe.get_history_table("PatchTST"), gr.update(choices=pe.get_model_runs_for_dropdown("PatchTST"), value=None)

def handle_clear_ptst_runs():
    success = pe.clear_all_runs("PatchTST")
    msg = "Successfully cleared all PatchTST runs!" if success else "Failed to clear runs."
    return msg, pe.get_history_table("PatchTST"), gr.update(choices=pe.get_model_runs_for_dropdown("PatchTST"))


# Prepare list of sensors with data for quick selection
sensors_with_data = sensors_full_df[sensors_full_df['color'] != 'gray']
sensor_options = sorted(sensors_with_data['id'].tolist())

def get_curated_sensor_options():
    import glob
    files = glob.glob(os.path.join(engine.CURATED_DIR, "*_seasonal.csv"))
    curated_ids = sorted(list(set(os.path.basename(f).split('_')[0] for f in files)))
    if not curated_ids:
        return sensor_options
    return curated_ids

def select_random_curated_sensors():
    import random
    options = get_curated_sensor_options()
    count = min(5, len(options))
    selected = random.sample(options, count)
    return selected

# CSS for a premium glassmorphic/dark theme vibe
custom_css = """
.gradio-container { font-family: 'Inter', sans-serif !important; }
.header-box { text-align: center; margin-bottom: 25px; padding: 20px; background: linear-gradient(135deg, #2c3e50, #3498db); color: white; border-radius: 10px; box-shadow: 0 4px 15px rgba(0,0,0,0.1); }
.stat-card { padding: 15px; border-radius: 8px; box-shadow: 0 2px 8px rgba(0,0,0,0.05); text-align: center; color: white; }
.card-green { background-color: #2ecc71; }
.card-blue { background-color: #3498db; }
.card-red { background-color: #e74c3c; }
.card-gray { background-color: #95a5a6; }
.map-container { border-radius: 10px; overflow: hidden; box-shadow: 0 4px 12px rgba(0,0,0,0.1); }
#selected-sensors-input { display: none !important; }
"""

# Load About Markdown
try:
    with open("MadridDemoGuide.md", "r") as f:
        about_md = f.read()
except Exception:
    about_md = "MadridDemoGuide.md not found."

# Build Gradio UI
with gr.Blocks(theme=gr.themes.Soft(), css=custom_css) as demo:
    # Hidden input for sharing map click selections
    selected_sensors_input = gr.Textbox(
        elem_id="selected-sensors-input",
        visible=True,
        value=""
    )
    with gr.Row(elem_classes="header-box"):
        with gr.Column():
            gr.Markdown("# Data Curation and Traffic Data Prediction using the Madrid Data Set")
            gr.Markdown("An interactive pipeline for selecting, filtering, and repairing Madrid traffic loop data, followed by advanced deep learning time-series forecasting.")
            gr.HTML("""
            <div style="display: flex; align-items: center; margin-top: 5px;">
                <img src="https://api.visitorbadge.io/api/visitors?path=minervar.Madrid-Traffic-Pipeline&countColor=%23263759" alt="visitor badge"/>
            </div>
            """)
            
    with gr.Tabs():
        # TAB 0: About
        with gr.TabItem("About"):
            gr.Markdown(about_md)
            
        # TAB 1: Map and statistics
        with gr.TabItem("Traffic Quality Map"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Sensor Quality Distribution")
                    with gr.Row():
                        gr.HTML(
                            f"""
                            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 15px;">
                                <div class="stat-card card-green">
                                    <h2 style="margin: 0; font-size: 24px;">{green_count}</h2>
                                    <p style="margin: 0; font-size: 12px;">Green (Perfect)</p>
                                </div>
                                <div class="stat-card card-blue">
                                    <h2 style="margin: 0; font-size: 24px;">{blue_count}</h2>
                                    <p style="margin: 0; font-size: 12px;">Blue (&le; 10% Gaps)</p>
                                </div>
                                <div class="stat-card card-red">
                                    <h2 style="margin: 0; font-size: 24px;">{red_count}</h2>
                                    <p style="margin: 0; font-size: 12px;">Red (&gt; 10% Gaps)</p>
                                </div>
                                <div class="stat-card card-gray">
                                    <h2 style="margin: 0; font-size: 24px;">{gray_count}</h2>
                                    <p style="margin: 0; font-size: 12px;">Gray (No Data)</p>
                                </div>
                            </div>
                            """
                        )
                    gr.Markdown(
                        f"""
                        **Quality Legend**:
                        - **Green** ({green_count}): Complete data (0% issues).
                        - **Blue** ({blue_count}): High quality, minor issues (0% < issues &le; 10%).
                        - **Red** ({red_count}): Low quality, significant issues (issues &gt; 10%).
                        - **Gray** ({gray_count}): Sensor coordinates exist but no data shard available.
                        """
                    )
                with gr.Column(scale=3, elem_classes="map-container"):
                    gr.HTML(value=map_html_cache, label="Madrid Traffic Quality Map")
                    
        # TAB 2: Curation comparisons
        with gr.TabItem("Data Curation & Imputation"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Select Sensors to Curate")
                    sensor_dropdown = gr.Dropdown(
                        choices=sensor_options,
                        multiselect=True,
                        max_choices=5,
                        allow_custom_value=True,
                        label="Select up to 5 sensors for curation:",
                        info="Select by clicking the map or searching choices."
                    )
                    selected_preview = gr.Dataframe(
                        headers=["Sensor ID", "Name", "District", "Type", "Missing Pct", "Quality"],
                        datatype=["str", "str", "str", "str", "number", "str"],
                        label="Selected Sensors Comparison Table",
                        interactive=False,
                        wrap=True,
                        value=pd.DataFrame(columns=["Sensor ID", "Name", "District", "Type", "Missing Pct", "Quality"])
                    )
                    curate_btn = gr.Button("Apply Curation Methods", variant="primary")
                    status_output = gr.Textbox(
                        label="Imputation Status",
                        placeholder="Curation logs will appear here...",
                        interactive=False,
                        lines=10
                    )
                with gr.Column(scale=3):
                    gr.Markdown("### Imputation Visualizer")
                    gr.Markdown("*Note: The plots display a representative slice of the first selected sensor's timeline to visually compare predictions.*")
                    plot_output = gr.Plot(label="Original vs. Curated Profiles")
                    
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Curation Metrics & Summary Table")
                    stats_table = gr.Dataframe(
                        headers=[
                            "Sensor ID", 
                            "Imputed Gaps", 
                            "Replaced Outliers", 
                            "Max Consecutive Gap", 
                            "Raw Variance", 
                            "FFill (ΔVar / MAE)", 
                            "Interpolation (ΔVar / MAE)", 
                            "Seasonal (ΔVar / MAE)"
                        ],
                        datatype=["str", "str", "str", "number", "number", "str", "str", "str"],
                        label="Statistical Comparison Table",
                        wrap=True
                    )

        # TAB 3: MLP Model Tuning
        with gr.TabItem("MLP Model Tuning"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### MLP Sidebar Configuration")
                    mlp_sensor = gr.Dropdown(
                        choices=get_curated_sensor_options(),
                        value=get_curated_sensor_options()[:5] if get_curated_sensor_options() else ["10011"],
                        multiselect=True,
                        max_choices=5,
                        label="Select Sensors to Train (up to 5)",
                        interactive=True
                    )
                    mlp_random_btn = gr.Button("Select Random Curated Sensors")
                    mlp_lookback_preset = gr.Dropdown(
                        choices=["1 Hour (4 steps)", "1 Day (96 steps)", "1 Week (672 steps)", "Custom Steps"],
                        value="1 Day (96 steps)",
                        label="How much history should the model remember?"
                    )
                    mlp_lookback_steps = gr.Number(
                        value=96,
                        precision=0,
                        label="Lookback Steps"
                    )
                    mlp_lr = gr.Slider(
                        minimum=0.0001,
                        maximum=0.1,
                        step=0.0001,
                        value=0.01,
                        label="Learning Rate"
                    )
                    mlp_epochs = gr.Slider(
                        minimum=1,
                        maximum=30,
                        step=1,
                        value=5,
                        label="Training Epochs"
                    )
                    mlp_batch = gr.Slider(
                        minimum=8,
                        maximum=256,
                        step=8,
                        value=32,
                        label="Batch Size"
                    )
                    mlp_loss_function = gr.Dropdown(
                        choices=["MSE", "MAE", "Huber", "Asymmetric MSE"],
                        value="MSE",
                        label="Loss Function"
                    )
                    mlp_activation = gr.Dropdown(
                        choices=["ReLU", "GELU", "Sigmoid"],
                        value="ReLU",
                        label="MLP Activation Function"
                    )
                    mlp_hidden_dim = gr.Number(
                        value=64,
                        precision=0,
                        label="Nodes per Hidden Layer"
                    )
                    mlp_layers = gr.Slider(
                        minimum=1,
                        maximum=5,
                        step=1,
                        value=2,
                        label="Number of Hidden Layers"
                    )
                    with gr.Row():
                        mlp_train_btn = gr.Button("Train MLP Model", variant="primary")
                        mlp_cancel_btn = gr.Button("Cancel Training", variant="stop")
                    mlp_status = gr.Textbox(
                        label="MLP Training Logs",
                        placeholder="Metrics will display here...",
                        interactive=False,
                        lines=5
                    )
                    mlp_suggestion = gr.Markdown("### Improvement Suggestion\n*(Suggestions will appear here after training)*")
                with gr.Column(scale=3):
                    gr.Markdown("### MLP Prediction Visualization")
                    mlp_plot = gr.Plot(label="Actual vs. MLP Prediction")
                    gr.Markdown("### Live Training Log Table")
                    mlp_history_table = gr.Dataframe(
                        headers=["Run #", "Sensors", "Lookback Steps", "Epochs", "Batch Size", "Learning Rate", "Hidden Architecture", "Processing Time (s)", "Val MAE", "Val RMSE", "Val R² Score"],
                        datatype=["str", "str", "number", "number", "number", "number", "str", "number", "number", "number", "number"],
                        label="MLP Run History",
                        wrap=True,
                        value=pe.get_history_table("MLP")
                    )
                    gr.Markdown("### Manage MLP Runs")
                    with gr.Row():
                        mlp_delete_dropdown = gr.Dropdown(choices=pe.get_model_runs_for_dropdown("MLP"), label="Select a run to delete")
                        mlp_delete_btn = gr.Button("🗑️ Delete Selected Run", variant="stop")
                        mlp_clear_btn = gr.Button("💣 Clear All MLP Runs", variant="stop")
                        mlp_delete_status = gr.Textbox(label="Status", interactive=False)

        # TAB 4: LSTM Model Tuning
        with gr.TabItem("LSTM Model Tuning"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### LSTM Sidebar Configuration")
                    lstm_sensor = gr.Dropdown(
                        choices=get_curated_sensor_options(),
                        value=get_curated_sensor_options()[:5] if get_curated_sensor_options() else ["10011"],
                        multiselect=True,
                        max_choices=5,
                        label="Select Sensors to Train (up to 5)",
                        interactive=True
                    )
                    lstm_random_btn = gr.Button("Select Random Curated Sensors")
                    lstm_lookback_preset = gr.Dropdown(
                        choices=["1 Hour (4 steps)", "1 Day (96 steps)", "1 Week (672 steps)", "Custom Steps"],
                        value="1 Day (96 steps)",
                        label="How much history should the model remember?"
                    )
                    lstm_lookback_steps = gr.Number(
                        value=96,
                        precision=0,
                        label="Lookback Steps"
                    )
                    lstm_lr = gr.Slider(
                        minimum=0.0001,
                        maximum=0.1,
                        step=0.0001,
                        value=0.01,
                        label="Learning Rate"
                    )
                    lstm_epochs = gr.Slider(
                        minimum=1,
                        maximum=30,
                        step=1,
                        value=5,
                        label="Training Epochs"
                    )
                    lstm_batch = gr.Slider(
                        minimum=8,
                        maximum=256,
                        step=8,
                        value=32,
                        label="Batch Size"
                    )
                    lstm_loss_function = gr.Dropdown(
                        choices=["MSE", "MAE", "Huber", "Asymmetric MSE"],
                        value="MSE",
                        label="Loss Function"
                    )
                    lstm_hidden_dim = gr.Number(
                        value=64,
                        precision=0,
                        label="Hidden State Dimension"
                    )
                    lstm_layers = gr.Slider(
                        minimum=1,
                        maximum=5,
                        step=1,
                        value=2,
                        label="Number of Stacked Layers"
                    )
                    with gr.Row():
                        lstm_train_btn = gr.Button("Train LSTM Model", variant="primary")
                        lstm_cancel_btn = gr.Button("Cancel Training", variant="stop")
                    lstm_status = gr.Textbox(
                        label="LSTM Training Logs",
                        placeholder="Metrics will display here...",
                        interactive=False,
                        lines=5
                    )
                    lstm_suggestion = gr.Markdown("### Improvement Suggestion\n*(Suggestions will appear here after training)*")
                with gr.Column(scale=3):
                    gr.Markdown("### LSTM Prediction Visualization")
                    lstm_plot = gr.Plot(label="Actual vs. LSTM Prediction")
                    gr.Markdown("### Live Training Log Table")
                    lstm_history_table = gr.Dataframe(
                        headers=["Run #", "Sensors", "Lookback Steps", "Epochs", "Batch Size", "Learning Rate", "Hidden & Stacked Layers", "Processing Time (s)", "Val MAE", "Val RMSE", "Val R² Score"],
                        datatype=["str", "str", "number", "number", "number", "number", "str", "number", "number", "number", "number"],
                        label="LSTM Run History",
                        wrap=True,
                        value=pe.get_history_table("LSTM")
                    )
                    gr.Markdown("### Manage LSTM Runs")
                    with gr.Row():
                        lstm_delete_dropdown = gr.Dropdown(choices=pe.get_model_runs_for_dropdown("LSTM"), label="Select a run to delete")
                        lstm_delete_btn = gr.Button("🗑️ Delete Selected Run", variant="stop")
                        lstm_clear_btn = gr.Button("💣 Clear All LSTM Runs", variant="stop")
                        lstm_delete_status = gr.Textbox(label="Status", interactive=False)

        # TAB 5: PatchTST Model Tuning
        with gr.TabItem("PatchTST Model Tuning"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### PatchTST Sidebar Configuration")
                    ptst_sensor = gr.Dropdown(
                        choices=get_curated_sensor_options(),
                        value=get_curated_sensor_options()[:5] if get_curated_sensor_options() else ["10011"],
                        multiselect=True,
                        max_choices=5,
                        label="Select Sensors to Train (up to 5)",
                        interactive=True
                    )
                    ptst_random_btn = gr.Button("Select Random Curated Sensors")
                    ptst_lookback_preset = gr.Dropdown(
                        choices=["1 Hour (4 steps)", "1 Day (96 steps)", "1 Week (672 steps)", "Custom Steps"],
                        value="1 Day (96 steps)",
                        label="How much history should the model remember?"
                    )
                    ptst_lookback_steps = gr.Number(
                        value=96,
                        precision=0,
                        label="Lookback Steps"
                    )
                    ptst_lr = gr.Slider(
                        minimum=0.0001,
                        maximum=0.1,
                        step=0.0001,
                        value=0.01,
                        label="Learning Rate"
                    )
                    ptst_epochs = gr.Slider(
                        minimum=1,
                        maximum=30,
                        step=1,
                        value=5,
                        label="Training Epochs"
                    )
                    ptst_batch = gr.Slider(
                        minimum=8,
                        maximum=256,
                        step=8,
                        value=32,
                        label="Batch Size"
                    )
                    ptst_loss_function = gr.Dropdown(
                        choices=["MSE", "MAE", "Huber", "Asymmetric MSE"],
                        value="MSE",
                        label="Loss Function"
                    )
                    ptst_patch_len = gr.Number(
                        value=16,
                        precision=0,
                        label="Patch Length"
                    )
                    ptst_stride = gr.Number(
                        value=8,
                        precision=0,
                        label="Patch Stride"
                    )
                    ptst_nhead = gr.Dropdown(
                        choices=[2, 4, 8, 16],
                        value=4,
                        label="Number of Attention Heads"
                    )
                    with gr.Row():
                        ptst_train_btn = gr.Button("Train PatchTST Model", variant="primary")
                        ptst_cancel_btn = gr.Button("Cancel Training", variant="stop")
                    ptst_status = gr.Textbox(
                        label="PatchTST Training Logs",
                        placeholder="Metrics will display here...",
                        interactive=False,
                        lines=5
                    )
                    ptst_suggestion = gr.Markdown("### Improvement Suggestion\n*(Suggestions will appear here after training)*")
                with gr.Column(scale=3):
                    gr.Markdown("### PatchTST Prediction Visualization")
                    ptst_plot = gr.Plot(label="Actual vs. PatchTST Prediction")
                    gr.Markdown("### Live Training Log Table")
                    ptst_history_table = gr.Dataframe(
                        headers=["Run #", "Sensors", "Lookback Steps", "Epochs", "Batch Size", "Learning Rate", "Patch/Stride/Heads", "Processing Time (s)", "Val MAE", "Val RMSE", "Val R² Score"],
                        datatype=["str", "str", "number", "number", "number", "number", "str", "number", "number", "number", "number"],
                        label="PatchTST Run History",
                        wrap=True,
                        value=pe.get_history_table("PatchTST")
                    )
                    gr.Markdown("### Manage PatchTST Runs")
                    with gr.Row():
                        ptst_delete_dropdown = gr.Dropdown(choices=pe.get_model_runs_for_dropdown("PatchTST"), label="Select a run to delete")
                        ptst_delete_btn = gr.Button("🗑️ Delete Selected Run", variant="stop")
                        ptst_clear_btn = gr.Button("💣 Clear All PatchTST Runs", variant="stop")
                        ptst_delete_status = gr.Textbox(label="Status", interactive=False)

        # TAB 6: Model Comparison Leaderboard
        with gr.TabItem("Model Comparison Leaderboard", visible=not getattr(engine, "IS_HF_SPACE", False)):
            with gr.Row():
                with gr.Column():
                    gr.Markdown("### Model Comparison Leaderboard Matrix")
                    leaderboard_filter = gr.Dropdown(
                        choices=sensor_options,
                        value=[],
                        multiselect=True,
                        label="Filter Leaderboard by Sensors (Select identical workload for comparison)"
                    )
                    leaderboard_btn = gr.Button("Refresh Comparison Leaderboard", variant="primary")
                    leaderboard_table = gr.Dataframe(
                        headers=["Model Type", "Sensors", "Optimal Hyperparameters", "Total Processing Time (s)", "Best MAE", "Best RMSE", "Best R² Score", "Worst MAE", "Worst RMSE", "Worst R² Score"],
                        datatype=["str", "str", "str", "number", "number", "number", "number", "number", "number", "number"],
                        label="Model Comparison Matrix",
                        interactive=False,
                        wrap=True
                    )
                    
                    gr.Markdown("### Combined Prediction Curves vs Actual Traffic")
                    leaderboard_bar_chart = gr.Plot(label="Combined Predictions Chart")
                    
                    gr.Markdown("### Individual Model Diagnostics")
                    gr.Markdown("Select a model to view magnified charts comparing its Best and Worst training runs.")
                    with gr.Row():
                        view_mlp_btn = gr.Button("📊 View MLP Best & Worst", variant="secondary")
                        view_lstm_btn = gr.Button("📊 View LSTM Best & Worst", variant="secondary")
                        view_ptst_btn = gr.Button("📊 View PatchTST Best & Worst", variant="secondary")
                            
                    with gr.Column(visible=False) as modal_view:
                        gr.Markdown("### 🔍 Magnified Plot View (Best vs Worst Comparison)")
                        modal_plot_best = gr.Plot()
                        modal_plot_worst = gr.Plot()
                        close_modal_btn = gr.Button("❌ Close Magnified View", variant="stop")

    # Synchronize map selection to dropdown selection
    def on_map_textbox_change(text_val):
        if not text_val:
            return []
        return text_val.split(',')

    selected_sensors_input.change(
        fn=on_map_textbox_change,
        inputs=[selected_sensors_input],
        outputs=[sensor_dropdown]
    )

    # Synchronize dropdown selection back to map selection
    def on_dropdown_change(selected_list):
        if not selected_list:
            return ""
        return ",".join(selected_list)

    sensor_dropdown.change(
        fn=on_dropdown_change,
        inputs=[sensor_dropdown],
        outputs=[selected_sensors_input]
    )

    # Update preview table when dropdown changes
    sensor_dropdown.change(
        fn=update_selected_preview,
        inputs=[sensor_dropdown],
        outputs=[selected_preview]
    )

    curate_btn.click(
        fn=run_curation_for_sensors,
        inputs=[sensor_dropdown],
        outputs=[status_output, stats_table, plot_output, mlp_sensor, lstm_sensor, ptst_sensor]
    )

    # --- Prediction Tab Presets Connections ---
    mlp_lookback_preset.change(
        fn=update_lookback_preset,
        inputs=[mlp_lookback_preset, mlp_lookback_steps],
        outputs=[mlp_lookback_steps]
    )
    lstm_lookback_preset.change(
        fn=update_lookback_preset,
        inputs=[lstm_lookback_preset, lstm_lookback_steps],
        outputs=[lstm_lookback_steps]
    )
    ptst_lookback_preset.change(
        fn=update_lookback_preset,
        inputs=[ptst_lookback_preset, ptst_lookback_steps],
        outputs=[ptst_lookback_steps]
    )

    # --- Random Curated Buttons Connections ---
    mlp_random_btn.click(
        fn=select_random_curated_sensors,
        inputs=[],
        outputs=[mlp_sensor]
    )
    lstm_random_btn.click(
        fn=select_random_curated_sensors,
        inputs=[],
        outputs=[lstm_sensor]
    )
    ptst_random_btn.click(
        fn=select_random_curated_sensors,
        inputs=[],
        outputs=[ptst_sensor]
    )

    # --- Train Triggers ---
    mlp_event = mlp_train_btn.click(
        fn=run_mlp_training,
        inputs=[mlp_sensor, mlp_lookback_steps, mlp_epochs, mlp_batch, mlp_lr, mlp_loss_function, mlp_activation, mlp_hidden_dim, mlp_layers],
        outputs=[mlp_status, mlp_history_table, mlp_plot, mlp_suggestion]
    )
    mlp_cancel_btn.click(fn=None, inputs=None, outputs=None, cancels=[mlp_event])
    
    lstm_event = lstm_train_btn.click(
        fn=run_lstm_training,
        inputs=[lstm_sensor, lstm_lookback_steps, lstm_epochs, lstm_batch, lstm_lr, lstm_loss_function, lstm_hidden_dim, lstm_layers],
        outputs=[lstm_status, lstm_history_table, lstm_plot, lstm_suggestion]
    )
    lstm_cancel_btn.click(fn=None, inputs=None, outputs=None, cancels=[lstm_event])
    
    ptst_event = ptst_train_btn.click(
        fn=run_patchtst_training,
        inputs=[ptst_sensor, ptst_lookback_steps, ptst_epochs, ptst_batch, ptst_lr, ptst_loss_function, ptst_patch_len, ptst_stride, ptst_nhead],
        outputs=[ptst_status, ptst_history_table, ptst_plot, ptst_suggestion]
    )
    ptst_cancel_btn.click(fn=None, inputs=None, outputs=None, cancels=[ptst_event])

    # --- Delete Triggers ---
    mlp_delete_btn.click(
        fn=handle_delete_mlp_run,
        inputs=[mlp_delete_dropdown],
        outputs=[mlp_delete_status, mlp_history_table, mlp_delete_dropdown]
    )
    mlp_clear_btn.click(
        fn=handle_clear_mlp_runs,
        inputs=[],
        outputs=[mlp_delete_status, mlp_history_table, mlp_delete_dropdown]
    )
    
    lstm_delete_btn.click(
        fn=handle_delete_lstm_run,
        inputs=[lstm_delete_dropdown],
        outputs=[lstm_delete_status, lstm_history_table, lstm_delete_dropdown]
    )
    lstm_clear_btn.click(
        fn=handle_clear_lstm_runs,
        inputs=[],
        outputs=[lstm_delete_status, lstm_history_table, lstm_delete_dropdown]
    )
    
    ptst_delete_btn.click(
        fn=handle_delete_ptst_run,
        inputs=[ptst_delete_dropdown],
        outputs=[ptst_delete_status, ptst_history_table, ptst_delete_dropdown]
    )
    ptst_clear_btn.click(
        fn=handle_clear_ptst_runs,
        inputs=[],
        outputs=[ptst_delete_status, ptst_history_table, ptst_delete_dropdown]
    )
    
    selected_sensors_input.change(
        fn=update_leaderboard,
        inputs=[selected_sensors_input],
        outputs=[leaderboard_table, leaderboard_filter, leaderboard_bar_chart]
    )
    
    mlp_event.then(
        fn=update_leaderboard,
        inputs=[selected_sensors_input],
        outputs=[leaderboard_table, leaderboard_filter, leaderboard_bar_chart]
    )
    
    lstm_event.then(
        fn=update_leaderboard,
        inputs=[selected_sensors_input],
        outputs=[leaderboard_table, leaderboard_filter, leaderboard_bar_chart]
    )
    
    ptst_event.then(
        fn=update_leaderboard,
        inputs=[selected_sensors_input],
        outputs=[leaderboard_table, leaderboard_filter, leaderboard_bar_chart]
    )
    
    # --- Leaderboard Refresh Trigger ---
    leaderboard_btn.click(
        fn=update_leaderboard,
        inputs=[leaderboard_filter],
        outputs=[leaderboard_table, leaderboard_filter, leaderboard_bar_chart]
    )
    
    # --- Modal Expand Triggers ---
    def expand_plot(mtype):
        return gr.update(visible=True), make_model_plot(mtype, best=True, expanded=True), make_model_plot(mtype, best=False, expanded=True)
        
    view_mlp_btn.click(fn=lambda: expand_plot("MLP"), inputs=[], outputs=[modal_view, modal_plot_best, modal_plot_worst])
    view_lstm_btn.click(fn=lambda: expand_plot("LSTM"), inputs=[], outputs=[modal_view, modal_plot_best, modal_plot_worst])
    view_ptst_btn.click(fn=lambda: expand_plot("PatchTST"), inputs=[], outputs=[modal_view, modal_plot_best, modal_plot_worst])
    
    close_modal_btn.click(fn=lambda: gr.update(visible=False), inputs=[], outputs=[modal_view])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
