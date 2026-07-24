# Madrid Traffic AI Pipeline

This repository runs a data curation and traffic prediction pipeline on the Madrid Traffic dataset. It provides an interactive web UI built with Gradio for data cleaning, visualization, and model tuning.

## Getting the Datasets
To keep this repository lightweight, the raw CSV datasets are not included. 
You can download the original datasets and shards from the Hugging Face Space repository:
👉 **[Hugging Face Repo - SensorDatasets](https://huggingface.co/spaces/minervar/Madrid-Traffic-Pipeline/tree/main/SensorDatasets)**

Once downloaded, place them in a folder named `SensorDatasets/` at the root of this project to run the pipeline locally.

## Instructions
1. Install dependencies: `pip install -r requirements.txt`
2. Run the application: `python app.py` (or execute `start.sh`)
3. Navigate to the **Data Curation & Imputation** tab to visualize sensor quality and fill missing data using Forward Fill, Interpolation, or Seasonal imputation.
4. Navigate to the **Model Tuning** tabs to train Multi-Layer Perceptrons (MLPs), LSTMs, or PatchTST models on the curated data.
5. Compare model performances on the **Leaderboard**.
