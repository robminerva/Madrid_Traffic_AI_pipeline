# Madrid Traffic AI Prediction Dashboard: Theoretical and Practical Guide

Welcome to the companion guide for the Madrid Traffic Predictive Pipeline demo. Use the index below to navigate between different phases of the session or use the "Back to Top" links to return here.

# Table of Contents

- Table of Contents
  
  - [1. Objectives and approach](#1-objectives-and-approach)
  
  - [2. Traffic Quality Maps and Data Structure](#2-traffic-quality-maps-and-data-structure)
  
  - [3. Data Curation and Imputation Pipeline](#3-data-curation-and-imputation-pipeline)
  
  - [4. Demo Execution and Validation Strategy](#4-demo-execution-and-validation-strategy)
  
  - [5. MLP Model Tuning (Baseline)](#5-mlp-model-tuning-baseline)
  
  - [6. LSTM Model Tuning (Recurrent Sequence)](#6-lstm-model-tuning-recurrent-sequence)
  
  - [7. PatchTST Model Tuning (State-of-the-Art Transformer)](#7-patchtst-model-tuning-state-of-the-art-transformer)
  
  - [8. Some Additional Hints to tune the models](#8-some-additional-hints-to-tune-the-models)
  
  - [9. Global Evaluation and Comparative Results](#9-global-evaluation-and-comparative-results)

---

# 1. Objectives and approach

The purpose of this example is to introduce attendees to the fundamental concepts and practical considerations involved in the complete workflow of **selecting data**, **curating datasets**, and **tuning AI models**. Rather than presenting these activities in the abstract, the example is designed as a concrete, navigable path through the methodological and technical decisions that shape the development of an AI solution. The broader objective is to expose participants to the inherent complexity of this process and to highlight why careful data selection, rigorous curation, and systematic model tuning are indispensable for producing reliable results.

To anchor the discussion in a real‑world context, we rely on the **Madrid Smart City Open Infrastructure**, an initiative that provides an exceptionally rich collection of well‑maintained datasets. These datasets span multiple domains—traffic intensity, pollution, mobility, and environmental conditions—making Madrid an ideal case study for illustrating the challenges and opportunities of data‑driven modeling. For the purposes of this example, we focus specifically on **traffic intensity data**, both because of its availability and because it lends itself naturally to time‑series prediction tasks.

> Madrid operates more than 4,000 traffic sensors distributed across the metropolitan area. These sensors collect data in real time, and the city publishes the aggregated results in monthly CSV files. Each record includes a sensor identifier, a timestamp, the measured traffic intensity, and additional metadata. In this context, **Traffic Intensity** (Intensidad) represents the number of vehicles passing a sensor during a 15‑minute interval. Importantly, the dataset expresses this value as a standardized flow rate in **vehicles per hour (veh/h)**: the raw count is multiplied by four to normalize the measurement. This detail is not merely technical; it illustrates a recurring issue in large‑scale data work—**the need to understand and reconcile heterogeneous measurement conventions**, a theme that will reappear throughout the example.

Traffic intensity serves as the central variable of interest in our analysis. The goal is to retrieve and curate sensor data and use it to train and validate  AI models capable of predicting future traffic intensity values with the highest possible **accuracy**. 

> In this context, accuracy refers to how closely the model’s predicted traffic intensity values align with the observed data, a notion we will quantify through specific mathematical error metrics.

To make the exercise manageable within the constraints of a live session, we have pre‑downloaded a complete dataset for **September through December 2025**. During the example, we will select a small subset of sensors, curate their data, and use the observations from **September to November** to train one or more predictive models. We will then evaluate the performance of these models by testing them on the **unseen December 2025 data**. This setup allows us to demonstrate the full modeling cycle—from data ingestion to accuracy assessment—without requiring excessive computation or time.

> In a more extensive study, the next logical step would be to use the trained models to forecast traffic intensity for January 2026 or later. However, it is important to note that predictive accuracy generally decreases as the forecast horizon moves further away from the training period. Moreover, a full year of historical data typically yields more robust models, especially for variables influenced by seasonal patterns. For pedagogical reasons, we deliberately limit the scope to accuracy assessment on December data.

The size of the dataset is appropriate for our purposes: it is neither so large as to require excessive computational resources nor so small as to produce unstable models or unreliable predictions. This balance allows us to compare **multiple AI models** under identical conditions and to observe how different modeling approaches behave, along with the specific insights and limitations each one introduces. The selected models span a broad methodological spectrum, ranging from **MLP** (Multilayer Perceptron) and **LSTM** (Long Short‑Term Memory networks) to more recent transformer‑based architectures for time‑series forecasting, such as **PatchTST**.

> A final methodological note concerns the nature of traffic itself. Traffic patterns exhibit strong regularities—daily rush hours, weekly cycles, and location‑specific behaviors—but they are also sensitive to external factors such as weather, holidays, and special events. December, in particular, is atypical due to holiday‑related fluctuations. A more comprehensive predictive system would incorporate **weather variables**, **seasonal effects**, and possibly additional contextual information. For educational clarity, we intentionally avoid these complexities and focus instead on the core principles of data preparation and model construction.

# 2. Traffic Quality Maps and Data Structure

This section matches the **Traffic Quality Maps** tab. It covers spatial auditing of sensors and basic time-series foundations.

### Sensor Data Integrity Classifications

Sensors across the Madrid metropolitan grid are audited and color-coded based on the percentage of data issues (missing entries, corrupted values) present in their records:

* 🟢 **Green (3202 Sensors):** Complete data. Absolutely pristine stream containing 0% issues.
* 🔵 **Blue (1168 Sensors):** High quality. Robust stream displaying minor issues ($0\% < \text{issues} \le 10\%$).
* 🔴 **Red (426 Sensors):** Low quality. Highly fragmented stream with significant issues ($\text{issues} > 10\%$).
* ⚪ **Gray (228 Sensors):** Missing payload. Sensor coordinates exist within the city GIS framework, but no underlying data shard is currently available.

### Open Local Source Data Archive

To inspect a raw CSV data file directly with the students, open a terminal or file explorer window at this target directory:
📁 `/home/robertom/Programs/AntiGravitySw/Madrid/SensorDatasets/shards`

### Inside a Raw Data Shard

Each individual sensor file tracks observations recorded at strict **15-minute intervals**. The core schema consists of:

* `Timestamp`: Canonical Date-Time key tracking the 15-minute block.
* `Traffic Intensity`: Volumetric count of unique vehicles passing the loop detector.
* `Average Speed`: The harmonic mean speed of the vehicles (km/h).
* `Error Flags / Presence of Errors`: Binary/categorical markers indicating transmission dropouts or hardware anomalies.

> **Formula:** For a given set of $n$ numbers ($x_1, x_2, \dots, x_n$), the harmonic mean ($H$) is defined as the total number of observations ($n$) divided by the sum of the reciprocals of those observations:
> 
> $$
> H = \frac{n}{\sum_{i=1}^{n} \frac{1}{x_i}} = \frac{n}{\frac{1}{x_1} + \frac{1}{x_2} + \dots + \frac{1}{x_n}}
> $$



### Brief Introduction to Time Series

A time series is a chronologically ordered sequence of data points recorded at a constant sampling frequency ($15\text{ mins}$ in this context). Unlike classical tabular datasets where samples are assumed to be Independent and Identically Distributed (I.I.D.), time-series observations are heavily dependent on their historical path (**temporal autocorrelation**). Tomorrow's morning rush hour traffic depends highly on this morning's traffic profile.

[Back to Top](#presentation-index)

---

# 3. Data Curation and Imputation Pipeline

This section relates to the **Data Curation and Imputation** tab. Raw data cannot be directly injected into deep learning models; it must first be cleansed and regularized.

This is an example of ill‑formed data that requires analysis (and possibly cleaning) before it can be used.”

![DataExample.png](/home/robertom/Programs/DemoMadrid/images/DataExample.png)

### Outliers Elimination

- **Why:** Failed inductive loops, traffic accidents, or system reboots can generate non‑physical spikes in the data (for example, zero speed during free‑flow conditions or volume counts exceeding the physical capacity of a lane). If left uncorrected, these anomalies distort the learning process, causing neural networks to adjust their weights in an attempt to fit noise rather than meaningful patterns.

- **How:** Extreme values that fall outside acceptable statistical thresholds—typically those with a **Z‑score greater than 3**—or that violate hard physical limits are detected and removed. These entries are replaced with a missing‑value marker (`NaN`), which will later be handled through imputation.

> **What is a Z‑score?**
> 
> A **Z‑score** (also called a *standard score*) measures how many standard deviations a data point is from the mean of the distribution.
> 
> Formally:
> 
> 
> 
> $$
> Z = \frac{x - \mu}{\sigma}
> $$
> 
> Where:
> 
> - \( x \) = the observed value  
> - \( \mu \) = the mean of the dataset  
> - \( \sigma \) = the standard deviation  
> 
> A value with \( |Z| > 3 \) is typically considered an outlier in many practical applications.



### The Imputation Mechanisms

What to do with the missing or ill-formed data? There are three major techniques to reconstruct data: 

    Forward Filling (Stable Flatline)
    Value |--------•_________________
          |        |<- Gaps Filled ->
          +-----------------------------> Time
    
    Linear Interpolation (Proportional Incline)
    Value |--------•   
          |         \  <- Inclined Line
          |          \•____________
          +-----------------------------> Time

1. **Forward Filling (`ffill`):** Takes the last valid known observation before the dropout occurred and carries it forward continuously across the gap. It visualizes as a flat, horizontal line.
2. **Linear Interpolation:** Draws a straight mathematical trajectory directly connecting the last valid data point before the gap to the first valid data point after the gap. It visualizes as an inclined line mapping a linear transition.
3. **Seasonal Imputation:** For extensive block dropouts (e.g., hours or entire days), linear paths fail. This method pulls the historical trend profile from an equivalent historical cycle, such as extracting the exact time window from the *same day of the previous week*.

### Methodological Evaluation Matrix

| Strategy                 | Pros                                                          | Cons                                                                            | Ideal Use Case                                                        |
|:------------------------ |:------------------------------------------------------------- |:------------------------------------------------------------------------------- |:--------------------------------------------------------------------- |
| **Forward Filling**      | Computationally instant; preserves sudden state values.       | Creates artificial plateaus; zero awareness of real evolutionary trends.        | Micro-gaps (1-2 steps max) where traffic hasn't changed.              |
| **Linear Interpolation** | Creates smooth, natural transitions between known boundaries. | Cannot model non-linear traffic changes or multi-hour peak curves.              | Short intervals (under an hour) during gradual transitions.           |
| **Seasonal Imputation**  | Preserves complex daily patterns and rush-hour variations.    | Fails if the historical day had unique anomalies (e.g., a holiday or accident). | Large multi-hour data gaps where systemic patterns must be preserved. |

Here a simple figure representing the FF and Linear Interpolation 

![Traffic Data Interpolation Chart](/home/robertom/Programs/DemoMadrid/images/Padding.jpeg)

### Statistical Comparison Table: Metrics Explained

To evaluate which imputation method performed best across different sensor failure types, we use the following statistical breakdown:

| Metric                         | Description                                                                                                                           |
|:------------------------------ |:------------------------------------------------------------------------------------------------------------------------------------- |
| **Sensor ID**                  | The unique hardware identifier for the inductive loop on the Madrid grid.                                                             |
| **Imputed Gaps**               | The total count of missing 15-minute data blocks that had to be artificially filled.                                                  |
| **Replaced Outliers**          | The number of anomalous or impossible readings (e.g., hardware errors) that were stripped and overwritten.                            |
| **Max Consecutive Gap**        | The longest continuous stretch of missing data. This defines the severity of the blackout and dictates which methods will fail.       |
| **Raw Variance**               | The natural spread and volatility of the traffic data before any imputation was applied.                                              |
| **FFill (ΔVar / MAE)**         | Forward Fill performance. Measures how much the method altered the original variance ($\Delta$Var) and its Mean Absolute Error (MAE). |
| **Interpolation (ΔVar / MAE)** | Linear Interpolation performance ($\Delta$Var / MAE).                                                                                 |
| **Seasonal (ΔVar / MAE)**      | Seasonal Imputation performance ($\Delta$Var / MAE). Usually the most accurate for high *Max Consecutive Gaps*.                       |

> ΔVar tells you whether the method artificially smooths or inflates the natural variability of the traffic signal.
> 
> MAE tells you how close the imputed values are to the real ones.
> 
> **MAE (Mean Absolute Error)** measures the average absolute difference between the imputed values and the true observed values.  
> You compute MAE only on the positions where you artificially created missing values, because those are the only places where the original “ground truth” is still known.
> 
> Formally:
> 
> $$
> {MAE} = \frac{1}{N} \sum_{i=1}^{N} \left| x_i^{\text{true}} - x_i^{\text{imputed}} \right|
> $$

> Where:
> 
> - \( x_i^{\text{true}} \) = the original value before removal  
> - \( x_i^{\text{imputed}} \) = the value produced by the imputation method  
> - \( N \) = number of artificially removed points (the evaluation set)

[Back to Top](#presentation-index)

---

# 4. Demo Execution and Validation Strategy

A Brief recap:

* **Total Horizon:** 4 Months of historical Madrid traffic records (September 1st to December 31st, 2025).
* **Training Window:** 3 Months (September, October, November 2025) used to tune internal neural weights.
* **Validation Window:** 1 Month (December 2025) used to test how well the model generalizes to unseen data.

> ⚠️ **Pedagogical Note for the Audience:**
> Validating predictions against December traffic is notoriously complex. Holiday shopping behavior, school closures, winter weather anomalies, and the unique Christmas-to-New-Year lull completely break standard seasonal cycles. This challenge highlights the real-world difficulty of deploying time-series models across structural shifts.

[Back to Top](#presentation-index)

---

# 5. MLP Model Tuning (Baseline)

This section matches the **MLP Model Tuning** tab.

### ### Architectural Recap

The Multi-Layer Perceptron (MLP) is the foundational architecture of artificial neural networks. It is a "feed-forward" system, meaning data only moves in one direction: from input, through processing layers, to the final output.

Here is exactly how it functions:

* **Blindness to Time:** The MLP does not inherently understand chronological order. When given a week of past traffic data, it does not view it as a timeline. Instead, it processes the entire sequence as a single, static block of independent numbers.
* **Dense Connections:** The network is built in layers of "nodes" (artificial neurons). It is fully connected, meaning every single piece of input data is mathematically wired to every node in the next layer.
* **Weight Calculation:** As data passes through these connections, the network multiplies each number by a "weight"—a dynamic value that the model adjusts during training to figure out which past traffic signals are the most important for predicting the future.
* **Non-Linear Processing:** Basic statistical models often draw straight lines, which fail at predicting sudden traffic jams. The hidden layers of an MLP apply mathematical thresholds (activation functions) that allow the model to map sudden, sharp, and complex changes in traffic volume.

<img src="images/Neural_network.svg" alt="MLP Architecture">

### Interactive Hyperparameters (The Tunable Knobs)

* **Lookback Steps (672 steps / 1 Week):** Dictates how many historical 15-minute increments the model views to predict the future. 672 steps represent exactly 7 days of historical context ($4 \times 24 \times 7 = 672$).
* **Learning Rate ($\alpha \in [0.0001, 0.1]$, Default: $0.0001$):** Regulates step size during gradient descent optimization. High rates train quickly but can overshoot optimal weights; low rates ensure stability but risk getting stuck in local minima.
* **Training Epochs ($[1, 30]$, Default: $5$):** How many full cycles the network trains through the entire 3-month dataset. Higher counts can lead to overfitting on the training set.
* **Batch Size ($[8, 256]$, Default: $32$):** Number of training samples parsed together before internal model weights are adjusted. Smaller batches add regularization; larger batches speed up processing.
* **Hidden Topology (Nodes: $8$, Hidden Layers: $2$, Range: $[1, 5]$):** Dictates the structural complexity of the network. Adding more layers allows the model to capture more intricate non-linear relationships, but increases the risk of overfitting.

### A Numerical Example

Let's suppose the MLP receives three months of traffic‑intensity data sampled every 15 minutes from three sensors. For each prediction step, the model extracts a **lookback window**, which determines how much history is fed into the network. A short window such as **1 hour** provides only **4 values per sensor** (12 features total), a **1‑day window** provides **96 values per sensor** (288 features), and a **1‑week window** expands this to **672 values per sensor** (2016 features). Regardless of the chosen duration, all values are flattened into a single feature vector, and the MLP treats this vector as a static list of numbers without any temporal meaning.

Once the input vector is formed, it flows through the network’s hidden layers. Suppose the first hidden layer contains **64 nodes**: this means the MLP compresses the entire input (e.g., 2016 features for a 1‑week window) into **64 learned combinations**. If a second hidden layer with **32 nodes** is added, the model further transforms those 64 values into 32 more abstract features. Increasing the number of nodes (e.g., from 32 to 128) increases the model’s capacity to learn complex relationships across sensors, while adding more hidden layers (e.g., from 1 to 3) deepens the hierarchy of transformations the model can build. However, because the MLP lacks sequential awareness, these transformations remain purely spatial: they mix values, but never interpret them as a timeline.

During training, the model processes multiple samples at once according to the chosen **batch size**. For example, with a batch size of **32**, the input tensor becomes **32 × 2016** for a 1‑week lookback, or **32 × 288** for a 1‑day lookback. Larger batches make gradient updates smoother but require more memory; smaller batches introduce more noise, which can sometimes help generalization. Finally, the number of **epochs** determines how many times the entire three‑month dataset is passed through the network. If you train for **10 epochs**, the model performs all of these transformations — flattening, passing through layers, computing gradients, updating weights — **ten full times**.

Together, these hyperparameters define how the MLP interprets the historical data: the **lookback window** sets the width of each sample, the **nodes and layers** define the expressive power of the network, the **batch size** shapes the learning dynamics, and the **epochs** determine how thoroughly the model internalizes the relationships within the flattened time‑series inputs. Even with all these tuning options, the MLP ultimately learns a static mapping from “a block of past values” to “the next value,” without reconstructing or understanding the underlying temporal structure.

### Live Output Evaluation

Observe the chart tracking the alignment between the curated validation target line and the model's live predictions. Notice how the baseline MLP struggles to capture sudden, sharp peaks because it lacks inherent sequential awareness.

[Back to Top](#presentation-index)

---

# 6. LSTM Model Tuning (Recurrent Sequence)

### Architectural Recap

Long Short-Term Memory (LSTM) networks are a specialized variant of Recurrent Neural Networks (RNNs). They process time-series data sequentially while maintaining an internal memory channel called the **Cell State ($c_t$)**. Interested readers can check  https://colah.github.io/posts/2015-08-Understanding-LSTMs/.

An LSTM processes a time series one step at a time while maintaining an internal memory called the **cell state**, which carries information across long sequences. At each timestep, the network uses three gates — a forget gate, an input gate, and an output gate — to decide what past information to keep, what new information to store, and what to expose to the next layer. This gated mechanism allows the LSTM to learn long‑range temporal dependencies that a standard MLP cannot capture.

<img src="images/LSTM-Model.jpg" alt="LSTM Architecture">

LSTMs regulate information flow using three internal mathematical gates:

1. **Forget Gate:** Decides what historical context to discard from the cell state.
2. **Input Gate:** Selects what new information from the current time step to store in memory.
3. **Output Gate:** Determines what information from the updated cell state forms the next hidden state output.

Forget Gate Activation: 

$$
f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)
$$

### Interactive Hyperparameters

* **Lookback Steps ($672$ / 1 Week):** The sequence length parsed step-by-step by the recurrent cells to track structural trends.
* **Learning Rate ($\alpha \in [0.0001, 0.1]$, Default: $0.01$):** Controls optimization step size.
* **Training Epochs ($[1, 30]$, Default: $5$):** Recurrent networks often converge faster per epoch than standard MLPs but require higher computational time per step.
* **Batch Size ($[8, 256]$, Default: $24$):** Sequence block size managed per backpropagation run.
* **Hidden State Dimension ($8$):** The vector size and informational capacity of the internal memory channel ($c_t$). A larger size stores more intricate details but increases compute overhead.
* **Number of Stacked Layers ($[1, 5]$, Default: $2$):** Vertical depth of the network. Higher numbers pass the hidden outputs of the first LSTM layer into a second layer to extract higher-level temporal abstractions.

### **How the LSTM Processes the Three‑Sensor Time Series (Numerical Example)**

When you feed three months of 15‑minute traffic‑intensity data into an LSTM, the model does **not** flatten the lookback window into a single vector as the MLP does. Instead, it reads the window **step by step**, preserving the temporal order of the sequence. A one‑hour lookback gives the LSTM **4 sequential steps** per sensor, a one‑day lookback gives **96 steps**, and a one‑week lookback gives **672 steps**. With three sensors, each step contains **3 features**, so the input shapes become:

- **1 hour lookback:** 4 steps × 3 features

- **1 day lookback:** 96 steps × 3 features

- **1 week lookback:** 672 steps × 3 features

The LSTM processes these sequences one timestep at a time, updating its **hidden state** and **cell state** as it moves forward. Unlike the MLP, which sees 2016 numbers at once, the LSTM sees **672 small packets of 3 values**, each influencing the next through its internal memory mechanism.

If the hidden state dimension is set to **8**, then at each timestep the LSTM transforms the 3‑value input into an 8‑dimensional hidden representation. With **2 stacked layers**, the output of the first LSTM layer (shape: 672 steps × 8 features) becomes the input to the second layer, which again produces 8‑dimensional hidden states but now encoding higher‑level temporal patterns. Increasing the hidden dimension (e.g., from 8 to 32) allows the network to store more detailed temporal information; increasing the number of stacked layers (e.g., from 1 to 3) allows the model to build deeper temporal abstractions.

During training, the **batch size** determines how many sequences are processed together. With a batch size of **24**, a one‑week lookback produces an input tensor of:

while a one‑day lookback produces:

The LSTM then performs backpropagation through time on each batch. Finally, the number of **epochs** determines how many times the entire three‑month dataset is passed through the network. If you train for **10 epochs**, the LSTM will read every sequence, step by step, **ten full times**, updating its memory dynamics at each pass.

Together, these hyperparameters define how the LSTM interprets the historical data: the **lookback window** sets the temporal span of each sequence, the **hidden dimension and stacked layers** define how much temporal structure the model can store and transform, the **batch size** shapes the learning dynamics, and the **epochs** determine how thoroughly the model internalizes the sequential patterns. Unlike the MLP, the LSTM explicitly models **order, recurrence, and temporal dependencies**, making it far better suited for time‑series forecasting.



[Back to Top](#presentation-index)

---

# 7. PatchTST Model Tuning (State-of-the-Art Transformer)

PatchTST is a Transformer model designed specifically for time‑series forecasting.
Instead of reading the time series point‑by‑point, PatchTST **cuts the sequence into patches** — small overlapping windows of consecutive time steps. Each patch becomes a **token**, similar to a word in a sentence. The Transformer then learns relationships **between patches**, not between individual timestamps. This reduces noise, preserves local trends, and allows the model to look much further back in time efficiently.

PatchTST also treats each variable (each sensor) **independently**.
Each sensor is processed as its own univariate time series, so the model learns temporal patterns for each channel without mixing them prematurely. Only at the end are the channels combined to produce the final prediction.

In short:

> **PatchTST groups the time series into overlapping windows (patches), processes them with Transformer attention, and learns long‑range temporal structure far better than MLPs or LSTMs.**

### Architectural Recap

PatchTST (Patch Time Series Transformer) applies the power of Transformer attention mechanisms to long-term time-series forecasting. It introduces two major innovations:

<img src="images/1_Q6OmZyyfToGEiyz3eooHwQ.webp" alt="PatchTST Architecture">

**Subseries Patching:** Instead of evaluating individual 15-minute intervals (which causes high noise and computational drag), it groups neighboring time steps into cohesive **patches** (tokens). This reduces sequence lengths, preserves local trend structures, and allows the model to look further back into the past efficiently.

. **Channel Independence:** Each sensor data channel (e.g., flow vs. speed) is treated as an independent univariate series. The transformer architecture models temporal dependencies within each channel separately, preventing cross-variable noise contamination.

### Interactive Hyperparameters

* **Lookback Steps ($96$ / 1 Day):** Because PatchTST processes dense informational tokens, it can achieve high accuracy even with a shorter input window ($4 \times 24 = 96$ steps).
* **Learning Rate ($\alpha \in [0.0001, 0.1]$, Default: $0.0001$):** Optimization step factor.
* **Training Epochs ($[1, 30]$, Default: $5$):** Transformer architectures optimize quickly due to parallel patch computation.
* **Batch Size ($[8, 256]$, Default: $16$):** Number of patches processed together.
* **Patch Length ($16$):** The number of time steps contained in each isolated token window (e.g., 16 steps = 4 hours of local trend context per patch).
* **Patch Stride ($8$):** The step overlap index between adjacent patches. A stride of 8 means the window shifts forward by 2 hours to extract the next patch token.
* **Number of Attention Heads ($8$):** The number of parallel perspectives the Transformer uses to evaluate relationships across historical patches. Multiple heads allow the model to track different seasonal cycles at the same time.

### **PatchTST Explained Using Your Three‑Sensor Dataset**

Now let’s rewrite the explanation using your **three sensors**, **15‑minute sampling**, and **1‑day lookback window (96 steps)**.

#### **Step 1 — Extract patches from each sensor**

Patch length = **16 steps** 
Stride = **8 steps**

This means:

- Each patch covers **16 × 15 min = 4 hours**

- The next patch starts **8 steps later** (2 hours), so patches overlap by 50%

With a 96‑step lookback window, the number of patches per sensor is:

So PatchTST creates:

- **11 patches for Sensor A**

- **11 patches for Sensor B**

- **11 patches for Sensor C**

Each patch is a small vector of **16 values**.

#### **Step 2 — Process patches with the Transformer**

Each patch becomes a **token**.
The Transformer applies **multi‑head attention** to learn how patches relate across time:

- One head may focus on morning rush‑hour patterns

- Another may track daily cycles

- Another may detect anomalies or sudden drops

If you use **8 attention heads**, the model analyzes the patch sequence from **8 different perspectives** simultaneously.

#### **Step 3 — Batch size defines how many sequences of patches are processed together**

If batch size = **16**, then for each sensor the input tensor is:

- 16 = number of sequences in the batch

- 11 = number of patches

- 16 = patch length

Because PatchTST treats channels independently, this structure is repeated for all three sensors.

#### **Step 4 — Epochs repeat the entire process**

If you train for **10 epochs**, PatchTST will:

- extract patches

- apply attention

- update weights

**ten full times** over the entire three‑month dataset.

#### **Step 5 — Final prediction**

Just like MLP and LSTM, PatchTST predicts **one target sensor** (single‑output forecasting).
The three sensors are inputs; the chosen target sensor is the output.

[Back to Top](#presentation-index)

---

# 8. Some Additional Hints to tune the models

## Understanding Batch Size in Neural Networks

**Batch size** is a fundamental training hyperparameter that defines the number of training samples a model processes simultaneously before updating its internal weights.

### 🧠 Why We Use Mini-Batches

Training a model by updating weights after every single sample is computationally slow. Conversely, waiting to process the entire dataset at once requires too much memory. To solve this, training is divided into **mini-batches**:

1. The model processes `batch_size` samples.

2. It calculates the average error (loss) across those samples.

3. It performs one gradient update (adjusts its weights).

4. This cycle repeats until the entire dataset is processed, which completes **one epoch**.

### 🔍 How Batch Size Affects Training

Choosing the right batch size is a balancing act:

- **Small (8–32):** Introduces "noisy" updates. This noise can actually prevent the model from getting stuck and helps it generalize better to unseen data, though it makes the training process slower per epoch. Ideal for smaller datasets.

- **Medium (32–128):** The sweet spot. It offers a strong balance between gradient stability, training speed, and accuracy. This is the most common starting point for most practitioners.

- **Large (256+):** Provides very stable gradients and maximizes hardware efficiency (faster epochs), but it often leads to worse generalization and requires careful tuning of the learning rate.

### 📏 Typical Sizes by Model Architecture

Different architectures respond differently to batch sizes. Here are the typical ranges for standard models:

| Model Architecture                | Typical Batch Size | Rationale                                                                                    |
| --------------------------------- | ------------------ | -------------------------------------------------------------------------------------------- |
| **MLP** (Multi-Layer Perceptron)  | 32 – 128           | Fast, stable, and memory-efficient.                                                          |
| **LSTM** (Long Short-Term Memory) | 32 – 64            | Overly large batches can degrade the model's ability to learn temporal sequences.            |
| **PatchTST**                      | 16 – 64            | The underlying attention mechanisms require stable, balanced gradients to converge properly. |

## The calculated Output

 When you select multiple sensors (e.g., three sensors), **the model does not use them for multivariate prediction** (meaning it doesn't look at Sensor A and B to predict Sensor C). Instead, it trains a "unified generalized model."

Here is exactly how the backend handles it:

1. **Training & Metrics:** The system takes the historical timeline of Sensor 1, Sensor 2, and Sensor 3, and stitches them all together into one massive training dataset. The AI learns a general, robust traffic pattern that applies across *all* the selected locations. The R², MAE, and RMSE scores you see reported in the Leaderboard Matrix are actually the **global average accuracy** calculated across all three sensors simultaneously.
2. **The Visual Plot:** Because a standard 2D line chart can only cleanly show one continuous timeline at a time, the visual curve drawn on your screen (in both the individual tabs and the Combined Prediction Chart) is **always the first sensor** in your selected list.

So, if you selected sensors `11481, 6033, 10123`, the AI was trained on all three, the R² score reflects the accuracy across all three, but the specific line you are looking at on the screen is plotting the prediction specifically against `11481`.

## MAE, RMSE, R² — What They Represent

### 1) MAE — Mean Absolute Error

Average size of the errors, without considering direction.

$$
MAE = \frac{1}{N} \sum |y_{true} - y_{pred}|

$$

**Intuition**

- Measures how far, on average, your predictions are from the true values.

- Treats all errors equally.

- Easy to interpret (“on average, we are off by 12 units”).

**When useful**

- When you want a robust, easy‑to‑explain metric.

- When large errors should not be punished too heavily.

### 2) RMSE — Root Mean Squared Error

Like MAE, but penalizes large errors much more.

$$
RMSE = \sqrt{\frac{1}{N} \sum (y_{true} - y_{pred})^2}
$$

**Intuition**

- Squaring errors makes big mistakes hurt more.

- Good for traffic forecasting because peaks (rush hours) matter.

- Always $\geq$ MAE.

**When useful**

- When large deviations are critical.

- When you want a metric sensitive to spikes.

### 3) R² — Coefficient of Determination

How much of the variance in the data your model explains. In other terms: **"A scale from 0 to 100% of how perfectly we captured reality."**

$$
R^2 = 1 - \frac{SS_{res}}{SS_{tot}}
$$

*Where:*

- $SS_{res}$ = sum of squared residuals

- $SS_{tot}$ = total variance of the data

**Intuition**

- $R^2 = 1$ $\rightarrow$ perfect prediction

- $R^2 = 0$ $\rightarrow$ model is no better than predicting the mean

- $R^2 < 0$ $\rightarrow$ model is worse than predicting the mean

**When useful**

- When you want a normalized, scale‑independent measure.

- When comparing models on the same dataset.

### 📊 Slide‑Ready Summary Table

| Metric   | Meaning                | Strength           | Weakness                     | Good For                 |
| -------- | ---------------------- | ------------------ | ---------------------------- | ------------------------ |
| **MAE**  | Avg absolute error     | Easy to interpret  | Treats all errors equally    | General accuracy         |
| **RMSE** | Penalizes large errors | Sensitive to peaks | Can be dominated by outliers | Traffic peaks, anomalies |
| **R²**   | Variance explained     | Scale‑free         | Can be negative              | Comparing models         |

### 🎯 How They Behave in Your Demo (MLP $\rightarrow$ LSTM $\rightarrow$ PatchTST)

- **MLP** $\rightarrow$ higher MAE/RMSE, lower R²

- **LSTM** $\rightarrow$ better MAE/RMSE, higher R²

- **PatchTST** $\rightarrow$ best MAE/RMSE, highest R² (if tuned well)

# 9. Global Evaluation and Comparative Results

This final section aligns with the **Graphics and Results** summary tab.

### Performance Review Metrics

Review the comparative charts on screen to see how the three architectures handle the volatile traffic patterns of December 2025:

* **MLP:** Tends to predict flat, safe averages. It struggles to capture the high peaks of morning commute rushes.
* **LSTM:** Accurately tracks daily cycles, but can show a slight lag when sudden, unseasonal traffic shifts occur.
* **PatchTST:** Usually delivers the sharpest predictions across long horizons, tracking subseries trends accurately thanks to its patch attention mechanism.

[Back to Top](#presentation-index)
