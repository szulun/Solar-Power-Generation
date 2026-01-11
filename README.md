# Solar-Power-Generation
Leveraging Physical Characteristics for Cross-Plant Generalization
Achieving 98.9% R² accuracy across heterogeneous solar plants through physics-informed machine learning

Colab link: https://colab.research.google.com/drive/1OcjC_tOoD-nX3BukyaUKuRU2ejZgO2vJ#scrollTo=H8bhD5zv5ymr

 Executive Summary
This project develops a robust ML forecasting system for solar power generation that generalizes across different hardware specifications and environmental conditions. Unlike traditional curve-fitting approaches, we employ a physics-based efficiency modeling framework that achieves state-of-the-art performance even under noisy real-world conditions.
🎯 Key Achievement

Cross-Plant R² = 0.9897 (trained on Plant 1, validated on Plant 2)
MAE < 4 kW on unseen plant with different inverter specifications
Production-ready: Handles sensor noise, unit discrepancies, and hardware degradation


🚀 The Breakthrough: Efficiency Modeling Over Direct Power Prediction
❌ The Problem with Direct AC Power Prediction
Early experiments revealed that predicting AC_POWER directly suffers from:

High variance due to solar irradiance fluctuations
Sensitivity to sensor noise and outliers
Poor generalization across different inverter models

✅ Our Solution: Target Transformation to Inverter Efficiency
Instead of predicting power, we model η (Eta) - the inverter efficiency:
η = AC_Power / DC_Power
AC_Power = DC_Power × η
Why This Works:

Stable Target: Efficiency (η) ranges from 0.85-0.95, much more stable than power (0-12 kW)
Physics-Grounded: η is constrained by thermodynamic laws, reducing model search space
Generalizable: Efficiency patterns transfer across different inverter capacities


🛠️ Methodology
1. Data Preprocessing & Harmonization
Challenge: Plant 1 and Plant 2 had inconsistent data formats and scales
python# Date Format Standardization
Plant 1: "15-05-2020 00:00" (dd-mm-YYYY)
Plant 2: "2020-05-15 00:00:00" (YYYY-mm-dd)

# Unit Normalization
- Detected W vs kW discrepancy via P99 quantile check
- Auto-converted to kW for consistency

- ⚡ Solar Power Generation Prediction
Industrial-Grade ML Pipeline for Cross-Plant AC Power Forecasting

Achieving 98.9% R² accuracy across heterogeneous solar plants through physics-informed machine learning


📌 Executive Summary
This project develops a robust ML forecasting system for solar power generation that generalizes across different hardware specifications and environmental conditions. Unlike traditional curve-fitting approaches, we employ a physics-based efficiency modeling framework that achieves state-of-the-art performance even under noisy real-world conditions.
🎯 Key Achievement

Cross-Plant R² = 0.9897 (trained on Plant 1, validated on Plant 2)
MAE < 4 kW on unseen plant with different inverter specifications
Production-ready: Handles sensor noise, unit discrepancies, and hardware degradation


🚀 The Breakthrough: Efficiency Modeling Over Direct Power Prediction
❌ The Problem with Direct AC Power Prediction
Early experiments revealed that predicting AC_POWER directly suffers from:

High variance due to solar irradiance fluctuations
Sensitivity to sensor noise and outliers
Poor generalization across different inverter models

✅ Our Solution: Target Transformation to Inverter Efficiency
Instead of predicting power, we model η (Eta) - the inverter efficiency:
η = AC_Power / DC_Power
AC_Power = DC_Power × η
Why This Works:

Stable Target: Efficiency (η) ranges from 0.85-0.95, much more stable than power (0-12 kW)
Physics-Grounded: η is constrained by thermodynamic laws, reducing model search space
Generalizable: Efficiency patterns transfer across different inverter capacities


🛠️ Methodology
1. Data Preprocessing & Harmonization
Challenge: Plant 1 and Plant 2 had inconsistent data formats and scales
python# Date Format Standardization
Plant 1: "15-05-2020 00:00" (dd-mm-YYYY)
Plant 2: "2020-05-15 00:00:00" (YYYY-mm-dd)

# Unit Normalization
- Detected W vs kW discrepancy via P99 quantile check
- Auto-converted to kW for consistency
P95 Robust Filtering (Critical Innovation):
python# Instead of using max (susceptible to spikes):
P95_DC = df.groupby("SOURCE_KEY")["DC_POWER"].quantile(0.95)
DC_NORM = DC_POWER / P95_DC

# Impact: Filters out sensor glitches above normal operating range
2. Feature Engineering
Temporal Encoding
python# Cyclical hour representation (avoids 23→0 discontinuity)
SIN_HOUR = sin(2π × Hour / 24)
COS_HOUR = cos(2π × Hour / 24)
Time-Lagged Features
python# Short-term memory (15-min intervals)
IRRADIATION_LAG1 = shift(IRRADIATION, 1)  # t-15min
IRRADIATION_LAG2 = shift(IRRADIATION, 2)  # t-30min
DC_NORM_LAG1 = shift(DC_NORM, 1)
Inverter Fingerprinting
python# Capture hardware-specific degradation
INV_ETA_MEAN = train_df.groupby("SOURCE_KEY")["ETA"].mean()
Final Feature Set (13 features):
[AMBIENT_TEMPERATURE, MODULE_TEMPERATURE, IRRADIATION, 
 IRRADIATION_LAG1, IRRADIATION_LAG2, IRR_MEAN2,
 DC_NORM, DCNORM_LAG1, DCNORM_LAG2, DCN_MEAN2,
 SIN_HOUR, COS_HOUR, INV_ETA_MEAN]
3. Model Architecture
Neural Network Design:
Input(13) → Dense(48, ReLU) → Dense(24, ReLU) → Dense(1, Sigmoid)
Key Design Choices:

Activation: Sigmoid output ensures η ∈ [0, 1]
Loss: Huber loss (robust to outliers)
Regularization: L2 (λ=1e-4) to prevent overfitting
Sample Weighting: Daylight samples weighted 3× vs nighttime (0.5×)


📊 Performance Results
Quantitative Metrics
MetricPlant 1 (Clean)Plant 2 (Noisy)Cross-Plant (P1→P2)R² Score0.9999220.9896500.989723 ⭐MAE0.2364 kW4.9752 kW3.8688 kWRMSE0.3297 kW6.7821 kW5.2156 kWDaily Energy MAPE--2.21%
Cross-Plant Validation Highlights

Trained exclusively on Plant 1 (68,778 samples)
Validated on Plant 2 (67,698 samples, different inverters)
98.9% R² demonstrates model learned physics, not memorization

Visual Performance
Predicted vs Actual AC Power (Test Set)
     │
12kW ├─────────╱
     │       ╱
     │     ╱  ● ● ●
 6kW ├───╱● ● ● ●
     │ ╱ ● ●
     │╱●
 0kW └────────────
     0kW   6kW  12kW
        (Actual)

🔬 Technical Deep Dive
Why Efficiency Modeling Works
Variance Reduction Analysis:
pythonVar(AC_POWER) = 15.2 kW²  (high)
Var(η)        = 0.03      (low)

# This 500× variance reduction stabilizes training
Physical Constraints:
python# Efficiency bounded by thermodynamics
0.80 ≤ η ≤ 0.98  (realistic range)

# Post-processing ensures physical validity
if IRRADIATION < 1e-4:  # nighttime
    η = 0.0
η = clip(η, 0.0, 0.99)
Handling Multi-Plant Heterogeneity
The Challenge:

Plant 1: 22 inverters × 1 plant = High capacity inverters
Plant 2: 22 inverters × 1 plant = Different specs

The Solution:
python# Per-inverter normalization
DC_NORM = DC_POWER / P95_DC[inverter_id]

# This makes 10kW/12kW and 5kW/6kW both appear as ~0.83
# Model learns relative patterns, not absolute scales

🏗️ Repository Structure
solar-power-prediction/
├── notebooks/
│   └── Solar_Power_ML_Pipeline.ipynb    # Main training notebook
├── data/
│   ├── Plant_1_Generation_Data.csv
│   ├── Plant_1_Weather_Sensor_Data.csv
│   ├── Plant_2_Generation_Data.csv
│   └── Plant_2_Weather_Sensor_Data.csv
├── models/
│   ├── eta_predictor_keras.h5           # Saved Keras model
│   ├── scaler_stats.json                # Feature normalization params
│   └── inverter_p95.csv                 # Per-inverter P95 values
├── src/
│   ├── preprocessing.py                 # Data cleaning pipeline
│   ├── feature_engineering.py           # Feature creation
│   └── model.py                         # Model architecture
├── requirements.txt
└── README.md

🚀 Quick Start
1. Setup Environment
bashgit clone https://github.com/yourusername/solar-power-prediction.git
cd solar-power-prediction
pip install -r requirements.txt
2. Download Dataset
bash# From Kaggle
kaggle datasets download -d anikannal/solar-power-generation-data
unzip solar-power-generation-data.zip -d data/
3. Run Training
python# Open in Google Colab for GPU acceleration
# Or run locally:
python src/train.py --epochs 80 --batch-size 512
4. Inference Example
pythonfrom src.model import load_trained_model
from src.preprocessing import prepare_features

# Load model
model = load_trained_model('models/eta_predictor_keras.h5')

# Prepare input
features = prepare_features(
    ambient_temp=28.5,
    module_temp=35.2,
    irradiation=650.0,
    dc_power=8.5,
    hour=14,
    inverter_id='1BY6WEcLGh8j5v7'
)

# Predict
eta = model.predict(features)[0][0]
ac_power = eta * 8.5  # AC = η × DC

print(f"Predicted AC Power: {ac_power:.2f} kW")

📈 Model Deployment Considerations
Production Readiness Checklist

✅ Handles missing data (forward-fill for lags)
✅ Unit-agnostic (auto-detects W vs kW)
✅ Scales to new inverters (uses global mean fallback)
✅ Lightweight (1,900 parameters, ~8KB model size)
✅ Fast inference (<1ms per prediction)

Edge Deployment
python# Model quantization for ESP32/Arduino
import tensorflow as tf

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# Result: ~5KB int8 quantized model

🔮 Future Improvements
Planned Enhancements

Multi-Horizon Forecasting: Predict next 1/6/24 hours simultaneously
Uncertainty Quantification: Add prediction intervals via Bayesian NN
Transfer Learning: Fine-tune on smaller plants with <1000 samples
Real-Time Dashboard: Streamlit app for live monitoring

Research Directions

Integrate satellite imagery for cloud movement prediction
Implement Temporal Fusion Transformer for longer horizons
Add explainability via SHAP values for inverter diagnostics


📚 Key Learnings & Best Practices
1. Domain Knowledge > Model Complexity
Simple NN with physics-informed features > Complex model without domain logic
2. Data Quality > Data Quantity
P95 filtering removed <5% data but improved R² by 0.02
3. Target Engineering is Underrated
Switching from AC_POWER to η (efficiency) was the breakthrough moment
4. Cross-Validation for Time Series
❌ Random split (leaks future info)
✅ Temporal split (realistic evaluation)
✅ Cross-plant validation (tests generalization)

🙏 Acknowledgments

Dataset: Solar Power Generation Data by Anil Kumar Anal
Inspiration: Tesla Powerwall efficiency optimization strategies
Framework: TensorFlow/Keras, Scikit-learn, XGBoost

