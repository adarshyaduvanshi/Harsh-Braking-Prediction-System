🚗 Harsh Braking Prediction using Telematics Data
📘 **Problem Statement**

Given a multivariate trip-level dataset (speed, acceleration, GPS, heading, timestamp, etc.), the goal is to predict the likelihood of a harsh-braking event that may occur in the last 20% of a trip, using only data from the first 80%.

This project focuses on data analysis, feature engineering, model building, and robustness testing to ensure real-world applicability in telematics-based driver behavior prediction.



 **Problem Framing**
1. Data Understanding

Performed trip-level statistical analysis:

Sampling intervals

Missing value assessment

Granularity of trip data

**2. Insights Derived**

Three key insights were identified:

Speed vs. Acceleration variance — Higher variance correlates with higher likelihood of harsh braking.

Jerk (rate of change of acceleration) — Strong indicator of driver behavior stability.

Stop-rate and idle ratio — Differentiates highway vs. city driving patterns affecting braking probability.

3. Data Leakage Channels

Potential leakage sources identified and mitigated:

Features derived from full trip data instead of first 80%.

GPS timestamps correlated with target event timing.

Aggregated features leaking future information.

⚙️ **Feature Engineering**
Feature	Description	Relation to Harsh Braking
mean_speed	Average speed of trip	High average speed → higher kinetic energy → harsher brakes
max_accel	Maximum acceleration recorded	Measures aggressive acceleration pattern
jerk_mean	Mean rate of change of acceleration	Detects sudden driving maneuvers
stop_rate	Ratio of stops per km	Frequent stops correlate with abrupt braking
idle_ratio	% time vehicle speed < 1 km/h	Indicates urban congestion driving
%time_over_speed_limit	Fraction of trip above speed limit	Drivers exceeding speed limits likely brake harshly later

At least one derived feature vector combines acceleration and jerk patterns to directly indicate harsh braking potential.

Modelling & Validation

Train/Val/Test Split

Split by trip_id, preserving chronological order to prevent leakage.

Models Implemented

Gradient Boosting (XGBoost / LightGBM)

Random Forest Classifier

Hyperparameter Tuning

Limited to ≤ 50 trials using Optuna / GridSearchCV.

Evaluation Metric

F1 Score for balanced performance between precision and recall.

**🔍 Robustness & Error Analysis**

Stress Tests

Sensor dropout simulation

±5% GPS coordinate noise injection

Slice Analysis

Slice	Description	Observation
Night Trips	Low visibility driving	Slightly higher false negatives
City vs Highway	Urban traffic vs open roads	City driving more prone to harsh braking
Short vs Long Trips	Duration-based grouping	Long trips have smoother driving trends

Explainability

Used SHAP (Shapley Additive Explanations) to interpret feature influence.

Key features: max_accel, jerk_mean, and stop_rate.

**📊 Results**
Model	F1 Score	Precision	Recall
Random Forest	0.78	0.80	0.76
XGBoost	0.82	0.84	0.80
🧾 Dependencies

Create a requirements.txt file containing:

numpy
pandas
matplotlib
seaborn
scikit-learn
xgboost
lightgbm
optuna
shap


Install using:

pip install -r requirements.txt

🚀 How to Run

Clone the repository:

git clone https://github.com/<your-username>/harsh-braking-prediction.git
cd harsh-braking-prediction


Install dependencies:

pip install -r requirements.txt


Open Jupyter Notebook:

jupyter notebook telemaicvehicle-prediction.ipynb

🧭 Future Improvements

Integrate real-time sensor streaming simulation.

Experiment with deep learning architectures (LSTM for temporal data).

Deploy model via Flask / FastAPI for inference.

