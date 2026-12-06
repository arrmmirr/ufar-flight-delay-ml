[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arrmmirr/ufar-flight-delay-ml/blob/main/notebooks/03_colab_one_click_demo.ipynb)

# ✈️ US Hub Flight Delay & Slow-Block Risk Predictor

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://flightdelayml.streamlit.app/)

An end-to-end machine learning pipeline that collects live aviation, meteorological, and airport infrastructure data across **12 major US airport hubs** to predict flight delay and slow-block risk in real time.

🔗 **Live Interactive Web App:** [https://flightdelayml.streamlit.app/](https://flightdelayml.streamlit.app/)

---

## 📌 Project Overview

Flight delays arise from the interaction between hub congestion, schedule timing, airline operations, and local weather conditions. Rather than relying on static pre-cleaned CSVs, this project implements a complete engineering lifecycle:

1. **Multi-Source Data Ingestion (`scripts/collect_data.py`):** Automated, deduplicated web scraping combining three independent public sources across multiple collection waves:
   * **FlightAware:** Live arrival, departure, en-route, and scheduled flight boards across 12 US hubs (`JFK`, `ORD`, `DEN`, `ATL`, `LAX`, `SFO`, `EWR`, `BOS`, `IAH`, `SEA`, `PHX`, `MIA`).
   * **NOAA Aviation Weather (METAR):** Hourly surface observations (temperature, dewpoint, sustained wind speed, wind gusts, and active precipitation).
   * **Wikipedia:** Physical airport infrastructure specifications (field elevation and runway counts).
2. **Leak-Free Feature Engineering & EDA (`notebooks/01_scraping_and_eda.ipynb`):** Aligns each flight with its exact hourly weather observation, computes thermodynamic dewpoint spreads (`temp - dewpoint`), and constructs the binary disruption target (`is_delayed`).
3. **Model Benchmarking & Threshold Calibration (`notebooks/02_model_training_and_evaluation.ipynb`):** Evaluates five classification algorithms using 5-fold stratified cross-validation and tunes the probability alert cutoff to handle minority-class delay imbalance.
4. **Cloud Deployment (`app.py`):** Serves the trained `scikit-learn` preprocessing and Random Forest pipeline (`models/best_flight_delay_model.joblib`) through an interactive Streamlit interface.

---

## 📊 Dataset & Exploratory Analysis

* **Total Unique Flights:** `4,350` deduplicated records across 12 major US hubs
* **Hourly Weather Observations:** `589` matched METAR reports
* **Key Engineered Features:** Hub elevation, runway count, local departure hour, international route flag, flight board category, sustained wind speed, wind gusts, temperature–dewpoint spread, and active precipitation

![Exploratory Data Analysis Summary](reports/figures/eda_summary.png)

---

## 🏆 Model Benchmarks & Calibration

Five distinct classifier families were trained and evaluated on a stratified holdout test split:

| Model | Test ROC-AUC | Notes |
| :--- | :---: | :--- |
| **Random Forest (Selected)** | **0.698** | Best generalization across mixed categorical hubs and weather features |
| Gradient Boosting | 0.682 | Competitive tree ensemble baseline |
| RBF SVM | 0.692 | Kernel margin classifier on scaled/encoded features |
| L2 Logistic Regression | 0.639 | Linear baseline |
| Decision Tree | 0.674 | Interpretable single-tree baseline |

* **Calibrated Alert Threshold:** `0.571` (tuned to flag elevated disruption risk rather than relying on an uncalibrated `0.50` default cutoff).

![Model Comparison](reports/figures/model_comparison.png)

---

## 🗂️ Repository Structure

```text
ufar-flight-delay-ml/
├── app.py                                      # Interactive Streamlit web application
├── requirements.txt                            # Python dependencies for local & cloud deployment
├── scripts/
│   └── collect_data.py                         # Append-safe multi-source web scraper
├── notebooks/
│   ├── 01_scraping_and_eda.ipynb               # Hourly weather join, feature engineering & EDA
│   └── 02_model_training_and_evaluation.ipynb  # 5-model benchmarking, tuning & serialization
├── data/
│   └── master_flight_dataset.csv               # Cleaned 4,350-row modeling dataset
├── models/
│   └── best_flight_delay_model.joblib          # Serialized preprocessing + Random Forest pipeline
└── reports/figures/
    ├── eda_summary.png                         # 4-panel exploratory analysis visualization
    └── model_comparison.png                    # Classifier ROC-AUC & performance comparison
