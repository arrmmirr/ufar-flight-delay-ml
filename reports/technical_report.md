# Real-Time Flight Delay and Slow-Block Risk Prediction Across Major US Airport Hubs: An End-to-End Supervised Machine Learning Pipeline

**Author:** Armen Mirzoyan  
**Course:** Machine Learning (Algorithms and Programming Languages — Year 3, Semester 1)  
**Institution:** Université Française en Arménie (UFAR) / Université de Toulouse  
**Instructors:** Varazdat Avetisyan (VA), Varuzhan Baghdasaryan (VB)  
**Repository:** https://github.com/arrmmirr/ufar-flight-delay-ml  
**Interactive Web App:** https://flightdelayml.streamlit.app/  
**Executed Colab Demo:** https://colab.research.google.com/drive/1KR5E5qmnkSyqXpYtvjKjDLgPozYirQVb  

---

## 1. Introduction

Commercial air travel delays impose substantial operational costs on airlines, airports, and passengers. In major United States hub-and-spoke networks, flight disruptions rarely stem from a single isolated factor; instead, they emerge from nonlinear interactions between airport congestion, schedule wave timing, aircraft turnaround patterns, physical runway capacity, and local meteorological conditions.

Unlike academic exercises built on pre-cleaned static benchmark CSVs, real-world aviation prediction requires ingesting asynchronous, semi-structured data from heterogeneous live sources, aligning temporal observations across time zones without introducing target leakage, handling severe class imbalance, and calibrating decision thresholds for operational utility. This project implements a complete, reproducible, end-to-end machine learning lifecycle—from automated multi-source web scraping and exploratory data analysis (Part I) to multi-model benchmarking, probability threshold calibration, feature-level interpretability, and cloud deployment (Part II).

---

## 2. Problem Statement

Given strictly pre-departure flight schedule attributes, local hourly surface weather observations, and physical airport infrastructure metrics across 12 major US airport hubs, can a supervised binary classification model accurately estimate the probability that an individual flight will experience an explicit disruption (`Delayed`, `Cancelled`, `Diverted`) or a significant slow-block duration overrun ($\ge 12$ minutes above its historical route median)?

* **Machine Learning Paradigm:** Supervised Binary Classification.
* **Target Variable (`is_delayed`):** Binary indicator ($1 = \text{Disrupted / Slow-Block Risk}$, $0 = \text{Normal / On-Time Operation}$).
* **Core Challenge:** Severe minority class imbalance ($13.4\%$ positive rate) combined with high-cardinality categorical identifiers (`airline_code`, `aircraft_type`) and noisy real-time web-scraped board schedules.

---

## 3. Objectives

1. **Automated Multi-Source Data Acquisition:** Engineer an append-safe, deduplicated Python scraping pipeline (`scripts/collect_data.py`) integrating FlightAware live/scheduled flight boards, NOAA Aviation Weather METAR observations, and Wikipedia airport infrastructure specifications across 12 major US hubs.
2. **Leak-Free Feature Engineering & Exploratory Analysis:** Standardize multi-timezone timestamps into UTC, align flights with hourly weather reports, engineer domain-specific meteorological and congestion indicators (`temp_dew_spread`, `is_peak_hour`, `is_international`), and uncover statistical patterns driving delays.
3. **Systematic Model Benchmarking:** Train and evaluate five distinct classification model families—L2 Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and RBF Support Vector Machine—using 5-fold stratified cross-validation and leak-free preprocessing pipelines.
4. **Threshold Calibration & Interpretability:** Optimize the classification alert cutoff via out-of-fold precision-recall analysis to handle class imbalance, quantify predictor contributions via Gini feature importance, and diagnose false-positive and false-negative failure modes.
5. **Production Deployment & Reproducibility:** Package the winning pipeline (`models/best_flight_delay_model.joblib`) into an interactive Streamlit web application (`app.py`) and a one-click Google Colab notebook (`notebooks/03_colab_one_click_demo.ipynb`).

---

## 4. Data Sources

To avoid reliance on static textbook datasets, raw data was collected programmatically from three independent public sources across multiple collection waves (`scripts/collect_data.py` and `notebooks/01_scraping_and_eda.ipynb`):

1. **FlightAware Live & Scheduled Airport Boards (`data/raw/raw_flights.csv`):**
   * *Scope:* Scraped HTML flight tables (`Arrivals`, `Departures`, `En Route/Scheduled`, and `Scheduled Departures`) across 12 major US hubs (`JFK`, `ORD`, `DEN`, `ATL`, `LAX`, `SFO`, `EWR`, `BOS`, `DFW`, `CLT`, `SEA`, `MIA`).
   * *Appropriateness:* Captures real-time operational schedules, airline ICAO prefixes, aircraft equipment codes, origin/destination pairs, and explicit status flags (`Delayed`, `Cancelled`, `Diverted`).
2. **NOAA Aviation Weather Center METAR API (`data/raw/raw_weather.csv`):**
   * *Scope:* Hourly raw METAR and SPECI surface aviation weather observations retrieved via `aviationweather.gov/api/data/metar` across all 12 ICAO hub stations.
   * *Appropriateness:* Provides standardized meteorological measurements—wind speed, wind gusts, ambient temperature, dewpoint temperature, and active precipitation codes (`RA`, `SN`, `DZ`, `TS`, `SH`, `GR`, `FZ`)—at exact UTC observation hours (`DDHH`).
3. **Wikipedia Airport Infoboxes (`data/raw/raw_airports.csv`):**
   * *Scope:* Structured HTML infobox scraping for each hub's official Wikipedia entry using a compliant academic `User-Agent`.
   * *Appropriateness:* Supplies static physical infrastructure constraints—field elevation in feet (`elevation_ft`) and active runway count (`runway_count`)—that govern air density performance and airport arrival/departure throughput capacity.

---

## 5. Dataset Description

After deduplication and multi-source relational merging, the final modeling dataset (`data/processed/master_flight_dataset.csv`) contains **$4,350$ unique flight records** and **$16$ columns** ($15$ input predictors and $1$ binary target), backed by **$589$ matched hourly METAR weather observations** and **$12$ airport infrastructure profiles**, with **$0$ missing values**.

| Feature Name | Data Type | Role | Description & Domain Meaning |
| :--- | :--- | :--- | :--- |
| `hub_iata` | Categorical | Predictor | 3-letter IATA code of the monitored US hub (`JFK`, `ORD`, `DEN`, etc.) |
| `airline_code` | Categorical | Predictor | 2-to-3 letter ICAO airline prefix extracted from flight identifier (e.g., `DAL`, `UAL`, `AAL`) |
| `aircraft_type` | Categorical | Predictor | ICAO aircraft equipment designator (e.g., `A21N`, `B738`, `CRJ9`, `E75L`) |
| `board_type` | Categorical | Predictor | Normalized FlightAware board category (`Arrivals`, `Departures`, `En Route/Scheduled`, `Scheduled Departures`) |
| `dep_hour_local` | Numerical | Predictor | Local departure hour ($0$–$23$) parsed from board departure timestamp |
| `is_peak_hour` | Binary ($0/1$) | Predictor | Engineered indicator for afternoon/evening bank congestion ($14:00$–$21:00$ local time) |
| `is_international` | Binary ($0/1$) | Predictor | Engineered indicator ($1$ if origin/destination code has 4 ICAO characters outside US IATA conventions) |
| `wind_kt` | Numerical | Predictor | Sustained surface wind speed in knots from hourly METAR |
| `gust_kt` | Numerical | Predictor | Peak surface wind gust speed in knots (defaults to `wind_kt` when no gust reported) |
| `temp_c` | Numerical | Predictor | Ambient surface air temperature in degrees Celsius (`M` prefix parsed as negative) |
| `dewpoint_c` | Numerical | Predictor | Surface dewpoint temperature in degrees Celsius |
| `temp_dew_spread` | Numerical | Predictor | Engineered thermodynamic spread ($\text{temp\_c} - \text{dewpoint\_c}$); low spread signals fog/low-ceiling IFR conditions |
| `has_precip` | Binary ($0/1$) | Predictor | Engineered indicator for active rain, snow, drizzle, thunderstorm, or freezing precipitation in METAR |
| `elevation_ft` | Numerical | Predictor | Hub airport field elevation above sea level in feet (ranges from $8\text{ ft}$ at MIA to $5,434\text{ ft}$ at DEN) |
| `runway_count` | Numerical | Predictor | Number of physical runways parsed from airport infobox tables ($1$ to $7$) |
| `is_delayed` | Binary ($0/1$) | **Target** | $1$ if explicitly flagged `Delayed`/`Cancelled`/`Diverted` OR block duration exceeds route median by $\ge 12\text{ min}$ ($582$ positives, $13.4\%$) |

---

## 6. Data Preprocessing

Every preprocessing decision was engineered to preserve data integrity, handle real-world scraping artifacts, and prevent data leakage:

1. **Append-Safe Deduplication:** Repeated scraping waves overlap on active flight boards. `scrape_flightaware_boards()` deduplicates flights using the composite natural key `["scrape_date", "hub_icao", "board_type", "ident", "col_3"]`, while `scrape_noaa_metar()` deduplicates weather reports on `["icao", "obs_day_hour"]`.
2. **Multi-Timezone Normalization & Duration Filtering:** FlightAware displays timestamps in 20+ local timezone abbreviations (`EST`, `CST`, `MST`, `PST`, `GMT`, `CET`, `JST`, etc.). Custom regex parsing converts departure (`col_3`) and arrival (`col_5`) strings into UTC minutes, computes elapsed block duration modulo $1440$ minutes to handle midnight wrap-around, and filters implausible scraping artifacts outside $(15, 1080)$ minutes.
3. **Categorical Normalization:** FlightAware labels en-route tables dynamically as `"En Route/Scheduled to JFK"`, `"En Route/Scheduled to ORD"`, etc. Normalizing all prefixes to `"En Route/Scheduled"` prevents redundant collinearity with `hub_iata`.
4. **Relational Weather Alignment & Imputation:** Flights join with METAR observations on exact `["hub_icao", "obs_day_hour"]`, falling back to the hub's most recent hourly METAR when the current hour's observation has not yet been issued. Missing `dep_hour_local` values (e.g., rows already displaying `"Delayed"` instead of a departure clock time) are imputed with the median departure hour, and missing `aircraft_type` entries are encoded as `"UNKNOWN"`.
5. **Leak-Free Pipeline Encapsulation:** Within `02_model_training_and_evaluation.ipynb`, numeric features are standardized via `StandardScaler()` and categorical features are encoded via `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=3, sparse_output=False)` inside a scikit-learn `ColumnTransformer` fit **exclusively on training folds** during cross-validation.
6. **Strict Anti-Leakage Feature Selection:** Post-departure variables (`arr_utc_min`, `flight_duration_min`, `col_5`, `raw_row_text`) used to construct `is_delayed` are strictly excluded from the feature matrix $X$.

---

## 7. Exploratory Data Analysis & Analytical Findings

Exploratory analysis (`notebooks/01_scraping_and_eda.ipynb`, visualized in `reports/figures/eda_summary.png`) revealed four key operational insights that directly guided modeling decisions:

1. **Substantial Geographic & Infrastructure Dispersion Across Hubs:** Delay and slow-block rates vary by more than $2\times$ across hubs—highest at airspace- and weather-constrained coastal hubs such as **SFO ($17.28\%$)**, **BOS ($17.18\%$)**, **EWR ($16.76\%$)**, and **JFK ($16.19\%$)**, compared to high-capacity interior hubs such as **ATL ($8.65\%$)**, **DFW ($9.12\%$)**, **ORD ($9.82\%$)**, and **CLT ($9.83\%$)**.
2. **Diurnal Congestion Wave Dynamics:** Plotting delay rates across `dep_hour_local` reveals pronounced non-monotonic spikes during late-afternoon and evening bank waves ($14:00$–$21:00$ local time) as upstream delays propagate through the network, motivating the engineered `is_peak_hour` feature and favoring tree-based models capable of capturing nonlinear hour thresholds.
3. **Meteorological Interaction Effects:** Boxplots of `gust_kt` against `is_delayed` show upward tail shifts during delayed operations, while low `temp_dew_spread` values capture marine-layer fog and low-ceiling conditions (notably at SFO and BOS) even when precipitation (`has_precip`) is zero.
4. **Weak Linear Pairwise Correlations:** The numerical correlation heatmap demonstrates low individual linear correlations ($|r| < 0.15$) between single numeric variables and `is_delayed`, confirming that flight disruptions depend on **multivariate interactions** (e.g., high wind gusts + single-runway/coastal hub + peak departure hour) rather than single-variable linear trends.

![Exploratory Data Analysis Summary](figures/eda_summary.png)

---

## 8. Machine Learning Methodology

1. **Train/Test Splitting Strategy:** The $4,350$-row dataset was partitioned using an **80/20 stratified split** (`train_size = 3,480`, `test_size = 870`, `random_state = 42`), preserving the exact $13.4\%$ positive class prevalence in both partitions.
2. **Validation Scheme:** All hyperparameter searches used **5-fold Stratified Cross-Validation** (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`) optimizing **ROC-AUC**, ensuring threshold-independent ranking quality across imbalanced folds without overfitting to the test holdout.
3. **Class Imbalance Mitigation:** Rather than synthetic oversampling (SMOTE), which distorts high-dimensional one-hot categorical indicators, class imbalance was addressed natively via inverse-frequency class weighting (`class_weight="balanced"`) paired with **out-of-fold Precision-Recall threshold calibration**.
4. **Evaluation Metrics Justification:** Because a trivial majority-class classifier achieves $86.6\%$ accuracy on a $13.4\%$ positive dataset, **Accuracy alone is misleading**. Evaluation therefore prioritizes **ROC-AUC** (overall discrimination across thresholds), **PR-AUC** (minority-class precision-recall trade-off), and **F1-score / Precision / Recall** at the calibrated operational alert threshold.

---

## 9. Model Development

Five distinct supervised learning algorithms spanning linear, single-tree, bagging ensemble, boosting ensemble, and kernel margin paradigms were implemented and tuned via `GridSearchCV`:

1. **Logistic Regression (L2 Regularized):** Linear probabilistic baseline with `class_weight="balanced"`, tuned over inverse regularization strength $C \in \{0.05, 0.1, 1.0, 5.0\}$ (best: $C = 0.1$).
2. **Decision Tree Classifier:** Single axis-aligned partitioning tree with `class_weight="balanced"`, regularized via `max_depth` $\in \{3, 5, 7\}$ and `min_samples_leaf` $\in \{5, 10\}$ (best: `max_depth=7`, `min_samples_leaf=10`).
3. **Random Forest Classifier:** Bootstrap-aggregated ensemble of decorrelated decision trees with `class_weight="balanced"`, tuned over `n_estimators` $\in \{100, 200\}$, `max_depth` $\in \{5, 8, \text{None}\}$, and `min_samples_leaf` $\in \{2, 5\}$ (best: `n_estimators=200`, `max_depth=None`, `min_samples_leaf=2`).
4. **Gradient Boosting Classifier:** Sequential residual-fitting additive tree ensemble tuned over `n_estimators` $\in \{80, 150\}$, `learning_rate` $\in \{0.03, 0.08\}$, and `max_depth` $\in \{2, 3\}$ (best: `n_estimators=150`, `learning_rate=0.08`, `max_depth=3`).
5. **Support Vector Machine (RBF Kernel):** Non-linear radial basis function margin classifier wrapped in `CalibratedClassifierCV` for well-calibrated probability estimates, tuned over $C \in \{0.5, 1.0, 5.0\}$ and $\gamma \in \{\text{"scale"}, 0.05\}$ (best: $C = 5.0$, $\gamma = 0.05$).

---

## 10. Model Evaluation

At the default $0.50$ probability threshold, the five tuned models achieved the following cross-validation and held-out test performance ($n_{\text{test}} = 870$, $116$ actual delays):

| Model | 5-Fold CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Default Test F1 ($t=0.50$) | Default Precision | Default Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.6928** | **0.6985** | **0.2578** | **0.3210** | 0.2500 | 0.4483 |
| SVM (RBF Kernel) | 0.6870 | 0.6915 | 0.2556 | 0.0000 | 0.0000 | 0.0000 |
| Gradient Boosting | 0.6847 | 0.6815 | 0.2288 | 0.0328 | 0.3333 | 0.0172 |
| Decision Tree | 0.6589 | 0.6743 | 0.2232 | 0.3160 | 0.2175 | 0.5776 |
| Logistic Regression (L2) | 0.6429 | 0.6393 | 0.2119 | 0.2828 | 0.1855 | 0.5948 |

### Post-Selection Threshold Calibration (`t = 0.5711`)

Using out-of-fold probability predictions (`cross_val_predict`) on the training set ($n = 3,480$) with a minimum recall constraint of $35\%$, the optimal F1 alert threshold for the winning **Random Forest** was calibrated to **$t = 0.5711$**. Evaluated on the held-out test set ($n = 870$):

* **Overall Accuracy:** $79.3\%$ ($690 / 870$ correct predictions)
* **On-Time Class (`0`, $n = 754$):** Precision $= 0.89$, Recall $= 0.87$, F1-score $= 0.88$
* **Delayed Class (`1`, $n = 116$):** Precision $= 0.26$, Recall $= 0.30$, F1-score $= 0.28$ ($2.25\times$ lift over the $13.4\%$ baseline delay rate)
* **Confusion Matrix:** $\text{TN} = 655$, $\text{FP} = 99$, $\text{FN} = 81$, $\text{TP} = 35$

![Model Comparison](figures/model_comparison.png)

---

## 11. Model Comparison

| Model Family | Generalization & Accuracy | Training & Inference Speed | Advantages | Limitations in This Domain |
| :--- | :--- | :--- | :--- | :--- |
| **Random Forest (Winner)** | Highest CV ($0.6928$) and Test ($0.6985$) ROC-AUC; minimal CV-to-test gap ($+0.0057$) | Fast parallel training (`n_jobs=-1`); millisecond single-row inference in Streamlit | Captures high-order interactions across continuous weather and one-hot hubs without overfitting | Larger serialized artifact size ($200$ unpruned trees); less directly interpretable than a single linear equation |
| **SVM (RBF Kernel)** | Second-best Test ROC-AUC ($0.6915$) and PR-AUC ($0.2556$) | Slowest training due to $O(n^2)$ kernel matrix + internal `CalibratedClassifierCV` | Strong smooth decision boundaries in scaled feature space | Unweighted Platt scaling pushed all test probabilities below $0.50$ ($0.0000$ default F1) |
| **Gradient Boosting** | Solid Test ROC-AUC ($0.6815$), slightly behind Random Forest | Moderate sequential training speed | Compact shallow trees (`max_depth=3`) with strong bias reduction | Lacks native `class_weight="balanced"`, causing conservative uncalibrated probabilities ($0.0172$ recall at $t=0.50$) |
| **Decision Tree** | Moderate Test ROC-AUC ($0.6743$); noticeable CV-to-test variance | Fastest training and inference | Fully transparent if-then decision rules | High variance; greedy axis-aligned splits underperform ensembles on noisy weather/schedule boundaries |
| **Logistic Regression (L2)** | Lowest Test ROC-AUC ($0.6393$) and PR-AUC ($0.2119$) | Very fast convex optimization | Directly interpretable log-odds weights; low memory footprint | Linear additive decision boundary cannot represent nonlinear congestion waves or weather thresholds without manual interaction terms |

---

## 12. Best Model Selection

**Random Forest** (`n_estimators=200`, `max_depth=None`, `min_samples_leaf=2`, `class_weight="balanced"`) was selected as the production model based on four converging criteria:

1. **Superior Discrimination Across Both Metrics:** Achieved the highest **Test ROC-AUC ($0.6985$)** and **Test PR-AUC ($0.2578$)** among all five candidate families.
2. **Strong Out-of-Sample Generalization:** Demonstrated tight alignment between 5-fold CV ROC-AUC ($0.6928$) and Test ROC-AUC ($0.6985$), confirming that `min_samples_leaf=2` and feature subsampling effectively controlled variance.
3. **Native Class-Imbalance Compatibility:** Unlike `GradientBoostingClassifier`, Random Forest natively incorporates `class_weight="balanced"`, yielding well-spread probability estimates amenable to precision-recall threshold calibration ($t = 0.5711$).
4. **Deployment Reliability:** Bundles cleanly with `ColumnTransformer` inside a single `joblib` artifact (`models/best_flight_delay_model.joblib`) for real-time inference in `app.py`.

---

## 13. Model Interpretation

### Global Predictor Importance (Random Forest Gini Importance)

Extracting `feature_importances_` from the trained Random Forest (`notebooks/02_model_training_and_evaluation.ipynb`, plotted in `reports/figures/feature_importance.png`) confirms that the model relies on physically and operationally meaningful signals:

| Rank | Feature | Gini Importance | Domain Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | `dep_hour_local` | **0.1092** | Primary driver; captures daily hub congestion build-up and late-day cascade delays |
| 2 | `dewpoint_c` | **0.0525** | Captures atmospheric moisture content associated with fog and convective instability |
| 3 | `temp_c` | **0.0509** | Reflects seasonal thermal regimes and density-altitude performance effects |
| 4 | `wind_kt` | **0.0482** | Sustained crosswinds/headwinds reduce runway acceptance rates and increase en-route block times |
| 5 | `gust_kt` | **0.0453** | Gusty surface winds trigger spacing buffers and runway configuration changes |
| 6 | `temp_dew_spread` | **0.0451** | Engineered thermodynamic spread; small spreads ($1$–$3^\circ\text{C}$) directly indicate low ceilings/visibility |
| 7 | `elevation_ft` | **0.0386** | High-elevation hubs (e.g., DEN at $5,434\text{ ft}$) exhibit distinct climb/approach performance characteristics |
| 8–11 | `board_type_*` (4 categories) | **0.1196** *(combined)* | Distinguishes active airborne/en-route flights from scheduled departure waves |
| 12 | `runway_count` | **0.0238** | Physical airport throughput capacity buffer against weather disruptions |
| 13–14 | `aircraft_type_A21N` / `A321` | **0.0435** *(combined)* | High-capacity narrowbody trunk fleet heavily concentrated on congested hub-to-hub routes |
| 15 | `is_peak_hour` | **0.0158** | Reinforces the $14:00$–$21:00$ afternoon congestion window |

![Top 15 Feature Importances](figures/feature_importance.png)

### Confusion Matrix & Error Analysis ($n_{\text{test}} = 870$)

* **True Negatives ($\text{TN} = 655$) & True Positives ($\text{TP} = 35$):** The model correctly clears $86.9\%$ of on-time flights while catching $30.2\%$ of delayed flights using only pre-departure schedule and surface weather data.
* **False Positives ($\text{FP} = 99$ — Conservative Weather/Congestion Alerts):** Inspection of sample false positives reveals flights operating under genuinely adverse pre-departure profiles that nonetheless arrived on time—for example, a United flight at **SFO** with a $1^\circ\text{C}$ dewpoint spread (`pred_prob = 0.677`) and a Delta evening flight at **SEA** facing $20\text{ kt}$ sustained winds and $30\text{ kt}$ gusts (`pred_prob = 0.686`). Practically, these represent elevated-risk scenarios where airlines absorbed buffers successfully.
* **False Negatives ($\text{FN} = 81$ — Unobserved Operational/En-Route Shocks):** Sample false negatives include a calm-weather overnight cargo flight at **ATL** (`wind_kt = 0`, `dep_hour_local = 2.0`, `pred_prob = 0.250`) and a morning flight at **BOS** (`pred_prob = 0.438`). Because local hub METAR and static schedules cannot observe mechanical maintenance issues, crew timeouts, or en-route convective weather between origin and destination, such operational shocks remain irreducible error bounds for pre-departure hub-only features.

---

## 14. Conclusions

This project demonstrates that combining live aviation board scraping, hourly NOAA METAR weather observations, and airport infrastructure metadata produces an effective, leak-free early-warning system for US hub flight disruptions. Across $4,350$ deduplicated flights and five benchmarked classifier families, a class-balanced **Random Forest** achieved **$0.6985$ Test ROC-AUC** and **$0.2578$ PR-AUC**, outperforming linear, single-tree, gradient-boosted, and RBF SVM baselines. Calibrating the alert threshold to **$0.5711$** yielded a **$2.25\times$ precision lift** over the base delay rate while maintaining $79.3\%$ overall accuracy, and feature importance analysis confirmed that local departure hour, temperature–dewpoint thermodynamics, surface winds, and hub runway/elevation infrastructure are the dominant predictors.

---

## 15. Limitations

1. **Single-End Weather Visibility:** METAR weather is joined at the monitored hub (`hub_icao`), meaning en-route jet-stream headwinds or severe weather at the spoke origin/destination airport are unobserved.
2. **Unobserved Airline Internal Operations:** Mechanical faults, late incoming aircraft rotations (tail-number propagation), crew scheduling legality, and ATC ground-stop directives are not published on public FlightAware summary boards and account for a substantial share of false negatives.
3. **Temporal Sample Horizon:** While $4,350$ flights across multiple scraping waves capture diurnal and multi-hub variation, seasonal winter blizzards and peak summer thunderstorm cycles require multi-month longitudinal collection.
4. **Slow-Block Proxy Definition:** Defining `is_delayed` via explicit status flags combined with a $\ge 12$-minute slow-block overrun over route median duration approximates actual gate-arrival delay when exact airline CRS scheduled gate times are unavailable.

---

## 16. Future Work

1. **Dual-Endpoint Weather & Route Distance Integration:** Parse both origin and destination ICAO codes to join simultaneous METAR reports at both endpoints and compute great-circle route distance (`geopy`) to normalize expected block durations.
2. **Tail-Number Rotation & Rolling Hub Congestion Features:** Track incoming aircraft identifiers (`ident`) and compute real-time rolling 1-hour hub departure/arrival counts directly from the scraped boards to capture cascading ATC ground delays.
3. **Scheduled Automated Scraping & Continual Retraining:** Deploy `scripts/collect_data.py` via scheduled GitHub Actions or cron jobs across winter and summer seasons to expand the dataset to $50,000+$ flights and evaluate LightGBM/CatBoost architectures with SHAP local explanations in the Streamlit UI.

---

## 17. References

1. Russell, S., & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson. (Chapter 19: Learning from Examples).
2. Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow* (2nd ed.). O'Reilly Media.
3. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
4. Saito, T., & Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLoS ONE*, 10(3), e0118432.
5. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
6. National Oceanic and Atmospheric Administration (NOAA). Aviation Weather Center METAR Data API: https://aviationweather.gov/data/api/
7. FlightAware Live Airport Flight Tracker: https://www.flightaware.com/live/airport/
