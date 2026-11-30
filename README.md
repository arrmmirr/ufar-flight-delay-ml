# US Hub Flight Delay Risk Prediction Pipeline

End-to-end machine learning pipeline that scrapes live flight boards, aviation METAR weather, and airport infrastructure metadata across 8 major US hubs (`JFK`, `ORD`, `DEN`, `ATL`, `LAX`, `SFO`, `EWR`, `BOS`) to predict flight delay / slow-block risk.

## Project Structure
- `notebooks/01_scraping_and_eda.ipynb` — Multi-source scraper (FlightAware, NOAA METAR, Wikipedia), block-duration target engineering, merging, and 4-panel EDA.
- `notebooks/02_model_training_and_evaluation.ipynb` — Leak-free `ColumnTransformer` preprocessing, 5-fold stratified `GridSearchCV` across 5 classifiers, and CV threshold calibration.
- `app.py` — Interactive Streamlit web interface for real-time delay risk inference.
- `models/best_flight_delay_model.joblib` — Serialized winning Random Forest pipeline (`Test ROC-AUC = 0.636`, `Calibrated Recall = 0.88`).
