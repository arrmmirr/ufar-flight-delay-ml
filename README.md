# US Hub Flight Delay Risk Prediction Pipeline

End-to-end machine learning pipeline that scrapes live flight boards, hourly aviation METAR weather, and airport infrastructure metadata across 12 major US hubs (`JFK`, `ORD`, `DEN`, `ATL`, `LAX`, `SFO`, `EWR`, `BOS`, `DFW`, `CLT`, `SEA`, `MIA`) to predict flight delay / slow-block risk.

## Data Sources
1. **FlightAware Live & Scheduled Airport Boards** (`flightaware.com/live/airport/{ICAO}`) — real-time arrivals, departures, en-route, and scheduled flights (`1,527+` flights).
2. **NOAA AviationWeather METAR Feed** (`aviationweather.gov/api/data/metar`) — hourly wind speed, gusts, temperature, dewpoint, and active precipitation flags joined by `(hub_icao, obs_day_hour)`.
3. **Wikipedia Airport Infrastructure Infoboxes** — airport elevation (ft) and active runway count.

## Project Structure
- `scripts/collect_data.py` — Append-safe multi-source data collector across 12 US hubs.
- `notebooks/01_scraping_and_eda.ipynb` — Hourly weather merge, block-duration target engineering, and 4-panel EDA (`reports/figures/eda_summary.png`).
- `notebooks/02_model_training_and_evaluation.ipynb` — Leak-free `ColumnTransformer` preprocessing, 5-fold stratified `GridSearchCV` across 5 classifiers, and CV threshold calibration (`reports/figures/model_comparison.png`).
- `app.py` — Interactive Streamlit web interface for real-time delay risk inference.
- `models/best_flight_delay_model.joblib` — Serialized winning classifier bundle with calibrated probability threshold.
