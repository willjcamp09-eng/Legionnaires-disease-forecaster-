# Can the Weather Predict Legionnaires' Disease?

Forecasting monthly Legionnaires' disease (legionellosis) cases in New Jersey with machine learning.

This Streamlit app forecasts reported cases 1, 3 and 6 months ahead with pretrained models (random forest,
extra trees, XGBoost, LightGBM, Prophet) and a persistence baseline. It also describes the data, the models and
their accuracy on the 2024 test year, and safety information.

**Not medical advice.** The forecasts are statewide estimates for research and education only. If you have symptoms,
contact a healthcare provider; in an emergency, call 911.

## Run locally

```
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Data

- Cases: New Jersey Department of Health monthly reported legionellosis counts, 2020–2024.
- Weather: NOAA NCEI GHCN-Daily and LCD, averaged across New Jersey airport stations.

The models in `app_data/pretrained/` were trained once on 2020–2023; the app only loads them and predicts.
