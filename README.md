# Restaurant Profit Optimization System

Predictive Modeling and Profit Optimization for Multi-Channel Restaurant Operations — Unified Mentor | SkyCity Auckland Restaurants & Bars.

## Setup
1. Keep the supplied `restaurant_operations.csv` at `data/restaurant_operations.csv`.
2. Install: `python -m pip install -r requirements.txt`
3. Run: `streamlit run app.py`

## Implemented requirements
- Total monthly net profit, net profit/order, total channel margin, four channel margins and four channel profit target models.
- Leakage-aware features: channel shares, revenue ratios (retained for descriptive analysis but excluded from model inputs), cost ratios, commission × Uber Eats share, delivery cost × self-delivery share, growth-adjusted demand.
- Predictor-only 1st/99th percentile winsorization; profit and revenue outcomes are not clipped.
- Linear Regression, Random Forest and Gradient Boosting; RMSE, MAE and R²; held-out empirical 90% residual prediction interval.
- Scenario simulation, constrained channel-share optimization, commission and delivery-cost sensitivity.
- Required KPIs, model-derived commission operating ceiling and self-delivery cost threshold, risk exposure indicator and optimization uplift.
- Streamlit pages for overview, prediction, simulation, optimization, sensitivity, model performance, feature importance and business KPIs.

## Important interpretation
The supplied data are cross-sectional/observational, not a verified time series. Scenario predictions are model-based decision support, not causal estimates or guaranteed future results. The empirical prediction interval is based on held-out residual quantiles. The threshold KPIs are explicitly defined screening measures and should be validated with operating cost/accounting data before business deployment.
