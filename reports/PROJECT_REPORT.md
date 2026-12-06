# Project Report: Daily Bike Demand Forecasting

**Author:** Barrington Miller  
**Repository:** [github.com/Bgmiller50/bike-demand-forecasting](https://github.com/Bgmiller50/bike-demand-forecasting)

---

## 1. Executive Summary

This project forecasts **daily bike rental demand** using 731 days of Washington D.C. bikeshare data. Unlike classification-focused portfolio projects, this demonstrates **regression**, **time-aware validation**, and **forecasting evaluation metrics**.

**Key result:** Gradient Boosting achieved **R² 0.717**, **RMSE 996**, and **MAPE 20.8%** on a chronologically held-out test period.

---

## 2. Why This Project (Well-Rounded DS)

| Skill | This project | Prior projects |
|-------|--------------|----------------|
| **Regression** | ✅ Primary task | Classification |
| **Time series split** | ✅ Chronological | Random stratified |
| **Metrics** | RMSE, MAE, MAPE, R² | ROC-AUC, sensitivity |
| **SQL analytics** | ✅ DuckDB | ✅ |
| **Leakage awareness** | Excludes casual/registered | Clinical metrics |

---

## 3. Data

| Item | Detail |
|------|--------|
| Source | UCI Bike Sharing (daily) |
| Days | 731 (2011–2012) |
| Target | `demand` (total daily rentals) |
| Features | 11 (calendar, weather, seasonality) |

---

## 4. Methodology

```
UCI zip → clean (drop leakage cols) → EDA → SQL analytics
    → chronological 80/20 split → Ridge vs RF vs Gradient Boosting
    → TimeSeriesSplit CV → RMSE/MAPE evaluation → feature importance
```

### Critical design choice
**Excluded `casual` and `registered`** — they sum to the target and would create perfect leakage.

### Temporal validation
Train: 2011-01-01 → 2012-08-06 (584 days)  
Test: 2012-08-07 → 2012-12-31 (147 days)

---

## 5. Results

| Model | Test RMSE | Test MAPE | R² |
|-------|-----------|-----------|-----|
| Ridge | 1,162 | 26.1% | 0.616 |
| Random Forest | 1,116 | 23.3% | 0.646 |
| **Gradient Boosting** | **996** | **20.8%** | **0.717** |

### Top demand drivers
1. Temperature (`temp`)
2. Year trend (`yr`)
3. Season
4. Humidity
5. Working day flag

---

## 6. Recommendations

1. **Fleet planning:** use weather forecasts + seasonality for daily capacity allocation.
2. **Add lag features** (prior-day demand) for model v2 — standard time series upgrade.
3. **Monitor MAPE by season** — winter low-volume days may need separate models.

---

## 7. Limitations

- Daily granularity only (hourly data available but not used)
- No external events (strikes, station expansions)
- 2-year window — limited long-term trend data

---

## 8. Reproducibility

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make pipeline && make test
```

Tests run automatically on every push and pull request via GitHub Actions (Python 3.11).

**Barrington Miller** — [GitHub](https://github.com/Bgmiller50) · barringtonmiller55@gmail.com
