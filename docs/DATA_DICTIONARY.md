# Data Dictionary — Bike Sharing (Daily)

Source: [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)

## Target

| Variable | Definition |
|----------|------------|
| `demand` | Total daily bike rentals (`cnt` in source) |

## Features

| Variable | Description |
|----------|-------------|
| `date` | Calendar date |
| `season` | 1=Spring, 2=Summer, 3=Fall, 4=Winter |
| `yr` | 0=2011, 1=2012 |
| `mnth` | Month (1–12) |
| `holiday` | 1 if holiday |
| `weekday` | Day of week (0=Sunday) |
| `workingday` | 1 if neither weekend nor holiday |
| `weathersit` | 1=clear, 2=mist/cloud, 3=light precip, 4=heavy precip |
| `temp` | Normalized temperature (÷41) |
| `atemp` | Normalized feeling temperature |
| `hum` | Normalized humidity |
| `windspeed` | Normalized wind speed |

## Excluded (leakage)

| Variable | Reason |
|----------|--------|
| `casual`, `registered` | Components of `cnt` — using them would leak the target |
| `instant` | Row index |

## Modeling notes

- **731 days** (2011-01-01 → 2012-12-31)
- **Chronological train/test split** — last 20% of days held out
- Regression metrics: RMSE, MAE, MAPE, R²
