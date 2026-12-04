# 🍺 Beverage Demand Forecasting: intermittent B2B demand at product × customer level

![CI](https://github.com/vinnu584/beverage-demand-forecasting/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![LightGBM](https://img.shields.io/badge/model-LightGBM-orange)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Weekly demand forecasting for a beverage manufacturer's B2B sales, at the level of
**product × wholesale customer × week**. It was built as an industry project with a
Munich brewery during my M.Sc. in Data Science & Business Intelligence at ISM Munich.

> **About the data.** The company data is confidential and **not** in this repository.
> `data/synthetic/` holds a generated dataset with the same schema, so the full pipeline
> runs end to end. The results below come from the real data. They are shown only as
> relative metrics and indexed charts: no product names, customers or absolute volumes.

## The problem

- Around 5,200 product–customer series, 51 weeks each (about 265k observations).
- **74% of all weeks have zero sales.** Wholesalers order in batches, so demand is intermittent.
- Demand moves with season, weather, holidays and trade promotions (four promotion types).
- The planning team needs next week's quantity per product and customer.

## Approach

| Step | What it does |
|---|---|
| `data.py` | Reshapes the wide ERP exports (one column per calendar week) into a long panel and joins promotions and weekly external factors. |
| `features.py` | Builds 38 features, all **strictly from past weeks**: lags, rolling means and order frequency, average order size, weeks since the last order, last week's product and customer totals, promotion flags (planned in advance) and weather/calendar. |
| `models.py` | Baselines (last week, 4- and 8-week moving average), a **LightGBM Tweedie** model, and a **two-stage hurdle model**: P(order) × expected order size. |
| `evaluate.py` | **Rolling-origin backtest**: for each of the last 8 weeks, retrain on all earlier weeks and forecast one week ahead. |

The main metric is **WAPE** (total absolute error ÷ total actual volume). It works with zero weeks, unlike MAPE.

## Results (real data, 8-week rolling backtest, KW45–KW52)

| Model | WAPE (product × customer) | WAPE (product level) | WAPE (total) | Bias |
|---|---:|---:|---:|---:|
| Naive (last week) | 76.5% | 40.7% | 22.9% | +3.8% |
| Moving average (4w) | 64.7% | 35.6% | 23.9% | −5.5% |
| Moving average (8w) | 61.0% | 34.4% | 24.4% | −8.0% |
| **LightGBM (Tweedie)** | **50.7%** | **28.0%** | 21.6% | −6.0% |
| LightGBM two-stage (hurdle) | 53.1% | 28.3% | **19.3%** | **−2.8%** |

- **17% lower error than the best baseline** at the most detailed level (50.7% vs 61.0% WAPE).
- The hurdle model's order classifier reaches **ROC-AUC 0.95** for "will this customer order this product next week?".
- The hurdle model has the smallest bias and the best total-level accuracy, which matters for production planning. The Tweedie model is best per product and customer.
- Tweedie variance power and the number of trees were checked on earlier validation weeks (KW41–44, before the test period). The result barely changed (±1 point WAPE), so the defaults were kept.

<p align="center"><img src="reports/project_results/wape_by_model.png" width="680"></p>
<p align="center"><img src="reports/project_results/weekly_forecast_indexed.png" width="680"></p>

**Where it still fails.** The December stock-up (KW49–51) is under-forecast and the Christmas
week (KW52) is heavily over-forecast. With only one year of history the model has never seen a
December, so it cannot learn this pattern yet. A second year of data, or an explicit
holiday-calendar adjustment, is the obvious next step.

**What drives the forecast.** Long-run customer–product levels (expanding and 13-week means) carry
most of the signal. Promotions and weather add a smaller amount on top.

<p align="center"><img src="reports/project_results/feature_importance.png" width="560"></p>

## Lessons from the first version

My first version of this pipeline reported much higher accuracy. When I audited it, I found
problems that made those numbers meaningless, and this repository is the rebuild:

1. **Target leakage.** Rolling features included the week being predicted, and the target column was in the feature set.
2. **Broken lag features.** A loop bug filled "last week's sales" with the first week of the year.
3. **Too little training data.** One row per series (about 5k rows) instead of one row per series and week (265k), so weather and promotion features were constant.
4. **Evaluation used the answer.** The two-stage evaluation chose rows by their true value, and the stages' predictions were misaligned.

Each of these now has a test. `tests/test_pipeline.py` checks that changing future sales never
changes today's features, that `lag_1` really is the previous week, that the backtest only trains
on the past, and that the two stages stay row-aligned.

## Run it

```bash
pip install -r requirements.txt
python scripts/make_synthetic.py                 # regenerate the synthetic data (optional)
python scripts/run_backtest.py --data data/synthetic --out reports/synthetic
pytest -q
```

To use your own data, put `sales.csv`, `promotions.csv` and `external.csv` in the same format into a folder and pass it with `--data`.
Numbers on the synthetic data differ from the results above. It exists to show the pipeline, not to reproduce the results.

## Project structure

```
src/demand/
  data.py        wide exports -> long panel
  features.py    feature engineering (past data only)
  models.py      baselines, LightGBM Tweedie, two-stage hurdle model
  evaluate.py    WAPE, bias, rolling-origin backtest
  synthetic.py   synthetic data with the same schema
scripts/         make_synthetic.py, run_backtest.py
tests/           leakage, alignment and backtest tests
reports/project_results/   anonymised results from the real data
```

## Tech

Python · pandas · LightGBM · scikit-learn · matplotlib · pytest · ruff · GitHub Actions

## Licence

Code: MIT. The company data is confidential and not included; the synthetic data in `data/synthetic/` is free to use.
