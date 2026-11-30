# Marketing Mix Model and Budget What-If

A marketing mix model (MMM) that estimates how weekly revenue relates to spend on five media channels, then uses the fitted model to compare a few ways of splitting the same budget.

> **The data is simulated.** It is the public demo dataset `dt_simulated_weekly` from Meta's open-source [Robyn](https://github.com/facebookexperimental/Robyn) project. No real company is described here. All results are model estimates of association in simulated data. They are not causal effects and not advice for any real budget.

## Question

1. How well can weekly revenue be predicted from trend, seasonality, events, competitor sales and media spend, on weeks the model has not seen?
2. If the same total budget were split differently across channels, how would the model's estimate of revenue change, and how uncertain is that estimate?

## Data

- 208 weeks, 23 Nov 2015 to 11 Nov 2019.
- Columns used: weekly revenue; spend on TV, out-of-home, print, Facebook and search; competitor sales; a newsletter variable; two named events.
- `data/raw/` holds the unmodified file. `data/processed/mmm_clean.csv` is the cleaned version.

Checks and cleaning are in `notebooks/01_data_check.ipynb`:
- No missing values, duplicate dates, negative values or revenue outliers (|z| > 3) were found, and every gap between weeks is 7 days.
- A spend of 0 is treated as the channel being off and kept.
- The `events` text column was turned into two dummy variables (`event1`, `event2`).
- The `newsletter` column repeats one filled value (19401.6538461538) in 32 weeks. These rows are flagged with `newsletter_filled` and kept, rather than treated as real observations.

## What the exploratory analysis showed

(`notebooks/02_eda.ipynb`, figures in `reports/figures/`)

- Strong yearly seasonality: revenue peaks around November to January and is lowest around June.
- Trend is close to flat: average revenue of the last 52 weeks is 0.8% above the first 52 weeks.
- Spend is uneven. Out-of-home is 62% of total spend over the whole period but fell over time. Search is the only channel active in most weeks (176 of 208).
- Competitor sales has a 0.92 correlation with revenue. Raw correlations of media channels with revenue are weak (0.10 to 0.44) because seasonality dominates, so they say little about channel effect on their own.

## Method

Code: `src/mmm.py`

- **Features:** linear trend; yearly seasonality (3 sine/cosine pairs); event dummies; newsletter and its filled-value flag; optionally competitor sales; and each media channel after two transforms:
  - *adstock*: part of a week's spend effect carries into following weeks (geometric decay);
  - *saturation*: `1 - exp(-x / scale)`, so extra spend adds less and less.
- **Not used:** Facebook impressions and search clicks. They sit between spend and revenue, and including them would distort the spend coefficients.
- **Model:** ridge regression on standardized features.
- **Split:** first 166 weeks for training, last 42 weeks (28 Jan to 11 Nov 2019) for testing. The test weeks were not used to choose any setting.
- **Tuning:** adstock decay, saturation scale per channel and ridge strength were chosen by expanding-window cross-validation inside the training weeks only.
- **Baselines:** last week's revenue, and revenue of the same week one year earlier.

## Results on the test weeks

| Model | Test MAPE |
|---|---|
| Baseline: last week's revenue | 17.80% |
| Baseline: same week last year | 20.69% |
| Seasonality, trend and events only (no media) | 14.81% |
| With media, no competitor sales | 14.64% |
| Seasonality, trend, events and competitor sales (**no media**) | **8.34%** |
| With media and competitor sales | 11.53% |

![Test predictions](reports/figures/05_test_predictions.png)

**Main finding: media spend did not improve forecast accuracy in this dataset.** The best model on the test weeks is the one with seasonality and competitor sales only. Adding media (with adstock and saturation) made it worse, 8.34% to 11.53%. A plain regression on raw spend also did not beat it in a separate check (about 7.7% to 7.9% in `src/check_raw_spend_ols.py`, which compares unregularised and ridge versions on the same split and on rolling 13-week windows). Competitor sales is probably acting as a proxy for overall market demand, but I have not verified that.

How to read this:
- Every model beat both baselines on the test weeks, but "media and competitor sales" is not the best of them.
- Forecast accuracy is not the same goal as measuring channel effects. A media model can be useful for attribution even when it does not forecast better. Here, though, the evidence for any channel effect is weak, and the what-if below should be read as an illustration of the method, not as a finding about the channels.
- Without competitor sales, adding media to the seasonality-only model barely helped on the test weeks (14.81% to 14.64%), even though it helped in cross-validation (20.28% to 12.64%). Most of the predictive power comes from seasonality and competitor sales.
- The test set is one split of 42 weeks, so the gaps between models are not precise. With only 208 rows I would not claim any ranking beyond "no-media model is at least as good as the media models".
- The "last week" baseline is not the same task as the model. It uses last week's actual revenue, while the model uses the spend of the week being predicted.
- The revenue spike in late April 2019 (the second event week) was not captured by any model.
- Fitted settings such as the TV carryover rate come from 208 weeks and should not be read as precise.

## Macroeconomic variables from the FRED API

The code pulls two monthly series from the [FRED API](https://fred.stlouisfed.org/docs/api/fred/) (US consumer sentiment `UMCSENT`, US unemployment rate `UNRATE`) and tests whether either improves the media and competitor model. Monthly values from Jan 2015 to Dec 2019 are cached in `data/raw/fred_macro.csv`.

- Each week gets the value of the previous calendar month, so no week uses a number that had not yet been published.
- The rule was fixed before looking at results: a variable is added only if it lowers cross-validation error on the training weeks. Test error is reported for transparency but not used to choose.
- The simulated dataset does not say which country it represents. These US series are used as an example of the data-pull and join process and a check, not because they are known to be linked to this data.

| Model | CV MAPE (training weeks) | Test MAPE |
|---|---|---|
| Media and competitor sales (reference for this test) | 11.03% | 11.53% |
| + consumer sentiment | 11.66% | 12.10% |
| + unemployment rate | 11.75% | 13.99% |

Neither variable improved the model, so neither is in the final model. This is the expected outcome for macro series with no known link to the simulated data.

## Budget what-if

Code: the last section of `src/mmm.py`. Table: `reports/whatif_results.csv`.

For the last 52 weeks, the total budget (1,787,691) and each channel's weekly timing were kept, and only the split across channels was changed. The model was refit on all 208 weeks. The range comes from refitting 500 times on block-bootstrapped weeks (blocks of 8 weeks).

| Scenario | Estimated change in 52-week revenue | % | 5% to 95% range |
|---|---|---|---|
| Move 50% of out-of-home to TV | +1,922,087 | +2.07% | 1,116,876 to 4,498,448 |
| Move 50% of out-of-home to search | +2,601 | 0.00% | -1,087,501 to 767,816 |
| Move 50% of out-of-home to TV and search | +1,017,392 | +1.09% | 383,863 to 2,414,785 |
| Move 100% of out-of-home to TV and search | +1,796,855 | +1.93% | 448,600 to 4,502,547 |

![What-if](reports/figures/06_whatif.png)

In this model, shifting budget to TV gives the largest estimated gain, about 2%. Shifting to search makes almost no difference. The gains are small.

**Treat this as a demonstration of the method.** The media model used here did not forecast better than a model without media (see the results above), so these channel estimates have weak support. The what-if shows how to run a budget scenario with uncertainty ranges, not which channel is better.

## Limitations

- **Simulated data.** Nothing here describes a real business.
- **Association, not causation.** Spend may have been placed in busy periods, and the model cannot separate that from an effect of spend.
- **Small sample.** 208 rows, with 17 model features (competitor version) and 11 tuned settings (adstock decay and saturation scale for 5 channels, plus ridge strength). Overfitting is a real risk, as the gap between cross-validation and test results for media shows.
- **Extrapolation in the what-if.** The TV scenarios raise peak weekly TV spend to 1.39 times the highest week seen in the data, and search scenarios to 1.46 times. The model has no data at those levels.
- **Ranges are too narrow.** The bootstrap reflects sampling noise only. It keeps the chosen adstock and saturation settings and the model form fixed, so the true uncertainty is larger than the ranges shown.
- **Out-of-home is small in the final year.** It is about 25% of the last-52-week budget and its peak weekly spend is 13% of its historical peak, so "move 50%" is a modest amount of money.
- **Macroeconomic variables did not help.** Two FRED series were tested and neither was kept (see above). Only two series were tried, and they were not linked to the simulated data's country, which is unknown.

## Interactive demo (Streamlit)

```
streamlit run app.py
```

Opens a small web app where you can pick a preset budget split or use custom sliders, then see the estimated 52-week revenue change and a 5–95% bootstrap range. The first load builds 500 bootstrap models and can take about a minute; later interactions are fast. The app shows the same disclaimer as this README: simulated data, association only, and the media model did not beat the no-media baseline on the test weeks.

Engine: `src/whatif_engine.py`. UI: `app.py`.

## Reproduce

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src/mmm.py        # fits models, tests macro variables, runs the what-if, writes reports/
streamlit run app.py     # interactive what-if demo
```

The FRED series are cached in `data/raw/fred_macro.csv`, so the script runs without an API key. To refresh them, put `FRED_API_KEY=your_key` in a `.env` file (ignored by git) and delete the cached file.

The notebooks in `notebooks/` run the data checks and exploratory analysis (`src/build_eda_notebook.py` rebuilds the EDA notebook).

`notebooks/MMM_step_by_step.ipynb` is the whole project in one notebook, written as a teaching version in Vietnamese (a code cell followed by an explanation): data checks, exploratory analysis, `statsmodels` formula regression, a naive model against a MMM, the FRED API step, contribution, ROAS, response curves, marginal ROAS and the budget what-if with bootstrap ranges. It uses unregularised regression (OLS), so some numbers differ slightly from the ridge version in `src/mmm.py` (for example TV in the what-if: +2.44% against +2.07%). It also runs on Colab with no uploads.

`notebooks/mmm_colab.ipynb` is a self-contained notebook version of `src/mmm.py`. It downloads the raw data from the Robyn repository, cleans it, and runs the full analysis, so it works on Google Colab with no uploads. For the FRED step, add a free API key as a Colab Secret named `FRED_API_KEY` (or paste it when asked). It gives the same numbers as the script. (`src/build_colab_notebook.py` rebuilds it.)

## Data source and license

Macro series: FRED, Federal Reserve Bank of St. Louis (University of Michigan consumer sentiment, U.S. Bureau of Labor Statistics unemployment rate). This product uses the FRED API but is not endorsed or certified by the Federal Reserve Bank of St. Louis.

`dt_simulated_weekly` comes from the Robyn repository by Meta Platforms, Inc., used under that repository's open-source license. Please see the Robyn repository for the dataset and license terms.
