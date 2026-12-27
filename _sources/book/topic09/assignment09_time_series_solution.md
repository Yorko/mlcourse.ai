---
jupytext:
  formats: md:myst
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

(assignment09_solution)=

# Assignment #9 (demo). Time series analysis. Solution

<img src="https://habrastorage.org/webt/ia/m9/zk/iam9zkyzqebnf_okxipihkgjwnw.jpeg" alt="Open Machine Learning Course" />

**[mlcourse.ai](https://mlcourse.ai) – Open Machine Learning Course**

Author: Mariya Mansurova, analyst and developer on the Yandex.Metrics team. Translated by Ivan Zakharov, ML enthusiast. This material is subject to the terms and conditions of the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. Free use is permitted for any non-commercial purpose.

**Same assignment as a [Kaggle Notebook](https://www.kaggle.com/code/kashnitsky/a9-demo-time-series-analysis) + [solution](https://www.kaggle.com/code/kashnitsky/a9-demo-time-series-analysis-solution).**

**In this assignment, we are using Prophet and ARIMA to analyze the number of views for a Wikipedia [page](https://en.wikipedia.org/wiki/Machine_learning) on Machine Learning.**

**Compare your answers with those marked [+] below. You can submit your answers through the [web form](https://docs.google.com/forms/d/1UYQ_WYSpsV3VSlZAzhSN_YXmyjV7YlTP8EYMg8M8SoM/viewform).**


```{code-cell} ipython3
from pathlib import Path

import numpy as np
import pandas as pd
from plotly import graph_objs as go
from IPython.display import display, IFrame
```

```{code-cell} ipython3
def plotly_df(df, title="", width=800, height=500):
    """Visualize all the dataframe columns as line plots."""
    common_kw = dict(x=df.index, mode="lines")
    data = [go.Scatter(y=df[c], name=c, **common_kw) for c in df.columns]
    fig = go.Figure(data=data, layout=dict(title=title))

    # Save a standalone chart for the static book. In a notebook, use fig.show().
    plot_dir = Path("../../_static/plotly_htmls")
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_path = plot_dir / (title.replace(" ", "_") + ".html")
    fig.write_html(plot_path, auto_open=False)
    display(IFrame(plot_path.as_posix(), width=width, height=height))
```

## Data preparation

We treat the lone zero count as missing rather than a genuine day with no views. Prophet can fit irregular observations, but we will restore a daily grid for the ARIMA analysis.


```{code-cell} ipython3
local_csv = Path("../../../data/wiki_machine_learning.csv")
DATA_PATH = "https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/"
df = pd.read_csv(
    local_csv if local_csv.is_file() else DATA_PATH + "wiki_machine_learning.csv",
    sep=" ",
    index_col=0,
).sort_values("date")
df = df[df["count"] != 0]
df.head()
```


```{code-cell} ipython3
df.shape
```

## Predicting with Prophet

Hold out the last 30 days (December 22, 2015 through January 20, 2016). Fit `Prophet()` with its default settings on the earlier observations only. Use `make_future_dataframe` and `predict` to forecast daily page views, and inspect the forecast and its components.


```{code-cell} ipython3
df["date"] = pd.to_datetime(df["date"])
```


```{code-cell} ipython3
plotly_df(df=df.set_index("date")[["count"]], title="assign9_plot_solution")
```


```{code-cell} ipython3
from prophet import Prophet
```


```{code-cell} ipython3
predictions = 30

df = df[["date", "count"]]
df.columns = ["ds", "y"]
df.tail()
```


```{code-cell} ipython3
train_df = df.iloc[:-predictions].copy()
```


```{code-cell} ipython3
m = Prophet()
m.fit(train_df);
```


```{code-cell} ipython3
future = m.make_future_dataframe(periods=predictions)
future.tail()
```


```{code-cell} ipython3
forecast = m.predict(future)
forecast[["ds", "yhat"]].tail()
```

For Questions 1–3 use the point forecast (`yhat`), not a prediction interval bound. Round counts to the nearest whole view and MAPE to two decimals. Results can vary slightly across versions; select the closest option.

**Question 1:** How many views does Prophet forecast for January 20, 2016?

- 4947
- 3428 **[+]**
- 5229
- 2744


```{code-cell} ipython3
m.plot(forecast);
```


```{code-cell} ipython3
m.plot_components(forecast);
```


```{code-cell} ipython3
cmp_df = forecast.set_index("ds")[["yhat", "yhat_lower", "yhat_upper"]].join(
    df.set_index("ds")
)
```


```{code-cell} ipython3
cmp_df = cmp_df.tail(predictions)
cmp_df["e"] = cmp_df["y"] - cmp_df["yhat"]
cmp_df["p"] = 100 * cmp_df["e"] / cmp_df["y"]
print(f"MAPE = {cmp_df.p.abs().mean():.2f}%")
print(f"MAE = {cmp_df.e.abs().mean():.2f} views")
```

With Prophet 1.6.0, the January 20 forecast rounds to 3,428 views. The 30-day MAPE is about 34.58% and the MAE is about 601 views.

**Question 2:** What is the MAPE (in percent) for the last 30 days?

- 34.58 **[+]**
- 42.42
- 5.39
- 65.91

**Question 3:** What is the MAE (in page views) for the last 30 days?

- 355
- 4007
- 601 **[+]**
- 903

## Predicting with ARIMA

Use the **training set only** for both remaining questions. Set `ds` as the index, restore a daily frequency with `asfreq("D")`, and use linear interpolation for the two missing dates (February 5 and October 12, 2015). Otherwise a lag of seven observations need not equal one week.


```{code-cell} ipython3
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats

plt.rcParams["figure.figsize"] = (15, 10)
```

```{code-cell} ipython3
train_df = train_df.set_index("ds").asfreq("D")
print(train_df[train_df.y.isna()])
train_df["y"] = train_df.y.interpolate()
```

**Question 4:** Apply the augmented Dickey–Fuller test (`sm.tsa.stattools.adfuller` with default test settings) to the untransformed, undifferenced training series. At the 5% significance level, what is the decision and the p-value rounded to three decimals?

- Reject the unit-root null, p = 0.102
- Fail to reject the unit-root null, p = 0.102 **[+]**
- Reject the unit-root null, p = 0.001
- Fail to reject the unit-root null, p = 0.001

```{code-cell} ipython3
def adf_pvalue(series):
    return sm.tsa.stattools.adfuller(series, result_object=True).pvalue


sm.tsa.seasonal_decompose(train_df.y, period=7).plot()
print(f"Augmented Dickey–Fuller test: p={adf_pvalue(train_df.y):.6f}")
```

The p-value exceeds 0.05. This is insufficient evidence to reject a unit root, not proof of nonstationarity. As a diagnostic, let's difference the series at lag seven and test again.

```{code-cell} ipython3
y_diff = train_df.y.diff(7).dropna()
sm.tsa.seasonal_decompose(y_diff, period=7).plot()
print(f"Augmented Dickey–Fuller test: p={adf_pvalue(y_diff):.3g}")
```

We now reject the unit-root null. Inspect the autocorrelation and partial autocorrelation for clues about possible model orders.

```{code-cell} ipython3
fig, axes = plt.subplots(2, 1)
sm.graphics.tsa.plot_acf(y_diff, lags=48, ax=axes[0])
sm.graphics.tsa.plot_pacf(y_diff, lags=48, ax=axes[1], method="ywm");
```

For Question 5, transform the **interpolated training counts** with `scipy.stats.boxcox`, estimating the transformation parameter on those counts. Do not difference the input yourself: `sm.tsa.statespace.SARIMAX` does that internally. For each choice use `order=(p, d, q)`, `seasonal_order=(P, D, Q, 7)`, `enforce_stationarity=False`, `enforce_invertibility=False` and `loglikelihood_burn=37`. This excludes the same 37 initial observations from each likelihood, enough for the largest model's initialization. Fit with `maxiter=200` and check convergence.

**Question 5:** Which of the following four models has the lowest Akaike information criterion (AIC) on the Box–Cox transformed series?

- D = 1, d = 0, Q = 0, q = 2, P = 3, p = 1 **[+]**
- D = 2, d = 1, Q = 1, q = 2, P = 3, p = 1
- D = 1, d = 1, Q = 1, q = 2, P = 3, p = 1
- D = 0, d = 0, Q = 0, q = 2, P = 3, p = 1

We can run the same search on the original and transformed scales. Compare AIC **within** each table, not across transformations: the likelihoods refer to different response scales.

```{code-cell} ipython3
# Each tuple is (p, d, q, P, D, Q), in the order used by statsmodels.
candidates = [
    (1, 0, 2, 3, 1, 0),
    (1, 1, 2, 3, 2, 1),
    (1, 1, 2, 3, 1, 1),
    (1, 0, 2, 3, 0, 0),
]


def compare_models(series, candidates):
    fits = {}
    for params in candidates:
        model = sm.tsa.statespace.SARIMAX(
            series,
            order=params[:3],
            seasonal_order=(*params[3:], 7),
            enforce_stationarity=False,
            enforce_invertibility=False,
            loglikelihood_burn=37,
        ).fit(disp=False, maxiter=200)
        if not model.mle_retvals["converged"] or not np.isfinite(model.aic):
            raise RuntimeError(f"Check the fit for {params} before comparing AICs.")
        fits[params] = model
    table = pd.DataFrame(
        [(params, fit.aic) for params, fit in fits.items()],
        columns=["parameters", "AIC"],
    )
    display(table.sort_values("AIC"))
    return min(fits.values(), key=lambda fit: fit.aic)


raw_model = compare_models(train_df.y, candidates)
```

Now repeat the comparison on the transformed scale specified in Question 5.

```{code-cell} ipython3
train_df["y_box"], lmbda = stats.boxcox(train_df.y)
print(f"Box–Cox parameter: {lmbda:.6f}")
best_model = compare_models(train_df.y_box, candidates)
```

The first option has the lowest AIC (about 3212.44). The third is close. AIC ranks fits under the stated conditions; it does not guarantee a smaller forecast error on new data.

```{code-cell} ipython3
print(best_model.summary())
```

Exclude the initialization period from the residual diagnostics too. Look for remaining autocorrelation as well as a nonzero mean. A one-sample t-test is only a rough check when errors may be correlated.

```{code-cell} ipython3
residuals = best_model.resid.iloc[best_model.loglikelihood_burn:]
fig, axes = plt.subplots(2, 1)
residuals.plot(ax=axes[0], ylabel="Residuals")
sm.graphics.tsa.plot_acf(residuals, lags=48, ax=axes[1])
print(f"One-sample t-test: p={stats.ttest_1samp(residuals, 0).pvalue:.6f}")
print(f"Augmented Dickey–Fuller test: p={adf_pvalue(residuals):.3g}")
```

Return to page views with the inverse transformation. The fitted values use the training data; only the final 30 days are out-of-sample forecasts. Back-transforming a point prediction does not generally give the mean on the original scale.

```{code-cell} ipython3
from scipy.special import inv_boxcox

fitted = best_model.fittedvalues.loc[residuals.index]
forecast_box = best_model.forecast(steps=predictions)
ax = df.set_index("ds").y.tail(200).plot(label="Observed")
inv_boxcox(fitted, lmbda).tail(200 - predictions).plot(ax=ax, label="Fitted")
inv_boxcox(forecast_box, lmbda).plot(ax=ax, label="Forecast")
ax.axvline(train_df.index[-1], color="gray", linestyle="--")
ax.set_ylabel("Wikipedia page views")
ax.legend();
```

```{note}
**Optional extension.** To explore the original 384-model grid, import `product` from `itertools` and pass `product(range(2), range(2), range(4), range(4), range(3), range(2))` as the second argument to `compare_models` (in order: `p, d, q, P, D, Q`). Create a fresh iterator for each scale. For this longer search, log and skip fits that raise `ValueError` or `np.linalg.LinAlgError`, fail to converge, or return a nonfinite AIC. Inspect the leading candidates' residuals and compare forecasts on a separate validation window before choosing one. The grid does not change the four choices in Question 5.
```

```{admonition} Ready for the real challenge? Next step: Bonus Assignment 9
:class: tip

Cracked the ARIMA demo? Attack time series forecasting with **feature engineering, feature selection, and linear models** rivaling ARIMA in [Bonus Assignment 9](bonus09) (full assignment + reference solution included in the Bonus Assignments pack).
```
