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

(assignment09)=

# Assignment #9 (demo). Time series analysis

<img src="https://habrastorage.org/webt/ia/m9/zk/iam9zkyzqebnf_okxipihkgjwnw.jpeg" alt="Open Machine Learning Course" />

**[mlcourse.ai](https://mlcourse.ai) – Open Machine Learning Course**

Author: Mariya Mansurova, analyst and developer on the Yandex.Metrics team. Translated by Ivan Zakharov, ML enthusiast. This material is subject to the terms and conditions of the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. Free use is permitted for any non-commercial purpose.


**Same assignment as a [Kaggle Notebook](https://www.kaggle.com/code/kashnitsky/a9-demo-time-series-analysis) + [solution](https://www.kaggle.com/code/kashnitsky/a9-demo-time-series-analysis-solution).**

**In this assignment, we are using Prophet and ARIMA to analyze the number of views for a Wikipedia [page](https://en.wikipedia.org/wiki/Machine_learning) on Machine Learning.**

**Fill in the cells marked "Your code here" in an editable notebook and submit your answers through the [web form](https://docs.google.com/forms/d/1UYQ_WYSpsV3VSlZAzhSN_YXmyjV7YlTP8EYMg8M8SoM/viewform).**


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
plotly_df(df=df.set_index("date")[["count"]], title="assign9_plot")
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

For Questions 1–3 use the point forecast (`yhat`), not a prediction interval bound. Round counts to the nearest whole view and MAPE to two decimals. Results can vary slightly across versions; select the closest option.

**Question 1:** How many views does Prophet forecast for January 20, 2016?

- 4947
- 3428
- 5229
- 2744


```{code-cell} ipython3
# Your code here
```

Join the predictions to the actual counts by date. Evaluate only the 30 held-out days, using unrounded forecasts.


```{code-cell} ipython3
# Your code here
```

**Question 2:** What is the MAPE (in percent) for the last 30 days?

- 34.58
- 42.42
- 5.39
- 65.91

```{code-cell} ipython3
# Your code here
```

**Question 3:** What is the MAE (in page views) for the last 30 days?

- 355
- 4007
- 601
- 903

```{code-cell} ipython3
# Your code here
```

## Predicting with ARIMA

Use the **training set only** for both remaining questions. Set `ds` as the index, restore a daily frequency with `asfreq("D")`, and use linear interpolation for the two missing dates (February 5 and October 12, 2015). Otherwise a lag of seven observations need not equal one week.


```{code-cell} ipython3
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats

plt.rcParams["figure.figsize"] = (15, 10)
```

**Question 4:** Apply the augmented Dickey–Fuller test (`sm.tsa.stattools.adfuller` with default test settings) to the untransformed, undifferenced training series. At the 5% significance level, what is the decision and the p-value rounded to three decimals?

- Reject the unit-root null, p = 0.102
- Fail to reject the unit-root null, p = 0.102
- Reject the unit-root null, p = 0.001
- Fail to reject the unit-root null, p = 0.001

```{code-cell} ipython3
# Your code here
```

For Question 5, transform the **interpolated training counts** with `scipy.stats.boxcox`, estimating the transformation parameter on those counts. Do not difference the input yourself: `sm.tsa.statespace.SARIMAX` does that internally. For each choice use `order=(p, d, q)`, `seasonal_order=(P, D, Q, 7)`, `enforce_stationarity=False`, `enforce_invertibility=False` and `loglikelihood_burn=37`. This excludes the same 37 initial observations from each likelihood, enough for the largest model's initialization. Fit with `maxiter=200` and check convergence.

**Question 5:** Which of the following four models has the lowest Akaike information criterion (AIC) on the Box–Cox transformed series?

- D = 1, d = 0, Q = 0, q = 2, P = 3, p = 1
- D = 2, d = 1, Q = 1, q = 2, P = 3, p = 1
- D = 1, d = 1, Q = 1, q = 2, P = 3, p = 1
- D = 0, d = 0, Q = 0, q = 2, P = 3, p = 1

```{code-cell} ipython3
# Your code here
```
