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

(topic09_part1)=

# Topic 9. Part 1. Time series analysis in Python

<img src="https://habrastorage.org/webt/ia/m9/zk/iam9zkyzqebnf_okxipihkgjwnw.jpeg" alt="Open Machine Learning Course" />

**[mlcourse.ai](https://mlcourse.ai) – Open Machine Learning Course**


Author: [Dmitriy Sergeyev](https://github.com/DmitrySerg), Data Scientist @ Zeptolab, lecturer in the Center of Mathematical Finance in MSU. Translated by: @borowis. This material is subject to the terms and conditions of the [Creative Commons CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. Free use is permitted for any non-commercial purpose.


We continue our open machine learning course with a new article on time series.

Let's take a look at how to work with time series in Python: what methods and models we can use for prediction, what double and triple exponential smoothing are, what to do if stationarity is not your favorite thing, how to build SARIMA and stay alive, how to make predictions using XGBoost... In addition, all of this will be applied to (harsh) real-world examples.

## Article outline

```{contents}
```

In my day-to-day job, I encounter time-series related tasks almost every day. The most frequent questions asked are the following: what will happen with our metrics in the next day/week/month/etc., how many users will install our app, how much time will they spend online, how many actions will users complete, and so on. We can approach these prediction tasks using different methods depending on the required quality of the prediction, length of the forecast period, and, of course, the time within which we have to choose features and tune parameters to achieve desired results.

# Introduction

We begin with a simple [definition](https://en.wikipedia.org/wiki/Time_series) of time series:
> *Time series* are a series of data points indexed (or listed or graphed) in time order.

Therefore, the data is organized by relatively deterministic timestamps, and may, compared to random sample data, contain additional information that we can extract.

Let's import some libraries. First, we will need the [statsmodels](https://www.statsmodels.org/stable/index.html) library, which has many statistical modeling functions, including time series. For R aficionados who had to move to Python, `statsmodels` will definitely look more familiar since it supports model definitions like 'Wage ~ Age + Education'.


```{code-cell} ipython3
import matplotlib.pyplot as plt  # plots
import numpy as np  # vectors and matrices
import pandas as pd  # tables and data manipulations
import seaborn as sns  # more plots

from itertools import product
from pathlib import Path

import statsmodels.api as sm
import statsmodels.tsa.api as smt
from scipy.optimize import minimize

sns.set_theme()
%config InlineBackend.figure_format = 'retina'
```

As an example, let's look at real mobile game data. Specifically, we will look into ads watched per hour and in-game currency spend per day:


```{code-cell} ipython3
# Prefer the local course data; fall back to GitHub in a standalone notebook.
local_data = Path("../../../data")
DATA_PATH = "https://raw.githubusercontent.com/Yorko/mlcourse.ai/main/data/"
```

```{code-cell} ipython3
def read_series(filename, date_format, frequency):
    path = local_data / filename
    frame = pd.read_csv(
        path if path.is_file() else DATA_PATH + filename,
        index_col="Time", parse_dates=["Time"], date_format=date_format,
    )
    return frame.asfreq(frequency)


ads = read_series("ads.csv", "ISO8601", "h")
currency = read_series("currency.csv", "%m/%d/%y", "D")
print(ads.isna().sum(), currency.isna().sum(), sep="\n")
```

```{code-cell} ipython3
plt.figure(figsize=(12, 8))
plt.plot(ads.Ads)
plt.title("Ads watched (hourly data)")
plt.grid(True)
plt.show()
```

```{code-cell} ipython3
plt.figure(figsize=(15, 7))
plt.plot(currency.GEMS_GEMS_SPENT)
plt.title("In-game currency spent (daily data)")
plt.grid(True)
plt.show()
```

## Forecast quality metrics

Before we begin forecasting, let's understand how to measure the quality of our predictions and take a look at the most commonly used metrics.

- [R squared](https://scikit-learn.org/stable/modules/model_evaluation.html#r2-score-the-coefficient-of-determination): coefficient of determination for nonconstant targets, relative to predicting their mean, $(-\infty, 1]$

$R^2 = 1 - \frac{SS_{res}}{SS_{tot}}$

```python
sklearn.metrics.r2_score
```
---
- [Mean Absolute Error](https://scikit-learn.org/stable/modules/model_evaluation.html#mean-absolute-error): this is an interpretable metric because it has the same unit of measurement as the initial series, $[0, +\infty)$

$MAE = \frac{\sum\limits_{i=1}^{n} |y_i - \hat{y}_i|}{n}$

```python
sklearn.metrics.mean_absolute_error
```
---
- [Median Absolute Error](https://scikit-learn.org/stable/modules/model_evaluation.html#median-absolute-error): again, an interpretable metric that is particularly interesting because it is robust to outliers, $[0, +\infty)$

$MedAE = \operatorname{median}(|y_1 - \hat{y}_1|, ... , |y_n - \hat{y}_n|)$

```python
sklearn.metrics.median_absolute_error
```
---
- [Mean Squared Error](https://scikit-learn.org/stable/modules/model_evaluation.html#mean-squared-error): the most commonly used metric that gives a higher penalty to large errors and vice versa, $[0, +\infty)$

$MSE = \frac{1}{n}\sum\limits_{i=1}^{n} (y_i - \hat{y}_i)^2$

```python
sklearn.metrics.mean_squared_error
```
---
- [Mean Squared Logarithmic Error](https://scikit-learn.org/stable/modules/model_evaluation.html#mean-squared-logarithmic-error): MSE on the log-one-plus scale. For nonnegative counts, this gives less weight to large absolute errors at high counts, $[0, +\infty)$

$MSLE = \frac{1}{n}\sum\limits_{i=1}^{n} (\log(1+y_i) - \log(1+\hat{y}_i))^2$

```python
sklearn.metrics.mean_squared_log_error
```
---
- Mean Absolute Percentage Error: average the absolute **relative** errors and express the result as a percentage. Each error is divided by the magnitude of its own actual value before averaging, so this is not simply a rescaled MAE. Its range is $[0, +\infty)$.

$MAPE = \frac{100}{n}\sum\limits_{i=1}^{n} \frac{|y_i - \hat{y}_i|}{|y_i|}$

```{code-cell} ipython3
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_squared_log_error


def mean_absolute_percentage_error(y_true, y_pred):
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100
```

```{note}
MAPE is undefined for any $y_i=0$ and can be dominated by small nonzero observations. Dropping zeros would hide errors on those days; consider MAE instead. MSLE, in contrast, is defined at zero because it uses $\log(1+y)$. Both datasets here have positive observations.
```

Now that we know how to measure the quality of the forecasts, let's see what metrics we can use and how to translate the results for the boss. After that, one small detail remains - building the model.

# Move, smooth, evaluate

Let's start with a naive hypothesis: "tomorrow will be the same as today". However, instead of a model like $\hat{y}_{t} = y_{t-1}$ (which is actually a great baseline for any time series prediction problems and sometimes is impossible to beat), we will assume that the future value of our variable depends on the average of its $k$ previous values. Therefore, we will use the **moving average**.

$\hat{y}_{t} = \frac{1}{k} \displaystyle\sum^{k}_{n=1} y_{t-n}$


```{code-cell} ipython3
def moving_average(series, n):
    """
        Calculate average of last n observations
    """
    return np.average(series[-n:])


moving_average(ads, 24)  # next-hour prediction from the last 24 hours
```

For a longer horizon we would have to substitute forecasts for observations not yet available, which can compound errors. But moving average has another use case - smoothing the original time series to identify trends. Pandas has an implementation available with [`DataFrame.rolling(window).mean()`](https://pandas.pydata.org/pandas-docs/stable/reference/api/pandas.DataFrame.rolling.html). The wider the window, the smoother the trend. In the case of very noisy data, which is often encountered in finance, this procedure can help detect common patterns.


```{code-cell} ipython3
def plotMovingAverage(
    series, window, plot_intervals=False, scale=1.96, plot_anomalies=False
):

    """
        series - dataframe with timeseries
        window - rolling window size
        plot_intervals - show heuristic bands
        plot_anomalies - show anomalies

    """
    rolling_mean = series.shift(1).rolling(window=window).mean()

    plt.figure(figsize=(15, 5))
    plt.title("Moving average\n window size = {}".format(window))
    plt.plot(rolling_mean, "g", label="Rolling mean trend")

    # Estimate descriptive bands from the historical errors
    if plot_intervals:
        mae = mean_absolute_error(series[window:], rolling_mean[window:])
        deviation = np.std((series - rolling_mean).iloc[window:].to_numpy())
        lower_bound = rolling_mean - (mae + scale * deviation)
        upper_bound = rolling_mean + (mae + scale * deviation)
        plt.plot(upper_bound, "r--", label="Upper / lower bound")
        plt.plot(lower_bound, "r--")

        # Having the intervals, find abnormal values
        if plot_anomalies:
            anomalies = series.where((series < lower_bound) | (series > upper_bound))
            plt.plot(anomalies, "ro", markersize=10)

    plt.plot(series[window:], label="Actual values")
    plt.legend(loc="upper left")
    plt.grid(True)
```

Let's smooth by the previous 4 hours.


```{code-cell} ipython3
plotMovingAverage(ads, 4)
```

Now let's try smoothing by the previous 12 hours.


```{code-cell} ipython3
plotMovingAverage(ads, 12)
```

Now smoothing with the previous 24 hours, we get the daily trend.


```{code-cell} ipython3
plotMovingAverage(ads, 24)
```

A 24-hour average smooths out much of the daily cycle. More ads were watched over the weekend in this short sample. With just one weekend, we cannot infer a general pattern or its cause.

We can draw bands around the rolling forecast using the mean absolute error plus a multiple of the error standard deviation. These are **heuristic thresholds**, not 95% confidence intervals. Here we estimate them retrospectively; in production, calibrate them on earlier data only.

```{code-cell} ipython3
plotMovingAverage(ads, 4, plot_intervals=True)
```

Now, let's create a simple anomaly detection system with the help of moving average. Unfortunately, in this particular dataset, everything is more or less normal, so we will intentionally make one of the values abnormal in our dataframe `ads_anomaly`.


```{code-cell} ipython3
ads_anomaly = ads.copy()
ads_anomaly.iloc[-20] = ads_anomaly.iloc[-20] * 0.2  # say we have 80% drop of ads
```

Let's see if this simple method can catch the anomaly.


```{code-cell} ipython3
plotMovingAverage(ads_anomaly, 4, plot_intervals=True, plot_anomalies=True)
```

Neat! What about the second series?


```{code-cell} ipython3
plotMovingAverage(
    currency, 7, plot_intervals=True, plot_anomalies=True
)  # weekly smoothing
```

Oh no, this was not as great! Here, we can see the downside of our simple approach – it did not capture the monthly seasonality in our data and marked almost all 30-day peaks as anomalies. If you want to avoid false positives, it is best to consider more complex models.

**Weighted average** is a simple modification to the moving average. The weights sum up to `1` with larger weights assigned to more recent observations.


$\hat{y}_{t} = \displaystyle\sum^{k}_{n=1} \omega_n y_{t-n}$


```{code-cell} ipython3
def weighted_average(series, weights):
    """
        Calculate weighted average on the series.
        Assuming weights are sorted in descending order
        (larger weights are assigned to more recent observations).
    """
    result = 0.0
    for n in range(len(weights)):
        result += series.iloc[-n - 1] * weights[n]
    return float(result)
```


```{code-cell} ipython3
weighted_average(ads.Ads, [0.6, 0.3, 0.1])
```


```{code-cell} ipython3
# just checking
0.6 * ads.Ads.iloc[-1] + 0.3 * ads.Ads.iloc[-2] + 0.1 * ads.Ads.iloc[-3]
```

## Exponential smoothing

Now, let's see what happens if, instead of weighting the last $k$ values of the time series, we start weighting all available observations while exponentially decreasing the weights as we move further back in time. There exists a formula for **[exponential smoothing](https://en.wikipedia.org/wiki/Exponential_smoothing)** that will help us with this:

$$\ell_t = \alpha y_t + (1-\alpha)\ell_{t-1}, \qquad \hat y_{t+1}=\ell_t.$$

Here the smoothed level is a weighted average of the current observation and the previous level. It is the forecast for the *next* time step. The $\alpha$ weight is called a smoothing factor. It defines how quickly we will "forget" the last available true observation. The smaller $\alpha$ is, the more influence the previous observations have and the smoother the series is.

Exponentiality is hidden in the recursiveness of the function – we multiply by $(1-\alpha)$ each time, which already contains a multiplication by $(1-\alpha)$ of previous model values.


```{code-cell} ipython3
def exponential_smoothing(series, alpha):
    """
        series - dataset with timestamps
        alpha - float [0.0, 1.0], smoothing parameter
    """
    series = np.asarray(series)
    result = [series[0]]  # first value is same as series
    for n in range(1, len(series)):
        result.append(alpha * series[n] + (1 - alpha) * result[n - 1])
    return result
```


```{code-cell} ipython3
def plotExponentialSmoothing(series, alphas):
    """
        Plots exponential smoothing with different alphas

        series - dataset with timestamps
        alphas - list of floats, smoothing parameters

    """
    with plt.style.context("bmh"):
        plt.figure(figsize=(15, 7))
        for alpha in alphas:
            plt.plot(
                exponential_smoothing(series, alpha), label="Alpha {}".format(alpha)
            )
        plt.plot(series.values, "c", label="Actual")
        plt.legend(loc="best")
        plt.axis("tight")
        plt.title("Exponential Smoothing")
        plt.grid(True);
```


```{code-cell} ipython3
plotExponentialSmoothing(ads.Ads, [0.3, 0.05])
```


```{code-cell} ipython3
plotExponentialSmoothing(currency.GEMS_GEMS_SPENT, [0.3, 0.05])
```

## Double exponential smoothing

Simple exponential smoothing gives a flat forecast at all horizons. By adding a trend we can extrapolate changes. We will plot two future points as an example.

Series decomposition will help us -- we obtain two components: intercept (i.e. level) $\ell$ and slope (i.e. trend) $b$. We have learned to predict intercept (or expected series value) with our previous methods; now, we will apply the same exponential smoothing to the trend by assuming that the future direction of the time series changes depend on the previous weighted changes. As a result, we get the following set of functions:

$$\ell_x = \alpha y_x + (1-\alpha)(\ell_{x-1} + b_{x-1})$$

$$b_x = \beta(\ell_x - \ell_{x-1}) + (1-\beta)b_{x-1}$$

$$\hat{y}_{x+m} = \ell_x + m b_x, \quad m \geq 1.$$

The first one describes the intercept, which, as before, depends on the current value of the series. The second term is now split into previous values of the level and of the trend. The second function describes the trend, which depends on the level changes at the current step and on the previous value of the trend. In this case, the $\beta$ coefficient is a weight for exponential smoothing. For a horizon of $m$ steps, add $m$ times the trend to the current level.


```{code-cell} ipython3
def double_exponential_smoothing(series, alpha, beta):
    """
        series - dataset with timeseries
        alpha - float [0.0, 1.0], smoothing parameter for level
        beta - float [0.0, 1.0], smoothing parameter for trend
    """
    series = np.asarray(series)
    level, trend = series[0], series[1] - series[0]
    result = [level]  # initialize at the first observation
    for value in series[1:]:
        result.append(level + trend)  # forecast before observing this value
        last_level, level = level, alpha * value + (1 - alpha) * (level + trend)
        trend = beta * (level - last_level) + (1 - beta) * trend
    result.extend([level + trend, level + 2 * trend])
    return result


def plotDoubleExponentialSmoothing(series, alphas, betas):
    """
        Plots double exponential smoothing with different alphas and betas

        series - dataset with timestamps
        alphas - list of floats, smoothing parameters for level
        betas - list of floats, smoothing parameters for trend
    """

    with plt.style.context("bmh"):
        plt.figure(figsize=(20, 8))
        for alpha in alphas:
            for beta in betas:
                plt.plot(
                    double_exponential_smoothing(series, alpha, beta),
                    label="Alpha {}, beta {}".format(alpha, beta),
                )
        plt.plot(series.values, label="Actual")
        plt.legend(loc="best")
        plt.axis("tight")
        plt.title("Double Exponential Smoothing")
        plt.grid(True)
```


```{code-cell} ipython3
plotDoubleExponentialSmoothing(ads.Ads, alphas=[0.9, 0.02], betas=[0.9, 0.02])
```


```{code-cell} ipython3
plotDoubleExponentialSmoothing(
    currency.GEMS_GEMS_SPENT, alphas=[0.9, 0.02], betas=[0.9, 0.02]
)
```

Now we have to tune two parameters: $\alpha$ and $\beta$. The former is responsible for the series smoothing around the trend, the latter for the smoothing of the trend itself. The larger the values, the more weight the most recent observations will have and the less smoothed the model series will be. Certain combinations of the parameters may produce strange results, especially if set manually. We'll look into choosing parameters automatically in a bit; before that, let's discuss triple exponential smoothing.

## Triple exponential smoothing a.k.a. Holt-Winters

We've looked at exponential smoothing and double exponential smoothing. This time, we're going into _triple_ exponential smoothing.

As you could have guessed, the idea is to add a third component - seasonality. This means that we should not use this method if our time series is not expected to have seasonality. Seasonal components in the model will explain repeated variations around intercept and trend, and it will be specified by the length of the season, in other words by the period after which the variations repeat. For each observation in the season, there is a separate component; for example, if the length of the season is 7 days (a weekly seasonality), we will have 7 seasonal components, one for each day of the week.

With this, let's write out a new system of equations:

$$\ell_x = \alpha(y_x - s_{x-L}) + (1-\alpha)(\ell_{x-1} + b_{x-1})$$

$$b_x = \beta(\ell_x - \ell_{x-1}) + (1-\beta)b_{x-1}$$

$$s_x = \gamma(y_x - \ell_x) + (1-\gamma)s_{x-L}$$

$$\hat{y}_{x+m} = \ell_x + mb_x + s_{x-L+1+((m-1)\bmod L)}$$

The intercept now depends on the current value of the series minus any corresponding seasonal component. Trend remains unchanged, and the seasonal component depends on the current value of the series minus the intercept and on the previous value of the component. Take into account that the component is smoothed through all the available seasons; for example, if we have a Monday component, then it will only be averaged with other Mondays. You can read more on how averaging works and how the initial approximation of the trend and seasonal components is done [here](https://www.itl.nist.gov/div898/handbook/pmc/section4/pmc435.htm). As with double exponential smoothing we can predict any number of steps ahead, now repeating the most recent seasonal pattern.

Below is the code for a triple exponential smoothing model, which is also known by the last names of its creators, Charles Holt and his student Peter Winters. For anomaly detection we use Brutlag-style bands. For a one-step forecast and a chosen multiplier $c$, use the deviation from the same position in the previous season:

$$\hat y_t = \ell_{t-1}+b_{t-1}+s_{t-L}, \qquad \text{bounds}_t = \hat y_t \pm c d_{t-L}.$$

After observing $y_t$, update the deviation for that seasonal position:

$$d_t=\delta |y_t-\hat y_t|+(1-\delta)d_{t-L}.$$

We use $\delta=0.3$ for deviations, independently of the seasonal smoothing parameter $\gamma$, which can be zero. We initialize the seasonal pattern using complete training seasons, so the historical fits are retrospective. For future steps we widen each seasonal deviation by 1% per additional step as a heuristic, not a calibrated probability statement.


```{code-cell} ipython3
class HoltWinters:

    """
    Holt-Winters model with Brutlag-style anomaly detection

    # series - initial time series
    # slen - length of a season
    # alpha, beta, gamma - Holt-Winters model coefficients
    # n_preds - predictions horizon
    # scaling_factor - sets the width of the anomaly bands (usually takes values from 2 to 3)

    """

    def __init__(self, series, slen, alpha, beta, gamma, n_preds, scaling_factor=1.96, delta=0.3):
        self.series = np.asarray(series)
        self.slen = slen
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.n_preds = n_preds
        self.scaling_factor = scaling_factor
        self.delta = delta

    def initial_trend(self):
        sum = 0.0
        for i in range(self.slen):
            sum += float(self.series[i + self.slen] - self.series[i]) / self.slen
        return sum / self.slen

    def initial_seasonal_components(self):
        seasonals = {}
        season_averages = []
        n_seasons = int(len(self.series) / self.slen)
        # let's calculate season averages
        for j in range(n_seasons):
            season_averages.append(
                sum(self.series[self.slen * j : self.slen * j + self.slen])
                / float(self.slen)
            )
        # let's calculate initial values
        for i in range(self.slen):
            sum_of_vals_over_avg = 0.0
            for j in range(n_seasons):
                sum_of_vals_over_avg += (
                    self.series[self.slen * j + i] - season_averages[j]
                )
            seasonals[i] = sum_of_vals_over_avg / n_seasons
        return seasonals

    def triple_exponential_smoothing(self):
        self.result = []
        self.Smooth = []
        self.Season = []
        self.Trend = []
        self.PredictedDeviation = []
        self.UpperBound = []
        self.LowerBound = []

        seasonals = self.initial_seasonal_components()

        deviations = np.zeros(self.slen)
        smooth = self.series[0] - seasonals[0]
        trend = self.initial_trend()
        for i in range(len(self.series) + self.n_preds):
            position = i % self.slen
            # Predict from the previous state, before seeing the new observation.
            horizon = max(1, i - len(self.series) + 1)
            forecast = smooth + horizon * trend + seasonals[position]
            deviation = deviations[position] * 1.01 ** (horizon - 1)
            self.result.append(self.series[0] if i == 0 else forecast)
            self.PredictedDeviation.append(deviation)
            self.UpperBound.append(self.result[-1] + self.scaling_factor * deviation)
            self.LowerBound.append(self.result[-1] - self.scaling_factor * deviation)

            if 0 < i < len(self.series):
                val = self.series[i]
                last_smooth = smooth
                smooth = self.alpha * (val - seasonals[position]) + (1 - self.alpha) * (smooth + trend)
                trend = self.beta * (smooth - last_smooth) + (1 - self.beta) * trend
                seasonals[position] = self.gamma * (val - smooth) + (1 - self.gamma) * seasonals[position]
                deviations[position] = self.delta * abs(val - forecast) + (1 - self.delta) * deviation

            self.Smooth.append(smooth)
            self.Trend.append(trend)
            self.Season.append(seasonals[position])
```

## Time series cross validation

Before we start building a model, let's first discuss how to estimate model parameters automatically.

Choose a loss function and evaluate it on later observations that were not used to fit the model. We will minimize this cross-validation loss numerically; convergence does not guarantee a global minimum.

Random splits can let future information leak into training. Instead we use **expanding-window cross-validation**. Train through time $t$, predict the next $n$ observations (from $t+1$ through $t+n$), then extend the training window through $t+n$ and predict the following $n$ observations. Keep the final test period out of this process.

<img src="../../_static/img/topic9_time_series_cv.png" alt="Expanding training windows followed by non-overlapping validation blocks" />

Now, knowing how to set up cross-validation, we can find the optimal parameters for the Holt-Winters model. Recall that we have daily seasonality in ads, hence the `slen=24` parameter.


```{code-cell} ipython3
from sklearn.model_selection import TimeSeriesSplit


def timeseriesCVscore(params, series, loss_function=mean_squared_error, slen=24):
    """
        Returns error on CV

        params - vector of parameters for optimization
        series - dataset with timeseries
        slen - season length for Holt-Winters model
    """
    # errors array
    errors = []

    values = series.values
    alpha, beta, gamma = params

    # set the number of folds for cross-validation
    tscv = TimeSeriesSplit(n_splits=3)

    # iterating over folds, train model on each, forecast and calculate error
    for train, test in tscv.split(values):

        model = HoltWinters(
            series=values[train],
            slen=slen,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            n_preds=len(test),
        )
        model.triple_exponential_smoothing()

        predictions = model.result[-len(test) :]
        actual = values[test]
        error = loss_function(actual, predictions)
        errors.append(error)

    return np.mean(errors)
```

In the Holt-Winters model, as well as in the other models of exponential smoothing, there's a constraint on how large the smoothing parameters can be, each of them ranging from 0 to 1. Therefore, in order to minimize our loss function, we have to choose an algorithm that supports constraints on model parameters. In our case, we will use the truncated Newton conjugate gradient.


```{code-cell} ipython3
%%time
data = ads.Ads[:-20]  # leave some data for testing

# initializing model parameters alpha, beta and gamma
x = [0, 0, 0]

# Minimizing the loss function
opt = minimize(
    timeseriesCVscore,
    x0=x,
    args=(data, mean_squared_log_error),
    method="TNC",
    options={"maxfun": 1000},
    bounds=((0, 1), (0, 1), (0, 1)),
)

# Take optimal values...
alpha_final, beta_final, gamma_final = opt.x
print(opt.message, alpha_final, beta_final, gamma_final)

# ...and train the model with them, forecasting for the next 50 hours
model = HoltWinters(
    data,
    slen=24,
    alpha=alpha_final,
    beta=beta_final,
    gamma=gamma_final,
    n_preds=50,
    scaling_factor=3,
)
model.triple_exponential_smoothing()
```

Let's add some code to render plots.


```{code-cell} ipython3
def plotHoltWinters(series, model, plot_intervals=False, plot_anomalies=False):
    """
        series - dataset with timeseries
        plot_intervals - show heuristic bands
        plot_anomalies - show anomalies
    """

    plt.figure(figsize=(20, 10))
    plt.plot(model.result, label="Model")
    plt.plot(series.values, label="Actual")
    start = len(model.series)
    actual = series.to_numpy()[start:]
    error = mean_absolute_percentage_error(actual, model.result[start:len(series)])
    plt.title(f"Held-out MAPE ({len(actual)} steps): {error:.2f}%")

    if plot_anomalies:
        anomalies = np.full(len(series), np.nan)
        outside = (actual < model.LowerBound[start:len(series)]) | (actual > model.UpperBound[start:len(series)])
        anomalies[start:] = np.where(outside, actual, np.nan)
        plt.plot(anomalies, "o", markersize=10, label="Anomalies")

    if plot_intervals:
        plt.plot(model.UpperBound, "r--", alpha=0.5, label="Upper / lower band")
        plt.plot(model.LowerBound, "r--", alpha=0.5)
        plt.fill_between(
            x=range(0, len(model.result)),
            y1=model.UpperBound,
            y2=model.LowerBound,
            alpha=0.2,
            color="grey",
        )

    plt.vlines(
        len(series),
        ymin=min(model.LowerBound),
        ymax=max(model.UpperBound),
        linestyles="dashed",
    )
    plt.axvspan(start, len(model.result), alpha=0.3, color="lightgrey", label="Forecast")
    plt.grid(True)
    plt.axis("tight")
    plt.legend(loc="best", fontsize=13);
```


```{code-cell} ipython3
plotHoltWinters(ads.Ads, model)
```


```{code-cell} ipython3
plotHoltWinters(ads.Ads, model, plot_intervals=True, plot_anomalies=True)
```

The shaded area starts at the end of training. We can score the first 20 forecast hours against observed values; beyond the dashed line we have no observations. Only held-out points outside the heuristic bands are marked. These flags warrant investigation, not automatic classification as errors.

```{code-cell} ipython3
plt.figure(figsize=(25, 5))
plt.plot(model.PredictedDeviation)
plt.grid(True)
plt.axis("tight")
plt.title("Brutlag's predicted deviation");
```

We'll apply the same algorithm for the second series which, as you may recall, has trend and a 30-day seasonality.


```{code-cell} ipython3
%%time
data = currency.GEMS_GEMS_SPENT[:-50]
slen = 30  # 30-day seasonality

x = [0, 0, 0]

opt = minimize(
    timeseriesCVscore,
    x0=x,
    args=(data, mean_absolute_percentage_error, slen),
    method="TNC",
    options={"maxfun": 1000},
    bounds=((0, 1), (0, 1), (0, 1)),
)

alpha_final, beta_final, gamma_final = opt.x
print(opt.message, alpha_final, beta_final, gamma_final)

model = HoltWinters(
    data,
    slen=slen,
    alpha=alpha_final,
    beta=beta_final,
    gamma=gamma_final,
    n_preds=100,
    scaling_factor=3,
)
model.triple_exponential_smoothing()
```


```{code-cell} ipython3
plotHoltWinters(currency.GEMS_GEMS_SPENT, model)
```

This time the forecast extends 100 days and we can score its first 50. Compare the timing and size of the predicted seasonal spikes with the observed ones.


```{code-cell} ipython3
plotHoltWinters(currency.GEMS_GEMS_SPENT, model, plot_intervals=True, plot_anomalies=True)
```


```{code-cell} ipython3
plt.figure(figsize=(20, 5))
plt.plot(model.PredictedDeviation)
plt.grid(True)
plt.axis("tight")
plt.title("Brutlag's predicted deviation");
```

# Econometric approach

## Stationarity

Before we start modeling, we should mention such an important property of time series: [**stationarity**](https://en.wikipedia.org/wiki/Stationary_process).

A **weakly stationary** process has a constant finite mean and variance, and the covariance between two observations depends only on the lag separating them, not on their dates. You can see this visually on the images in the post by [Sean Abu](https://www.seanabu.com/2016/03/22/time-series-seasonal-ARIMA-model-in-python/):

- The red graph below is not stationary because the mean increases over time.

<img src="https://habrastorage.org/files/20c/9d8/a63/20c9d8a633ec436f91dccd4aedcc6940.png" alt="Increasing mean over time" />

- We were unlucky with the variance and see the varying spread of values over time

<img src="https://habrastorage.org/files/b88/eec/a67/b88eeca676d642449cab135273fd5a95.png" alt="Changing variance over time" />

- Finally, the covariance of terms $i$ and $i+m$ should not be a function of time. In the following graph, you will notice that the spread becomes closer as time increases. Hence, the covariance is not constant with time in the right chart.

<img src="https://habrastorage.org/files/2f6/1ee/cb2/2f61eecb20714352840748b826e38680.png" alt="Changing dependence between successive observations" />

Stationarity allows us to estimate common statistical properties across time. It does not guarantee predictability: independent white noise is stationary but unpredictable. Nor does a nonstationary series rule out forecasting; some models explicitly account for trend or seasonality.

So, in order to combat non-stationarity, we have to know our enemy, so to speak. Let's see how we can detect it. We will look at white noise and random walks to learn how to get from one to another for free.

White noise chart:


```{code-cell} ipython3
rng = np.random.default_rng(42)
white_noise = rng.normal(size=1000)
with plt.style.context("bmh"):
    plt.figure(figsize=(15, 5))
    plt.plot(white_noise)
```

These independent standard normal draws form a stationary process with mean 0 and standard deviation 1. Now, based on this process, we will generate a new one where each subsequent value will depend on the previous one: $x_t = \rho x_{t-1} + e_t$

Here is the code to render the plots.


```{code-cell} ipython3
def plotProcess(noise, rho=0):
    x = noise.copy()
    for t in range(1, len(x)):
        x[t] = rho * x[t - 1] + noise[t]

    with plt.style.context("bmh"):
        plt.figure(figsize=(10, 3))
        plt.plot(x)
        plt.title(
            "Rho {}\n Augmented Dickey–Fuller p-value: {}".format(
                rho, round(sm.tsa.stattools.adfuller(x, result_object=True).pvalue, 3)
            )
        )


for rho in [0, 0.6, 0.9, 1]:
    plotProcess(white_noise, rho=rho)
```

On the first plot, you can see the same stationary white noise as before. On the second plot with $\rho$ increased to 0.6, wider cycles appeared, but it still appears stationary overall. The third plot deviates even more from the 0 mean but still oscillates about the mean. Finally, with $\rho=1$, we have a random walk process i.e. a non-stationary time series.

This happens because, after reaching the critical value, the series $x_t = \rho x_{t-1} + e_t$ does not return to its mean value. If we subtract $x_{t-1}$ from both sides, we will get $x_t - x_{t-1} = (\rho - 1) x_{t-1} + e_t$, where the expression on the left is referred to as the first difference. If $\rho=1$, then the first difference gives us stationary white noise $e_t$. This is the main idea behind the [Dickey-Fuller test](https://en.wikipedia.org/wiki/Dickey%E2%80%93Fuller_test) for stationarity of time series (testing the presence of a unit root). If we can get a stationary series from a non-stationary series using the first difference, we call those series integrated of order 1. The null hypothesis is a unit root. At 5%, the augmented Dickey–Fuller (ADF) test rejects the null in the first three examples but fails to reject it for the random walk. In the augmented test, lagged first differences help account for autocorrelation in the errors. This is not a test for several unit roots at once. A process integrated of order $d$ requires $d$ differences to become stationary.

Differences or explicit trend and seasonal components can address a changing mean. A logarithm or Box–Cox transformation may help stabilize variance. Smoothing alone does not generally remove a unit root.

## Getting rid of non-stationarity and building SARIMA

Let's build an ARIMA model by walking through all the *circles of hell* stages of making a series stationary.

Here is the code to render plots.


```{code-cell} ipython3
def tsplot(y, lags=None, figsize=(12, 7), style="bmh"):
    """
        Plot time series, its ACF and PACF, calculate Dickey–Fuller test

        y - timeseries
        lags - how many lags to include in ACF, PACF calculation
    """
    if not isinstance(y, pd.Series):
        y = pd.Series(y)

    with plt.style.context(style):
        fig = plt.figure(figsize=figsize)
        layout = (2, 2)
        ts_ax = plt.subplot2grid(layout, (0, 0), colspan=2)
        acf_ax = plt.subplot2grid(layout, (1, 0))
        pacf_ax = plt.subplot2grid(layout, (1, 1))

        ts_ax.plot(y)
        p_value = sm.tsa.stattools.adfuller(y, result_object=True).pvalue
        ts_ax.set_title(
            "Time Series Analysis Plots\n Augmented Dickey–Fuller: p={0:.3g}".format(p_value)
        )
        smt.graphics.plot_acf(y, lags=lags, ax=acf_ax)
        smt.graphics.plot_pacf(y, lags=lags, ax=pacf_ax, method="ywm")
        plt.tight_layout()
```


```{code-cell} ipython3
tsplot(ads.Ads, lags=60)
```

The ADF test rejects the unit-root null, but this alone does not establish stationarity. The series has a visible daily cycle. To explore how to model it, take a seasonal difference: subtract the observation 24 hours earlier. We use the unadjusted Yule–Walker estimator (`method="ywm"`) for the partial autocorrelations; some finite-sample estimators can yield values outside $[-1, 1]$.


```{code-cell} ipython3
ads_diff = ads.Ads - ads.Ads.shift(24)
tsplot(ads_diff[24:], lags=60)
```

The daily pattern is less pronounced, but there is still serial correlation. As an illustration we will also take a first difference. Autocorrelation itself does not imply a need for more differencing; in practice, check for overdifferencing and consider models without this step.

```{code-cell} ipython3
ads_diff = ads_diff - ads_diff.shift(1)
tsplot(ads_diff[24 + 1 :], lags=60)
```

Perfect! Our series now looks like something indescribable, oscillating around zero. The ADF test rejects a unit root, and the number of significant peaks in ACF has dropped. We can finally start modeling!

## ARIMA-family Crash-Course

We will explain this model by building up letter by letter. $SARIMA(p, d, q)(P, D, Q, s)$, seasonal autoregressive integrated moving average model:

- $AR(p)$ - autoregression model i.e. regression of the time series onto itself. The basic assumption is that the current series values depend on its previous values with some lag (or several lags). The maximum lag in the model is referred to as $p$. To determine the initial $p$, you need to look at the PACF plot and find the biggest significant lag after which **most** other lags become insignificant.
- $MA(q)$ - moving average model. This expresses the current value in terms of the current innovation (unpredictable shock) and up to $q$ lagged innovations. A cutoff in the ACF suggests the order of a pure MA process. Likewise, a PACF cutoff suggests the order of a pure AR process. For mixed models these are only clues.

Let's combine our first 4 letters:

$AR(p) + MA(q) = ARMA(p, q)$

What we have here is the Autoregressive–moving-average model! If the series is stationary, it can be approximated with these 4 letters. Let's continue.

- $I(d)$ - order of integration. This is simply the number of nonseasonal differences needed to make the series stationary. In our case, it's just 1 because we used first differences.

Adding this letter to the four gives us the $ARIMA$ model which can handle non-stationary data with the help of nonseasonal differences. Great, one more letter to go!

- $S(s)$ - this is responsible for seasonality and equals the season period length of the series

With this, we have three parameters: $(P, D, Q)$

- $P$ - order of autoregression for the seasonal component of the model, which can be derived from PACF. But you need to look at the number of significant lags, which are the multiples of the season period length. For example, if the period equals 24 and we see the 24-th and 48-th lags are significant in the PACF, that means the initial $P$ should be 2.

- $Q$ - similar logic using the ACF plot instead.

- $D$ - order of seasonal integration. This counts seasonal differences, often zero or one.

Now that we know how to set the initial parameters, let's have a look at the final plot once again and set the parameters:


```{code-cell} ipython3
tsplot(ads_diff[24 + 1 :], lags=60)
```

- $p$ could be around 4 given the PACF spikes at lags 3 and 4.
- $d$ equals 1 because we had first differences
- $q$ should be somewhere around 4 as well as seen on the ACF
- $P$ could be 2 given the PACF at lags 24 and 48. To limit computation, our small search below only tries 0 and 1.
- $D$ again equals 1 because we performed seasonal differencing
- $Q$ is probably 1. The 24-th lag on ACF is significant while the 48-th is not.

Let's test various models and see which one is better.


```{code-cell} ipython3
# setting initial values and some bounds for them
ps = range(2, 5)
d = 1
qs = range(2, 5)
Ps = range(0, 2)
D = 1
Qs = range(0, 2)
s = 24  # season length is still 24

# creating list with all the possible combinations of parameters
parameters = product(ps, qs, Ps, Qs)
parameters_list = list(parameters)
len(parameters_list)
```


```{code-cell} ipython3
def fitSARIMA(series, params, d, D, s):
    p, q, P, Q = params
    model = sm.tsa.statespace.SARIMAX(
        series, order=(p, d, q), seasonal_order=(P, D, Q, s)
    )
    # Start with zero AR and MA terms and an estimated innovation variance.
    start = np.zeros(model.k_params)
    start[-1] = series.diff(s).diff().var()  # here d = D = 1
    return model.fit(start_params=start, maxiter=150, disp=False)


def optimizeSARIMA(series, parameters_list, d, D, s):
    """Rank converged fits by AIC, reporting unsuccessful candidates."""
    results = []
    for params in parameters_list:
        try:
            fit = fitSARIMA(series, params, d, D, s)
        except (ValueError, np.linalg.LinAlgError) as error:
            print(f"Skipping {params}: {error}")
            continue
        if fit.mle_retvals["converged"] and np.isfinite(fit.aic):
            results.append((params, fit.aic))
        else:
            print(f"Skipping {params}: invalid fit")
    return pd.DataFrame(results, columns=["parameters", "aic"]).sort_values("aic")
```


```{code-cell} ipython3
%%time
result_table = optimizeSARIMA(ads.Ads, parameters_list, d, D, s)
```


```{code-cell} ipython3
result_table.head()
```


```{code-cell} ipython3
# set the parameters that give the lowest AIC
best_params = result_table.parameters.iloc[0]
best_model = fitSARIMA(ads.Ads, best_params, d, D, s)
print(best_model.summary())
```

The summary flags a nearly singular covariance matrix. Even though the optimizer converged, the reported coefficient standard errors may be unreliable. Rescaling large counts or simplifying the model can help. Let's inspect the residuals next.


```{code-cell} ipython3
tsplot(best_model.resid[24 + 1 :], lags=60)
```

Inspect the residual ACF for any remaining autocorrelation. A low ADF p-value is not a test of independence. Let’s make predictions using our model.


```{code-cell} ipython3
def plotSARIMA(series, model, n_steps):
    """
        Plots model vs predicted values

        series - dataset with timeseries
        model - fitted SARIMA model
        n_steps - number of steps to predict in the future

    """
    # adding model values
    data = series.copy()
    data.columns = ["actual"]
    data["arima_model"] = model.fittedvalues
    # Exclude the initial observations needed for differencing.
    burn = model.loglikelihood_burn
    data.loc[data.index[:burn], "arima_model"] = np.nan

    # forecasting on n_steps forward
    forecast = model.forecast(steps=n_steps)
    # Measure the historical one-step fit, not future accuracy.
    error = mean_absolute_percentage_error(
        data["actual"].iloc[burn:], data["arima_model"].iloc[burn:]
    )

    plt.figure(figsize=(15, 7))
    plt.title(f"In-sample MAPE: {error:.2f}%")
    plt.plot(data.arima_model, label="fitted")
    plt.plot(forecast, color="r", label="forecast")
    plt.axvspan(data.index[-1], forecast.index[-1], alpha=0.5, color="lightgrey")
    plt.plot(data.actual, label="actual")
    plt.legend()
    plt.grid(True);
```


```{code-cell} ipython3
plotSARIMA(ads, best_model, 50)
```

The shaded area shows the next 50 hours. We have no observations there, so the plotted MAPE describes only the **in-sample fit**. To assess accuracy, refit on an earlier period and score predictions on held-out dates. Parameter selection and model fitting can be expensive; next we will try simpler alternatives.

# Linear (and not only) models for time series

Often, in my job, I have to build models with [*fast, good, cheap*](https://fastgood.cheap) as my only guiding principle. That means that some of these models will never be considered "production ready" as they demand too much time for data preparation (as in SARIMA) or require frequent re-training on new data (again, SARIMA) or are difficult to tune (good example - SARIMA). Therefore, it's very often much easier to select a few features from the existing time series and build a simple linear regression model or, say, a random forest. It is good and cheap.

Regression on lagged predictors has a sound theoretical basis. However, serially correlated errors can invalidate ordinary least squares standard errors. We will focus on prediction, using chronological splits.


## Feature extraction

The model needs features, and all we have is a 1-dimensional time series. What features can we extract?
* Time series lags
* Window statistics:
    - Max/min value of series in a window
    - Average/median value in a window
    - Window variance
    - etc.
* Date and time features:
    - Minute of an hour, hour of a day, day of the week, and so on
    - Is this day a holiday? Maybe there is a special event? Represent that as a boolean feature
* Target encoding
* Forecasts from other models (note that we can lose the speed of prediction this way)

Let's run through some of the methods and see what we can extract from our ads time series data.

## Time series lags

Shifting the series $n$ steps back, we get a feature column where the current value of time series is aligned with its value at time $t-n$. If we make a 1 lag shift and train a model on that feature, the model will be able to forecast 1 step ahead from having observed the current state of the series. Increasing the lag, say, up to 6, will allow the model to make predictions 6 steps ahead; however it will use data observed 6 steps back. If something fundamentally changes the series during that unobserved period, the model will not catch these changes and will return forecasts with a large error. Therefore, during the initial lag selection, one has to find a balance between the optimal prediction quality and the length of the forecasting horizon.


```{code-cell} ipython3
# Creating a copy of the initial dataframe to make various transformations
data = pd.DataFrame(ads.Ads.copy())
data.columns = ["y"]
```


```{code-cell} ipython3
# Adding the lag of the target variable from 6 steps back up to 24
for i in range(6, 25):
    data["lag_{}".format(i)] = data.y.shift(i)
```


```{code-cell} ipython3
# take a look at the new dataframe
data.tail(7)
```

We will make **rolling six-hour-ahead predictions**, not a single forecast for the entire test period. At each origin we know observations through $t-6$ when predicting $y_t$. The model stays fixed, but the lag features update as observations arrive. We leave a gap of five rows between training and evaluation windows so that even the first forecast uses no labels after its origin. Each cross-validation fold evaluates the next 12 hourly targets.


```{code-cell} ipython3
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score

# for time-series cross-validation set 5 folds
tscv = TimeSeriesSplit(n_splits=5, gap=5, test_size=12)
```


```{code-cell} ipython3
def timeseries_train_test_split(X, y, test_size, horizon=6):
    """
        Perform train-test split with respect to time series structure
    """

    # get the index after which test set starts
    test_index = int(len(X) * (1 - test_size))

    train_end = test_index - (horizon - 1)
    X_train = X.iloc[:train_end]
    y_train = y.iloc[:train_end]
    X_test = X.iloc[test_index:]
    y_test = y.iloc[test_index:]

    return X_train, X_test, y_train, y_test
```


```{code-cell} ipython3
y = data.dropna().y
X = data.dropna().drop(["y"], axis=1)

# reserve 30% of data for testing
X_train, X_test, y_train, y_test = timeseries_train_test_split(X, y, test_size=0.3)
```


```{code-cell} ipython3
# machine learning in two lines
lr = LinearRegression()
lr.fit(X_train, y_train)
```


```{code-cell} ipython3
def plotModelResults(
    model, X_train, X_test, y_train, y_test, plot_intervals=False, plot_anomalies=False
):
    """
        Plot predicted vs actual values, heuristic bands and possible anomalies

    """

    prediction = model.predict(X_test)

    plt.figure(figsize=(15, 7))
    plt.plot(prediction, "g", label="prediction", linewidth=2.0)
    plt.plot(y_test.values, label="actual", linewidth=2.0)

    if plot_intervals:
        cv = cross_val_score(
            model, X_train, y_train, cv=tscv, scoring="neg_mean_absolute_error"
        )
        mae = cv.mean() * (-1)
        deviation = cv.std()

        scale = 1.96
        lower = prediction - (mae + scale * deviation)
        upper = prediction + (mae + scale * deviation)

        plt.plot(lower, "r--", label="upper / lower bound", alpha=0.5)
        plt.plot(upper, "r--", alpha=0.5)

        if plot_anomalies:
            anomalies = np.array([np.nan] * len(y_test))
            anomalies[y_test < lower] = y_test[y_test < lower]
            anomalies[y_test > upper] = y_test[y_test > upper]
            plt.plot(anomalies, "o", markersize=10, label="Anomalies")

    error = mean_absolute_percentage_error(y_test, prediction)
    plt.title("Mean absolute percentage error {0:.2f}%".format(error))
    plt.legend(loc="best")
    plt.tight_layout()
    plt.grid(True)


def plotCoefficients(model, columns):
    """
        Plots sorted coefficient values of the model
    """

    coefs = pd.DataFrame(model.coef_, columns)
    coefs.columns = ["coef"]
    coefs["abs"] = coefs.coef.apply(np.abs)
    coefs = coefs.sort_values(by="abs", ascending=False).drop(["abs"], axis=1)

    plt.figure(figsize=(15, 7))
    coefs.coef.plot(kind="bar")
    plt.grid(True, axis="y")
    plt.hlines(y=0, xmin=0, xmax=len(coefs), linestyles="dashed");
```


```{code-cell} ipython3
plotModelResults(lr, X_train, X_test, y_train, y_test, plot_intervals=True)
plotCoefficients(lr, X_train.columns)
```

This MAPE is for rolling forecasts, so it is not directly comparable to the in-sample SARIMA error above. We use the mean and standard deviation of the five validation MAEs to draw heuristic bands, not calibrated prediction intervals.

We'll add hour, day of week, and a boolean for `is_weekend`. To do so, we need to transform the current dataframe index into the `datetime` format and extract `hour` and `weekday`.


```{code-cell} ipython3
data.index = pd.to_datetime(data.index)
data["hour"] = data.index.hour
data["weekday"] = data.index.day_of_week
data["is_weekend"] = data.weekday.isin([5, 6]) * 1
data.tail()
```

We can visualize the resulting features.


```{code-cell} ipython3
plt.figure(figsize=(16, 5))
plt.title("Encoded features")
data.hour.plot()
data.weekday.plot()
data.is_weekend.plot()
plt.grid(True);
```

Since we now have different scales in our variables, thousands for the lag features and tens for categorical, we need to transform them into same scale for exploring feature importance and, later, regularization.


```{code-cell} ipython3
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
```


```{code-cell} ipython3
y = data.dropna().y
X = data.dropna().drop(["y"], axis=1)

X_train, X_test, y_train, y_test = timeseries_train_test_split(X, y, test_size=0.3)

# Fit the scaler separately within each chronological training fold.
lr = make_pipeline(StandardScaler(), LinearRegression())
lr.fit(X_train, y_train)

plotModelResults(lr, X_train, X_test, y_train, y_test, plot_intervals=True)
plotCoefficients(lr[-1], X_train.columns)
```

Adding calendar features reduces MAPE from about 6.27% to 5.53% in this example. A large standardized coefficient indicates an association in the fitted model, not necessarily an independent contribution when predictors are correlated.

## Target encoding

Treating an hour as a number imposes a linear ordering: 23:00 looks far from midnight. As an alternative to one-hot encoding, we can represent an hour or weekday by its average number of ads. We must not include the target itself or any value unavailable at the forecast origin. First, let's visualize averages in the training set only.

```{code-cell} ipython3
def code_mean(data, cat_feature, real_feature):
    """
    Returns a dictionary where keys are unique categories of the cat_feature,
    and values are means over real_feature
    """
    return dict(data.groupby(cat_feature)[real_feature].mean())
```

Let's look at the averages by hour.


```{code-cell} ipython3
average_hour = code_mean(data.loc[y_train.index], "hour", "y")
plt.figure(figsize=(7, 5))
plt.title("Hour averages")
pd.DataFrame.from_dict(average_hour, orient="index")[0].plot()
plt.grid(True);
```

For the model, use an expanding average for each category, shifted by the forecast horizon. A category not yet observed gets the overall mean available at that origin. This is an **online** encoding: like the lags, it updates during validation and testing, but never uses values after the origin. Because each encoded row depends only on its own past, we can compute these features before splitting.

```{code-cell} ipython3
def past_category_mean(y, category, horizon):
    overall = y.expanding().mean().shift(horizon)
    encoded = pd.Series(index=y.index, dtype=float)
    for value in category.unique():
        mask = category == value
        past = y.where(mask).expanding().mean().shift(horizon)
        encoded.loc[mask] = past.loc[mask]
    return encoded.fillna(overall)


def prepareData(series, lag_start, lag_end, test_size, target_encoding=False):
    """Use lags from lag_start to lag_end (exclusive), reserving test_size as a fraction."""
    # copy of the initial dataset
    data = pd.DataFrame(series.copy())
    data.columns = ["y"]

    # lags of series
    for i in range(lag_start, lag_end):
        data["lag_{}".format(i)] = data.y.shift(i)

    # datetime features
    data.index = pd.to_datetime(data.index)
    data["hour"] = data.index.hour
    data["weekday"] = data.index.day_of_week
    data["is_weekend"] = data.weekday.isin([5, 6]) * 1

    if target_encoding:
        for feature in ["weekday", "hour"]:
            data[f"{feature}_average"] = past_category_mean(data.y, data[feature], lag_start)
        data = data.drop(columns=["hour", "weekday"])

    # train-test split
    y = data.dropna().y
    X = data.dropna().drop(["y"], axis=1)
    X_train, X_test, y_train, y_test = timeseries_train_test_split(
        X, y, test_size=test_size, horizon=lag_start
    )

    return X_train, X_test, y_train, y_test
```


```{code-cell} ipython3
X_train, X_test, y_train, y_test = prepareData(
    ads.Ads, lag_start=6, lag_end=25, test_size=0.3, target_encoding=True
)

lr = make_pipeline(StandardScaler(), LinearRegression())
lr.fit(X_train, y_train)

plotModelResults(lr, X_train, X_test, y_train, y_test, plot_intervals=True, plot_anomalies=True)
plotCoefficients(lr[-1], X_train.columns)
```

Here MAPE increases slightly to 5.65%. The hour and weekday means can be noisy, especially when a category has been observed only a few times. An alternative is to average over a recent window if older values no longer represent current behavior. For the remaining comparisons we return to the original calendar features.

```{code-cell} ipython3
X_train, X_test, y_train, y_test = prepareData(
    ads.Ads, lag_start=6, lag_end=25, test_size=0.3, target_encoding=False
)

```

## Regularization and feature selection

As we already know, not all features are equally healthy -- some may lead to overfitting while others should be removed. Besides manual inspection, we can apply regularization. Two of the most popular regression models with regularization are Ridge and Lasso regressions. They both add some more constraints to our loss function.

In the case of Ridge regression, those constraints are the sum of squares of the coefficients multiplied by the regularization coefficient. The bigger the coefficient a feature has, the bigger our loss will be. Hence, we will try to optimize the model while keeping the coefficients fairly low.

As a result of this $L_2$ regularization, we may trade higher bias for lower variance and better generalization.

The second regression model, Lasso regression, adds to the loss function, not squares, but absolute values of the coefficients. As a result, during the optimization process, coefficients of unimportant features may become zeroes, which allows for automated feature selection. This regularization type is called $L_1$.

First, let's make sure that we have features to drop and that the data has highly correlated features.


```{code-cell} ipython3
plt.figure(figsize=(10, 8))
sns.heatmap(X_train.corr());
```


Tune the penalty in an inner expanding-window search. Wrapping the scaler and regressor in a pipeline ensures every fit uses its own training statistics. The five outer folds for the bands stay separate from the inner search.

```{code-cell} ipython3
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import GridSearchCV


def tune_penalty(regressor, grid):
    search = GridSearchCV(
        make_pipeline(StandardScaler(), regressor),
        grid,
        cv=TimeSeriesSplit(n_splits=3, gap=5),
        scoring="neg_mean_absolute_error",
    )
    search.fit(X_train, y_train)
    plotModelResults(search, X_train, X_test, y_train, y_test, plot_intervals=True, plot_anomalies=True)
    plotCoefficients(search.best_estimator_[-1], X_train.columns)
    return search.best_estimator_[-1]


ridge = tune_penalty(Ridge(), {"ridge__alpha": [0.1, 1, 10]})
```

Ridge tends to shrink coefficients without setting them exactly to zero. Lasso can set some coefficients to zero, so we can count how many features it drops.

```{code-cell} ipython3
lasso = tune_penalty(Lasso(max_iter=20000), {"lasso__alpha": [10, 100, 500, 1000]})
print("Features dropped:", np.count_nonzero(lasso.coef_ == 0))
```

In this run Lasso drops 13 features, but MAPE is about 5.93%, compared with 5.53% for Ridge. Dropping features simplifies the model but need not improve its test error.

# Boosting

Why shouldn't we try XGBoost now?

```{figure} /_static/img/xgboost_the_things.jpg
:width: 200px
```


```{code-cell} ipython3
from xgboost import XGBRegressor

xgb = XGBRegressor(n_jobs=1, random_state=42)
xgb.fit(X_train, y_train);
```

```{code-cell} ipython3
plotModelResults(
    xgb,
    X_train, X_test, y_train, y_test,
    plot_intervals=True,
    plot_anomalies=True
)
```

At about 4.51% MAPE, XGBoost has the lowest error among these six-hour-ahead regressions. If you select a model based on this comparison, you will need a fresh holdout to estimate its future accuracy.

Tree-based models often struggle to extrapolate trends. One option is to fit a linear trend on the training data and use XGBoost to predict deviations from that trend, adding the two predictions together.

# Conclusion

We discussed different time series analysis and prediction methods. Unfortunately, or maybe luckily, there is no one way to solve these kinds of problems. Methods developed in the 1960s (and some even in the beginning of the 21st century) are still popular, along with LSTMs and RNNs (not covered in this article). This is partially related to the fact that the prediction task, like any other data-related task, requires creativity in so many aspects and definitely requires research. In spite of the large number of formal quality metrics and approaches to parameter estimation, it is often necessary to try something different for each time series. Last but not least, the balance between quality and cost is important. As a good example, the SARIMA model can produce spectacular results after tuning but can require many hours of *tambourine dancing* time series manipulation while a simple linear regression model can be built in 10 minutes and can achieve more or less comparable results.

# Useful resources

* The same notebook as an interactive web-based [Kaggle Notebook](https://www.kaggle.com/code/kashnitsky/topic-9-part-1-time-series-analysis-in-python)
* "LSTM (Long Short Term Memory) Networks for predicting Time Series" - a tutorial by Max Sergei Bulaev within mlcourse.ai (full list of tutorials is {ref}`here <tutorials>`)
* Main course [site](https://mlcourse.ai), [course repo](https://github.com/Yorko/mlcourse.ai), and YouTube [channel](https://www.youtube.com/watch?v=QKTuw4PNOsU&list=PLVlY_7IJCMJeRfZ68eVfEcu-UcN9BbwiX)
* Course materials as a [Kaggle Dataset](https://www.kaggle.com/datasets/kashnitsky/mlcourse)
* Medium ["story"](https://medium.com/open-machine-learning-course/open-machine-learning-course-topic-9-time-series-analysis-in-python-a270cb05e0b3?source=collection_home---6------2---------------------) based on this notebook
* If you read Russian: an [article](https://habr.com/ru/companies/ods/articles/327242/) on Habr.com with ~ the same material. And a [lecture](https://www.youtube.com/watch?v=_9lBwXnbOd8) on YouTube
* [Online textbook](https://people.duke.edu/~rnau/411home.htm) for the advanced statistical forecasting course at Duke University - covers various smoothing techniques in detail along with linear and ARIMA models
* [Comparison of ARIMA and Random Forest time series models for prediction of avian influenza H5N1 outbreaks](https://doi.org/10.1186/1471-2105-15-276) - one of a few cases where using random forest for time series forecasting is actively defended
