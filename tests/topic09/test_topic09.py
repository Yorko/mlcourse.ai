import unittest


class TestTopic09(unittest.TestCase):
    def test_imports(self):
        from IPython.display import IFrame, display
        from dateutil.relativedelta import relativedelta
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        from plotly import __version__, graph_objs
        from plotly.offline import (
            download_plotlyjs,
            init_notebook_mode,
            iplot,
            plot,
        )
        from prophet import Prophet
        import requests
        from scipy import stats
        from scipy.optimize import minimize
        import seaborn as sns
        from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
        from sklearn.metrics import (
            mean_absolute_error,
            mean_squared_error,
            mean_squared_log_error,
            median_absolute_error,
            r2_score,
        )
        from sklearn.model_selection import TimeSeriesSplit, cross_val_score
        from sklearn.preprocessing import StandardScaler
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
        import statsmodels.tsa.api as smt
        from tqdm.notebook import tqdm
        from xgboost import XGBRegressor

        for obj in (
            IFrame,
            display,
            relativedelta,
            plt,
            np,
            pd,
            __version__,
            graph_objs,
            download_plotlyjs,
            init_notebook_mode,
            iplot,
            plot,
            Prophet,
            requests,
            stats,
            minimize,
            sns,
            LassoCV,
            LinearRegression,
            RidgeCV,
            mean_absolute_error,
            mean_squared_error,
            mean_squared_log_error,
            median_absolute_error,
            r2_score,
            TimeSeriesSplit,
            cross_val_score,
            StandardScaler,
            sm,
            smf,
            smt,
            tqdm,
            XGBRegressor,
        ):
            self.assertIsNotNone(obj)

    def test_time_series_smoke(self):
        import numpy as np
        import pandas as pd
        from sklearn.metrics import mean_absolute_error, r2_score
        from sklearn.model_selection import TimeSeriesSplit
        import statsmodels.tsa.api as smt
        from xgboost import XGBRegressor

        idx = pd.date_range("2020-01-01", periods=24, freq="MS")
        values = np.linspace(10.0, 20.0, 24) + np.sin(np.arange(24))
        series = pd.Series(values, index=idx)

        splits = list(TimeSeriesSplit(n_splits=3).split(series))
        self.assertEqual(len(splits), 3)
        for train_idx, test_idx in splits:
            self.assertLess(train_idx.max(), test_idx.min())

        acf_vals = smt.acf(series.values, nlags=4)
        self.assertEqual(len(acf_vals), 5)
        self.assertAlmostEqual(float(acf_vals[0]), 1.0, places=5)

        self.assertEqual(mean_absolute_error(values, values), 0.0)
        self.assertAlmostEqual(r2_score(values, values), 1.0, places=5)

        x = np.arange(len(values)).reshape(-1, 1)
        model = XGBRegressor(n_estimators=5, max_depth=2, random_state=0).fit(x, values)
        preds = model.predict(x)
        self.assertEqual(preds.shape, values.shape)
        self.assertTrue(np.isfinite(preds).all())


if __name__ == "__main__":
    unittest.main()
