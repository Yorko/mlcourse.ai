import unittest


class TestTopic04(unittest.TestCase):
    def test_imports(self):
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import requests
        import seaborn as sns
        from sklearn.datasets import load_files
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.linear_model import (
            Lasso,
            LassoCV,
            LinearRegression,
            LogisticRegression,
            LogisticRegressionCV,
            SGDClassifier,
        )
        from sklearn.metrics import mean_squared_error
        from sklearn.model_selection import (
            GridSearchCV,
            StratifiedKFold,
            cross_val_score,
            learning_curve,
            train_test_split,
            validation_curve,
        )
        from sklearn.pipeline import Pipeline, make_pipeline
        from sklearn.preprocessing import PolynomialFeatures, StandardScaler

        for obj in (
            plt,
            np,
            pd,
            requests,
            sns,
            load_files,
            RandomForestClassifier,
            RandomForestRegressor,
            CountVectorizer,
            Lasso,
            LassoCV,
            LinearRegression,
            LogisticRegression,
            LogisticRegressionCV,
            SGDClassifier,
            mean_squared_error,
            GridSearchCV,
            StratifiedKFold,
            cross_val_score,
            learning_curve,
            train_test_split,
            validation_curve,
            Pipeline,
            make_pipeline,
            PolynomialFeatures,
            StandardScaler,
        ):
            self.assertIsNotNone(obj)

    def test_linear_models_smoke(self):
        import numpy as np
        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression
        from sklearn.metrics import mean_squared_error
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import PolynomialFeatures, StandardScaler

        x = np.linspace(0, 1, 20).reshape(-1, 1)
        y = 2.0 * x.ravel() + 1.0

        lr = LinearRegression().fit(x, y)
        self.assertLess(mean_squared_error(y, lr.predict(x)), 1e-10)

        lasso = Lasso(alpha=0.01).fit(x, y)
        self.assertTrue(np.isfinite(mean_squared_error(y, lasso.predict(x))))

        x_poly = PolynomialFeatures(degree=2, include_bias=False).fit_transform(x)
        self.assertEqual(x_poly.shape, (20, 2))

        y_bin = (x.ravel() > 0.5).astype(int)
        clf = make_pipeline(StandardScaler(), LogisticRegression()).fit(x, y_bin)
        self.assertEqual(clf.predict(x).shape, (20,))

        vec = CountVectorizer().fit_transform(["good movie", "bad movie"])
        self.assertEqual(vec.shape[0], 2)


if __name__ == "__main__":
    unittest.main()
