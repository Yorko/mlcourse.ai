import unittest


class TestTopic06(unittest.TestCase):
    def test_imports(self):
        from PIL import Image
        import numpy as np
        import pandas as pd
        import pytesseract
        import requests
        import reverse_geocoder as revgc
        from scipy.spatial import distance
        from scipy.spatial.distance import euclidean
        from scipy.stats import beta, lognorm, shapiro
        from sklearn.datasets import make_classification
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.feature_selection import (
            SelectFromModel,
            SelectKBest,
            VarianceThreshold,
            f_classif,
        )
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import MinMaxScaler, StandardScaler
        import statsmodels.api as sm
        import user_agents

        for obj in (
            Image,
            np,
            pd,
            pytesseract,
            requests,
            revgc,
            distance,
            euclidean,
            beta,
            lognorm,
            shapiro,
            make_classification,
            RandomForestClassifier,
            CountVectorizer,
            SelectFromModel,
            SelectKBest,
            VarianceThreshold,
            f_classif,
            LogisticRegression,
            cross_val_score,
            make_pipeline,
            MinMaxScaler,
            StandardScaler,
            sm,
            user_agents,
        ):
            self.assertIsNotNone(obj)

    def test_feature_engineering_and_selection_smoke(self):
        import numpy as np
        from scipy.spatial.distance import euclidean
        from sklearn.datasets import make_classification
        from sklearn.feature_selection import (
            SelectFromModel,
            SelectKBest,
            VarianceThreshold,
            f_classif,
        )
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import MinMaxScaler, StandardScaler
        import user_agents

        x, y = make_classification(
            n_samples=40, n_features=6, n_informative=3, random_state=0
        )

        x_mm = MinMaxScaler().fit_transform(x)
        self.assertGreaterEqual(float(np.min(x_mm)), -1e-9)
        self.assertLessEqual(float(np.max(x_mm)), 1.0 + 1e-9)

        x_std = StandardScaler().fit_transform(x)
        self.assertEqual(VarianceThreshold(0.0).fit_transform(x_std).shape, x.shape)
        self.assertEqual(SelectKBest(f_classif, k=3).fit_transform(x_std, y).shape, (40, 3))

        selector = SelectFromModel(LogisticRegression()).fit(x_std, y)
        self.assertEqual(selector.transform(x_std).shape[0], 40)

        self.assertAlmostEqual(euclidean([0, 0], [3, 4]), 5.0)
        ua = user_agents.parse(
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"
        )
        self.assertTrue(ua.os.family)


if __name__ == "__main__":
    unittest.main()
