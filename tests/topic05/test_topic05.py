import unittest


class TestTopic05(unittest.TestCase):
    def test_imports(self):
        import matplotlib.pyplot as plt
        from matplotlib import rcParams
        import numpy as np
        import pandas as pd
        import seaborn as sns
        from sklearn import tree
        from sklearn.datasets import load_iris, make_circles
        from sklearn.ensemble import (
            BaggingClassifier,
            BaggingRegressor,
            RandomForestClassifier,
            RandomForestRegressor,
        )
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score
        from sklearn.model_selection import (
            GridSearchCV,
            RandomizedSearchCV,
            StratifiedKFold,
            cross_val_score,
            train_test_split,
        )
        from sklearn.preprocessing import StandardScaler
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

        for obj in (
            plt,
            rcParams,
            np,
            pd,
            sns,
            tree,
            load_iris,
            make_circles,
            BaggingClassifier,
            BaggingRegressor,
            RandomForestClassifier,
            RandomForestRegressor,
            LogisticRegression,
            accuracy_score,
            GridSearchCV,
            RandomizedSearchCV,
            StratifiedKFold,
            cross_val_score,
            train_test_split,
            StandardScaler,
            DecisionTreeClassifier,
            DecisionTreeRegressor,
        ):
            self.assertIsNotNone(obj)

    def test_bagging_and_random_forest_smoke(self):
        import numpy as np
        from sklearn.datasets import load_iris
        from sklearn.ensemble import (
            BaggingClassifier,
            RandomForestClassifier,
            RandomForestRegressor,
        )
        from sklearn.metrics import accuracy_score

        x, y = load_iris(return_X_y=True)

        bag = BaggingClassifier(n_estimators=5, random_state=0).fit(x, y)
        self.assertGreater(accuracy_score(y, bag.predict(x)), 0.8)

        rf = RandomForestClassifier(
            n_estimators=10, max_depth=4, random_state=0
        ).fit(x, y)
        self.assertGreater(accuracy_score(y, rf.predict(x)), 0.8)
        self.assertAlmostEqual(float(np.sum(rf.feature_importances_)), 1.0, places=5)

        rfr = RandomForestRegressor(n_estimators=5, random_state=0).fit(
            x[:30], y[:30].astype(float)
        )
        self.assertEqual(rfr.predict(x[:5]).shape, (5,))


if __name__ == "__main__":
    unittest.main()
