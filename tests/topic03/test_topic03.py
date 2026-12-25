import unittest


class TestTopic03(unittest.TestCase):
    def test_imports(self):
        from ipywidgets import Image
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import pydotplus
        import seaborn as sns
        from sklearn import preprocessing
        from sklearn.datasets import load_digits
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score
        from sklearn.model_selection import (
            GridSearchCV,
            StratifiedKFold,
            cross_val_score,
            train_test_split,
        )
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import LabelEncoder, StandardScaler
        from sklearn.tree import (
            DecisionTreeClassifier,
            DecisionTreeRegressor,
            export_graphviz,
            plot_tree,
        )

        for obj in (
            Image,
            plt,
            np,
            pd,
            pydotplus,
            sns,
            preprocessing,
            load_digits,
            RandomForestClassifier,
            accuracy_score,
            GridSearchCV,
            StratifiedKFold,
            cross_val_score,
            train_test_split,
            KNeighborsClassifier,
            Pipeline,
            LabelEncoder,
            StandardScaler,
            DecisionTreeClassifier,
            DecisionTreeRegressor,
            export_graphviz,
            plot_tree,
        ):
            self.assertIsNotNone(obj)

    def test_decision_tree_and_knn_smoke(self):
        import numpy as np
        from sklearn.datasets import load_digits
        from sklearn.metrics import accuracy_score
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.tree import (
            DecisionTreeClassifier,
            DecisionTreeRegressor,
            export_graphviz,
        )

        x, y = load_digits(n_class=3, return_X_y=True)
        x_small, y_small = x[:60], y[:60]

        tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(
            x_small, y_small
        )
        preds = tree.predict(x_small)
        self.assertGreater(accuracy_score(y_small, preds), 0.7)

        dot = export_graphviz(tree, out_file=None)
        self.assertTrue(dot.startswith("digraph"))

        knn_pipe = Pipeline(
            [("scaler", StandardScaler()), ("knn", KNeighborsClassifier(n_neighbors=3))]
        ).fit(x_small, y_small)
        self.assertGreater(accuracy_score(y_small, knn_pipe.predict(x_small)), 0.7)

        reg = DecisionTreeRegressor(max_depth=2, random_state=0).fit(
            np.arange(10).reshape(-1, 1), np.arange(10, dtype=float)
        )
        self.assertEqual(reg.predict([[5.0]]).shape, (1,))


if __name__ == "__main__":
    unittest.main()
