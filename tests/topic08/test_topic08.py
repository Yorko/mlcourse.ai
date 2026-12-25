import unittest


class TestTopic08(unittest.TestCase):
    def test_imports(self):
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import requests
        from scipy.sparse import csr_matrix
        import seaborn as sns
        from sklearn.base import BaseEstimator
        from sklearn.datasets import fetch_20newsgroups, load_files
        from sklearn.linear_model import LinearRegression, LogisticRegression
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
            log_loss,
            mean_squared_error,
            roc_auc_score,
            roc_curve,
        )
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
        from tqdm import tqdm

        for obj in (
            plt,
            np,
            pd,
            requests,
            csr_matrix,
            sns,
            BaseEstimator,
            fetch_20newsgroups,
            load_files,
            LinearRegression,
            LogisticRegression,
            accuracy_score,
            classification_report,
            confusion_matrix,
            log_loss,
            mean_squared_error,
            roc_auc_score,
            roc_curve,
            train_test_split,
            LabelEncoder,
            OneHotEncoder,
            StandardScaler,
            tqdm,
        ):
            self.assertIsNotNone(obj)

    def test_sparse_encoding_and_metrics_smoke(self):
        import numpy as np
        from scipy.sparse import csr_matrix
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
        from sklearn.preprocessing import LabelEncoder, OneHotEncoder

        dense = np.array([[0, 1, 0], [2, 0, 0], [0, 0, 3]])
        sparse = csr_matrix(dense)
        self.assertEqual(sparse.shape, (3, 3))
        self.assertEqual(sparse.nnz, 3)

        labels = LabelEncoder().fit_transform(["cat", "dog", "cat"])
        self.assertEqual(list(labels), [0, 1, 0])

        ohe = OneHotEncoder(sparse_output=True).fit_transform(
            [["a"], ["b"], ["a"]]
        )
        self.assertEqual(ohe.shape, (3, 2))

        x = np.linspace(-2, 2, 20).reshape(-1, 1)
        y = (x.ravel() > 0).astype(int)
        clf = LogisticRegression().fit(x, y)
        probs = clf.predict_proba(x)[:, 1]
        self.assertGreater(accuracy_score(y, clf.predict(x)), 0.8)
        self.assertTrue(0.0 <= roc_auc_score(y, probs) <= 1.0)
        self.assertTrue(np.isfinite(log_loss(y, probs)))


if __name__ == "__main__":
    unittest.main()
