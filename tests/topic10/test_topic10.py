import unittest


class TestTopic10(unittest.TestCase):
    def test_imports(self):
        import numpy as np
        import pandas as pd
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from xgboost import XGBClassifier

        for obj in (
            np,
            pd,
            LogisticRegression,
            roc_auc_score,
            train_test_split,
            StandardScaler,
            XGBClassifier,
        ):
            self.assertIsNotNone(obj)

    def test_xgboost_and_logreg_smoke(self):
        import numpy as np
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.preprocessing import StandardScaler
        from xgboost import XGBClassifier

        rng = np.random.default_rng(0)
        x = rng.normal(size=(40, 4))
        y = (x[:, 0] + x[:, 1] > 0).astype(int)

        x_scaled = StandardScaler().fit_transform(x)
        lr = LogisticRegression().fit(x_scaled, y)
        lr_probs = lr.predict_proba(x_scaled)
        self.assertEqual(lr_probs.shape, (40, 2))
        self.assertTrue(0.0 <= roc_auc_score(y, lr_probs[:, 1]) <= 1.0)

        xgb = XGBClassifier(
            n_estimators=5,
            max_depth=2,
            random_state=0,
            eval_metric="logloss",
        ).fit(x, y)
        xgb_probs = xgb.predict_proba(x)
        self.assertEqual(xgb_probs.shape, (40, 2))
        self.assertTrue(0.0 <= roc_auc_score(y, xgb_probs[:, 1]) <= 1.0)


if __name__ == "__main__":
    unittest.main()
