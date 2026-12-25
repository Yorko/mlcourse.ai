import unittest


class TestTopic01(unittest.TestCase):
    def test_imports(self):
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import seaborn as sns

        self.assertIsNotNone(plt)
        self.assertIsNotNone(np)
        self.assertIsNotNone(pd)
        self.assertIsNotNone(sns)

    def test_pandas_basic_operations(self):
        import numpy as np
        import pandas as pd

        df = pd.DataFrame(
            {
                "group": ["a", "a", "b", "b"],
                "value": [10, 20, 30, 50],
            }
        )
        grouped = df.groupby("group")["value"].mean()
        self.assertEqual(grouped["a"], 15.0)
        self.assertEqual(grouped["b"], 40.0)
        self.assertEqual(int(df["group"].value_counts()["a"]), 2)
        self.assertAlmostEqual(float(np.mean(df["value"])), 27.5)
        self.assertEqual(df[df["value"] > 20].shape, (2, 2))
        self.assertEqual(pd.crosstab(df["group"], df["value"] > 20).shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
