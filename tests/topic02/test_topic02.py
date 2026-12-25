import unittest


class TestTopic02(unittest.TestCase):
    def test_imports(self):
        from IPython.display import IFrame, display
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
        import plotly
        import plotly.graph_objs as go
        from plotly.offline import init_notebook_mode, iplot, plot
        import seaborn as sns
        from sklearn.manifold import TSNE
        from sklearn.preprocessing import StandardScaler

        for obj in (
            IFrame,
            display,
            plt,
            np,
            pd,
            plotly,
            go,
            init_notebook_mode,
            iplot,
            plot,
            sns,
            TSNE,
            StandardScaler,
        ):
            self.assertIsNotNone(obj)

    def test_matplotlib_plotly_and_tsne_smoke(self):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        import plotly.graph_objs as go
        from sklearn.manifold import TSNE
        from sklearn.preprocessing import StandardScaler

        fig, ax = plt.subplots()
        ax.plot([1, 2, 3], [4, 5, 6])
        plt.close(fig)

        go_fig = go.Figure(data=[go.Scatter(x=[1, 2, 3], y=[4, 5, 6])])
        self.assertEqual(len(go_fig.data), 1)

        rng = np.random.default_rng(0)
        x = rng.normal(size=(15, 4))
        x_scaled = StandardScaler().fit_transform(x)
        embedded = TSNE(
            n_components=2, perplexity=4, random_state=0
        ).fit_transform(x_scaled)
        self.assertEqual(embedded.shape, (15, 2))
        self.assertTrue(np.isfinite(embedded).all())


if __name__ == "__main__":
    unittest.main()
