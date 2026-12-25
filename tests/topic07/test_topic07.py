import unittest


class TestTopic07(unittest.TestCase):
    def test_imports(self):
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D
        import numpy as np
        import pandas as pd
        import requests
        from scipy.cluster import hierarchy
        from scipy.spatial.distance import cdist, pdist
        import seaborn as sns
        from sklearn import datasets, decomposition, metrics
        from sklearn.cluster import (
            AffinityPropagation,
            AgglomerativeClustering,
            KMeans,
            SpectralClustering,
        )
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
        from sklearn.metrics import accuracy_score, roc_auc_score
        from sklearn.model_selection import GridSearchCV, train_test_split
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import LinearSVC
        from sklearn.tree import DecisionTreeClassifier
        from tqdm import tqdm_notebook
        from tqdm.notebook import tqdm

        for obj in (
            plt,
            Axes3D,
            np,
            pd,
            requests,
            hierarchy,
            cdist,
            pdist,
            sns,
            datasets,
            decomposition,
            metrics,
            AffinityPropagation,
            AgglomerativeClustering,
            KMeans,
            SpectralClustering,
            PCA,
            TSNE,
            accuracy_score,
            roc_auc_score,
            GridSearchCV,
            train_test_split,
            StandardScaler,
            LinearSVC,
            DecisionTreeClassifier,
            tqdm_notebook,
            tqdm,
        ):
            self.assertIsNotNone(obj)

    def test_pca_and_clustering_smoke(self):
        import numpy as np
        from scipy.cluster import hierarchy
        from scipy.spatial.distance import pdist
        from sklearn.cluster import AgglomerativeClustering, KMeans
        from sklearn.datasets import load_iris
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        x, _ = load_iris(return_X_y=True)
        x_scaled = StandardScaler().fit_transform(x[:30])

        pca = PCA(n_components=2).fit(x_scaled)
        x_pca = pca.transform(x_scaled)
        self.assertEqual(x_pca.shape, (30, 2))
        self.assertTrue(np.all(pca.explained_variance_ratio_ >= 0))

        km_labels = KMeans(n_clusters=3, n_init=5, random_state=0).fit_predict(x_scaled)
        self.assertEqual(len(set(km_labels)), 3)

        agg_labels = AgglomerativeClustering(n_clusters=3).fit_predict(x_scaled)
        self.assertEqual(len(set(agg_labels)), 3)

        linkage_matrix = hierarchy.linkage(pdist(x_scaled), method="ward")
        self.assertEqual(linkage_matrix.shape, (29, 4))


if __name__ == "__main__":
    unittest.main()
