"""dsci_ml: machine learning algorithms implemented from scratch with NumPy.

Subpackages
-----------
linear_models    LinearRegression, LogisticRegression
neural_networks  MLPClassifier
neighbors        KNeighborsClassifier, KNeighborsRegressor
trees            DecisionTreeClassifier, DecisionTreeRegressor
ensembles        RandomForest*, GradientBoosting*
decomposition    PCA
clustering       KMeans, DBSCAN

Supporting modules: ``metrics``, ``model_selection``, ``preprocessing``.
"""

from .base import NotFittedError

__version__ = "0.1.0"
__all__ = ["NotFittedError", "__version__"]
