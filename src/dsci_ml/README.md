# `dsci_ml` package

Every algorithm is implemented with NumPy only. scikit-learn is used in the test suite as a reference implementation, never inside the package.

## Conventions

All models follow the same small API:

- Hyperparameters are set in `__init__` and returned by `get_params()`.
- `fit(X, y)` (or `fit(X)` for unsupervised models) validates the input, learns, and returns `self`.
- Learned state is stored in attributes ending with `_` (`coef_`, `tree_`, `components_`, `labels_`, ...).
- `predict` / `predict_proba` / `transform` raise `NotFittedError` before `fit`, and `ValueError` if the number of features changes.
- Inputs must be numeric, 2-D and finite; bad input raises `TypeError` or `ValueError` with a message saying what to fix.
- Anything random takes `random_state`; the same integer always gives the same result.
- Every model's docstring ends with a short `Examples` section that pytest runs as a doctest.

## Subpackages

| subpackage | contents | method details |
|---|---|---|
| `linear_models` | `LinearRegression`, `LogisticRegression`, `sigmoid` | least squares via `lstsq` or gradient descent, optional ridge penalty; binary logistic regression by gradient descent with L2 penalty and `class_weight="balanced"` |
| `neural_networks` | `MLPClassifier`, `softmax` | ReLU, tanh or sigmoid hidden layers, softmax output, backpropagation, mini-batch Adam, early stopping on training loss |
| `neighbors` | `KNeighborsClassifier`, `KNeighborsRegressor` | Euclidean distance, uniform or inverse-distance weights |
| `trees` | `DecisionTreeClassifier`, `DecisionTreeRegressor` | CART with Gini/entropy or squared error, `max_depth`, `min_samples_leaf`, `max_features`, cost-complexity pruning (`ccp_alpha`), impurity-based feature importances, `export_text` |
| `ensembles` | `RandomForestClassifier/Regressor`, `GradientBoostingClassifier/Regressor` | bagging + random feature subsets with out-of-bag scores; gradient boosting with squared error or softmax loss and Newton leaf updates, `staged_*` predictions |
| `decomposition` | `PCA` | SVD of centered data, deterministic component signs, `n_components` as int or variance fraction |
| `clustering` | `KMeans`, `DBSCAN`, `k_distances` | Lloyd's algorithm with k-means++ and multiple restarts; density-based clustering with noise label `-1` |

Supporting modules:

| module | contents |
|---|---|
| `metrics` | MSE, RMSE, MAE, R²; accuracy, balanced accuracy, precision, recall, F1 (binary/macro), confusion matrix, log loss, ROC AUC; silhouette, adjusted Rand index; `bootstrap_ci` |
| `model_selection` | `train_test_split` (optionally stratified), `group_train_test_split` and `group_kfold` (keep groups such as dancers on one side, optionally stratified) |
| `preprocessing` | `StandardScaler` |
| `base` | `BaseModel`, `NotFittedError`, input validation helpers |

## Example

```python
from dsci_ml.model_selection import group_train_test_split
from dsci_ml.preprocessing import StandardScaler
from dsci_ml.ensembles import RandomForestClassifier

train_idx, test_idx = group_train_test_split(groups, test_size=0.3, random_state=0)
scaler = StandardScaler().fit(X[train_idx])
model = RandomForestClassifier(n_estimators=200, random_state=0)
model.fit(scaler.transform(X[train_idx]), y[train_idx])
print(model.score(scaler.transform(X[test_idx]), y[test_idx]))
```
