# cmor438-dsci-ml

[![CI](https://github.com/AnweshaP27/cmor438-dsci-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/AnweshaP27/cmor438-dsci-ml/actions/workflows/ci.yml)

Final project for CMOR 438 / INDE 577 (Data Science & Machine Learning, Rice University, Fall 2026).

The repository has two parts:

1. `dsci_ml`, a Python package with ten machine learning algorithms written from scratch in NumPy, with tests and CI.
2. Five teaching notebooks that apply those algorithms to a dance science dataset: 3D motion capture of professional dancers from AIST++.

## Goals

The scientific goal is to find out how much of what makes a dance a dance is visible in simple, measurable movement. Each notebook asks one question:

| notebook | question | algorithms |
|---|---|---|
| [`01_linear_regression_tempo`](examples/01_linear_regression_tempo.ipynb) | Does body movement carry the tempo of the music? | linear regression (OLS, ridge, gradient descent), regression tree |
| [`02_logistic_regression_knn_complexity`](examples/02_logistic_regression_knn_complexity.ipynb) | Can movement alone tell a basic drill from an advanced routine? | logistic regression, k-nearest neighbors |
| [`03_neural_net_trees_ensembles_genre`](examples/03_neural_net_trees_ensembles_genre.ipynb) | Can we recognize the dance style of an unseen dancer? | neural network (MLP), classification tree, random forest, gradient boosting |
| [`04_pca_movement_dimensions`](examples/04_pca_movement_dimensions.ipynb) | What are the main dimensions of dance movement? | PCA (+ KNN to measure what is kept) |
| [`05_kmeans_dbscan_movement_families`](examples/05_kmeans_dbscan_movement_families.ipynb) | Are there movement "families" that cut across genres? | k-means, DBSCAN |

### Algorithm-to-notebook mapping

| required algorithm | implementation | notebook(s) |
|---|---|---|
| Linear regression | `dsci_ml.linear_models.LinearRegression` | 01 |
| Logistic regression | `dsci_ml.linear_models.LogisticRegression` | 02 |
| Neural network | `dsci_ml.neural_networks.MLPClassifier` | 03 |
| K-nearest neighbors | `dsci_ml.neighbors.KNeighborsClassifier` / `KNeighborsRegressor` | 02, 04 |
| Classification and regression trees | `dsci_ml.trees.DecisionTreeClassifier` / `DecisionTreeRegressor` | 01 (regression), 03 (classification) |
| Random forests | `dsci_ml.ensembles.RandomForestClassifier` / `RandomForestRegressor` | 03 |
| Additional ensemble method | `dsci_ml.ensembles.GradientBoostingClassifier` / `GradientBoostingRegressor` | 03 |
| PCA | `dsci_ml.decomposition.PCA` | 04, 05 |
| K-means | `dsci_ml.clustering.KMeans` | 05 |
| DBSCAN | `dsci_ml.clustering.DBSCAN` | 05 |

### Main findings

All results are on dancers held out from training.

- Tempo (01): a regression tree explains about half of the variance in music tempo (R² ≈ 0.5 over dancer folds) against about 0.26 for linear regression. The pelvis "bounce" locks to the beat in House and Hip-hop but much less in jazz styles.
- Complexity (02): without the trivial duration feature, basic and advanced sequences are still separated well (ROC AUC ≈ 0.95). Advanced routines have more variable trunk angles, more vertical range and higher peak limb speeds.
- Genre (03): a one-hidden-layer network reaches about 81% accuracy on 10 genres (chance 10%), ahead of random forest (≈76%), gradient boosting (≈74%) and a single tree (≈56%).
- Dimensions (04): the first three principal components read as *intensity*, *level* and *shape*. Keeping only a few components loses much of the genre information.
- Families (05): clustering does not recover genres. K-means finds four stable movement families (fast/turning, groove, controlled isolations, floor work), and DBSCAN flags Ballet Jazz, Break and advanced routines as the most unusual dances.

## Installation

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.12 (pinned in `.python-version`). Dependencies are declared in `pyproject.toml` and locked in `uv.lock`.

```bash
git clone https://github.com/AnweshaP27/cmor438-dsci-ml.git
cd cmor438-dsci-ml
uv sync            # creates .venv with the exact locked versions, installs dsci_ml in editable mode
```

The only runtime dependency of the package is NumPy. The `dev` dependency group (installed by default) adds pytest, ruff, scikit-learn (as a reference implementation for tests), pandas, matplotlib and Jupyter tooling for the notebooks.

## Running the tests

```bash
uv run pytest                         # unit tests (tests/) and docstring examples (src/)
uv run pytest --cov=dsci_ml           # with coverage
uv run pytest --nbmake examples       # execute every notebook top to bottom
uv run ruff check . && uv run ruff format --check .   # lint and formatting
```

The unit tests cover small hand-computed examples (e.g. a regression stump, a k-means problem with known centers, DBSCAN on a toy layout), core computations (impurities, softmax, backpropagation checked against finite differences), invalid inputs and unfitted models, output shapes and probability contracts, determinism with fixed seeds, and agreement with scikit-learn where the algorithms are defined the same way. A shared contract test runs every estimator through the same checks, and every model's docstring has a small example that pytest runs as a doctest.

GitHub Actions (`.github/workflows/ci.yml`) runs all of the above on every push and pull request, starting from a clean environment built with `uv sync --locked`.

## Running the examples

```bash
uv run jupyter lab examples/      # or open the notebooks in VS Code and select .venv
```

The notebooks read `data/aist_features.csv` with a relative path, so run them from the `examples/` folder (Jupyter does this by default). Each one runs in under two minutes on a laptop.

## Package organization

```
cmor438-dsci-ml/
├── src/dsci_ml/
│   ├── base.py              # BaseModel, NotFittedError, input validation
│   ├── linear_models/       # LinearRegression, LogisticRegression
│   ├── neural_networks/     # MLPClassifier
│   ├── neighbors/           # KNeighborsClassifier, KNeighborsRegressor
│   ├── trees/               # DecisionTreeClassifier, DecisionTreeRegressor
│   ├── ensembles/           # RandomForest*, GradientBoosting*
│   ├── decomposition/       # PCA
│   ├── clustering/          # KMeans, DBSCAN
│   ├── metrics.py           # regression, classification and clustering metrics
│   ├── model_selection.py   # (group) train/test splits and group k-fold
│   └── preprocessing.py     # StandardScaler
├── examples/                # teaching notebooks 01-05
├── tests/                   # pytest suite
├── scripts/build_features.py
├── data/                    # derived feature table + data README
└── .github/workflows/ci.yml
```

See [`src/dsci_ml/README.md`](src/dsci_ml/README.md) for the API conventions and a summary of each subpackage. Every public class and function has a NumPy-style docstring describing the objective it optimizes, its parameters and its fitted attributes.

## Data

- Dataset: AIST++ Dance Motion Dataset (Li et al., 2021), built on the AIST Dance Video Database (Tsuchida et al., 2019): 1,408 sequences from 30 professional dancers, 10 genres, 3D keypoints at 60 fps.
- License: the AIST++ annotations are licensed by Google LLC under CC BY 4.0. This repository includes only a derived table of per-sequence summary features (`data/aist_features.csv`), with attribution. No videos or music are included.
- Download / rebuild: `uv run python scripts/build_features.py` downloads the official release (about 830 MB, into the git-ignored `data/raw/`) and regenerates the CSV.

Full provenance, processing steps and a codebook for every column are in [`data/README.md`](data/README.md).

## Known limitations

- There are only 30 dancers, and each genre has exactly 3. Results on held-out dancers vary noticeably between folds, and per-genre results rest on a single test dancer.
- Each dance is reduced to 26 hand-designed numbers, so temporal structure (the order of moves) is lost.
- All the dancers are professional street and jazz dancers recorded in one studio, so nothing here should be generalized to other styles, levels or recording setups, or used to rate individual dancers.
- The algorithms are written for clarity and moderate data sizes. Trees are pure NumPy and Python, so they are slower than optimized libraries. DBSCAN and KNN compute full pairwise distance matrices (O(n²) memory). `LogisticRegression` is binary only, and `MLPClassifier` does classification only.
- Hyperparameters were tuned with small inner cross-validation (2 dancer folds), so the chosen values are not precise optima.

## License

Code: MIT (see `LICENSE`). Data: derived from AIST++ annotations, CC BY 4.0.
