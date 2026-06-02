# Python Data Science Refresher 🐍📊

A hands-on, end-to-end refresher for the core Python data-science stack. One
realistic (and intentionally messy) dataset — **daily ride-share demand for a
city** — is carried through the entire workflow across five Jupyter notebooks:

> **raw data → clean → explore → visualize → model**

Every notebook is annotated with *why*, not just *how*, and ships with its
outputs already rendered so you can read it like a tutorial or run it yourself.

## The learning path

| # | Notebook | What you'll brush up on |
|---|----------|-------------------------|
| 00 | [`00_numpy_foundations.ipynb`](notebooks/00_numpy_foundations.ipynb) | Arrays, dtypes, vectorization, broadcasting, boolean masks, axis aggregations |
| 01 | [`01_pandas_loading_cleaning.ipynb`](notebooks/01_pandas_loading_cleaning.ipynb) | `read_csv`, inspecting data, duplicates, missing values, dtype fixing, imputation, feature engineering |
| 02 | [`02_eda_and_stats.ipynb`](notebooks/02_eda_and_stats.ipynb) | `groupby`, correlation, t-tests, ANOVA, confidence intervals |
| 03 | [`03_visualization.ipynb`](notebooks/03_visualization.ipynb) | matplotlib Figure/Axes, seaborn distributions, scatter, boxplots, heatmaps |
| 04 | [`04_machine_learning.ipynb`](notebooks/04_machine_learning.ipynb) | train/test split, `Pipeline` + `ColumnTransformer`, regression models, MAE/RMSE/R², cross-validation, feature importance |

Work through them in order — notebook 01 produces the clean dataset that 02–04
rely on.

## Quick start

```bash
# 1. install dependencies (a virtualenv is recommended)
pip install -r requirements.txt

# 2. generate the (messy) raw dataset
python data/generate_data.py

# 3. launch Jupyter and open the notebooks/ folder
jupyter notebook        # or: jupyter lab
```

Then open `notebooks/00_numpy_foundations.ipynb` and run cells with
**Shift+Enter**.

> Tip: the committed notebooks already contain rendered outputs, so you can also
> just read them top-to-bottom on GitHub before running anything.

## The dataset

`data/generate_data.py` synthesizes ~2 years of daily ride-share records with
**genuine signal** (seasonality, weather effects, weekday vs. weekend patterns)
and **deliberate mess** (missing values, duplicate rows, inconsistent text
labels, impossible sensor readings) so the cleaning and analysis steps have real
work to do. It's fully reproducible (fixed random seed) and needs no network.

| column | meaning |
|--------|---------|
| `date` | calendar day |
| `season` | winter / spring / summer / fall |
| `holiday`, `workingday` | 0/1 flags |
| `weather` | clear / cloudy / rain / heavy_rain |
| `temp`, `humidity`, `windspeed` | daily weather measurements |
| `casual_riders`, `registered_riders` | rider counts by type |
| `total_riders` | **prediction target** (casual + registered) |

## Regenerating the notebooks

The notebooks are authored in `build_notebooks.py` (so the curriculum is
diff-friendly). To rebuild and re-run them end-to-end:

```bash
python build_notebooks.py
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```
