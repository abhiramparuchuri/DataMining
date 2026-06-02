"""
Build the five refresher notebooks programmatically with nbformat.

Keeping the notebooks in a build script (rather than hand-editing .ipynb JSON)
means the whole curriculum is version-control friendly and easy to regenerate:

    python build_notebooks.py          # writes notebooks/*.ipynb
    jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb

Each notebook is a list of (kind, source) cells.  kind is "md" or "code".
"""

import nbformat as nbf
from pathlib import Path

NB_DIR = Path("notebooks")
NB_DIR.mkdir(exist_ok=True)


def md(text: str):
    return ("md", text.strip("\n"))


def code(text: str):
    return ("code", text.strip("\n"))


def write_notebook(name: str, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(src) if kind == "md" else nbf.v4.new_code_cell(src)
        for kind, src in cells
    ]
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    path = NB_DIR / name
    nbf.write(nb, path)
    print(f"wrote {path} ({len(cells)} cells)")


# ===========================================================================
# 00 - NumPy foundations
# ===========================================================================
nb00 = [
    md("""
# 00 · NumPy foundations

> **The project:** across these notebooks we predict *daily ride-share demand*
> for a city. But first, the engine underneath pandas, scikit-learn and almost
> everything in data science: **NumPy**.

NumPy gives you the `ndarray` — a fast, typed, n-dimensional array — plus
*vectorized* operations that run in compiled C instead of slow Python loops.

Run each cell with **Shift+Enter**. Edit and re-run freely; that's the point.
"""),
    code("""
import numpy as np
print("numpy", np.__version__)
"""),
    md("""
## 1. Creating arrays

An array has a `dtype` (element type) and a `shape` (size along each axis).
Unlike a Python list, every element shares one dtype, which is what makes it fast.
"""),
    code("""
a = np.array([1, 2, 3, 4])           # from a list
zeros = np.zeros((2, 3))             # 2x3 of 0.0
ones = np.ones(5)
rng = np.arange(0, 10, 2)            # like range(): [0 2 4 6 8]
lin = np.linspace(0, 1, 5)          # 5 evenly spaced points incl. endpoints

for name, arr in [("a", a), ("zeros", zeros), ("rng", rng), ("lin", lin)]:
    print(f"{name:6} shape={arr.shape} dtype={arr.dtype} -> {arr.ravel()}")
"""),
    md("""
## 2. Why vectorize? (it's not just style)

The same computation, looped in Python vs. vectorized in NumPy. Watch the time.
"""),
    code("""
import time

big = np.arange(1_000_000, dtype=float)

t0 = time.perf_counter()
loop = [x * 2 + 1 for x in big]          # pure Python loop
t1 = time.perf_counter()
vec = big * 2 + 1                         # vectorized
t2 = time.perf_counter()

print(f"python loop : {t1 - t0:.4f}s")
print(f"numpy vector: {t2 - t1:.4f}s")
print(f"speedup     : ~{(t1 - t0) / (t2 - t1):.0f}x")
"""),
    md("""
## 3. Broadcasting

NumPy *stretches* arrays of compatible shapes so you can combine them without
writing loops. A scalar broadcasts against everything; a `(3,)` row broadcasts
across every row of a `(2, 3)` matrix.
"""),
    code("""
m = np.array([[1, 2, 3],
              [4, 5, 6]])
col_means = m.mean(axis=0)        # mean down each column -> shape (3,)
centered = m - col_means          # (2,3) - (3,) broadcasts row-wise
print("col means:", col_means)
print("centered:\\n", centered)
"""),
    md("""
## 4. Indexing, slicing & boolean masks

Boolean masks are the heart of data filtering — pandas' `df[df.x > 0]` is this
idea one level up.
"""),
    code("""
x = np.array([10, 25, 3, 47, 8, 31])
print("x[1:4]      ->", x[1:4])         # slice
print("x[-1]       ->", x[-1])          # last
mask = x > 20
print("mask        ->", mask)
print("x[x > 20]   ->", x[mask])        # keep only elements > 20
x[x < 10] = 0                            # assign through a mask
print("after zero  ->", x)
"""),
    md("""
## 5. Aggregations along an axis

`axis=0` collapses rows (gives one value per column); `axis=1` collapses columns.
This `axis` idea reappears constantly in pandas.
"""),
    code("""
grid = np.array([[1, 2, 3],
                 [4, 5, 6],
                 [7, 8, 9]])
print("sum all      :", grid.sum())
print("sum axis=0   :", grid.sum(axis=0))   # per column
print("mean axis=1  :", grid.mean(axis=1))  # per row
print("max, argmax  :", grid.max(), grid.argmax())
"""),
    md("""
## 6. Random numbers (reproducibly)

Use a `Generator` with a fixed seed so results are repeatable — essential for
science and for debugging.
"""),
    code("""
gen = np.random.default_rng(0)
sample = gen.normal(loc=50, scale=10, size=1000)   # 1000 draws ~ N(50, 10)
print(f"mean={sample.mean():.2f}  std={sample.std():.2f}")
print("percentiles 25/50/75:", np.round(np.percentile(sample, [25, 50, 75]), 1))
"""),
    md("""
### ✅ Takeaways
- Arrays are typed + shaped; operations are **vectorized** (fast, no loops).
- **Broadcasting** combines different-but-compatible shapes.
- **Boolean masks** filter and assign.
- `axis=0` = down columns, `axis=1` = across rows.

Next: **`01_pandas_loading_cleaning.ipynb`** — load the (messy) rides dataset
and whip it into shape.
"""),
]

# ===========================================================================
# 01 - pandas: loading & cleaning
# ===========================================================================
nb01 = [
    md("""
# 01 · pandas — loading & cleaning the rides data

Real data is dirty. Our `data/raw_rides.csv` was generated with deliberate
problems: missing values, duplicate rows, inconsistent text labels, and a few
physically impossible sensor readings. This notebook turns it into a clean,
analysis-ready table saved as `data/rides_clean.csv`.

> If the CSV doesn't exist yet, run `python data/generate_data.py` from the repo
> root first.
"""),
    code("""
import pandas as pd
import numpy as np

pd.set_option("display.max_columns", None)

# parse_dates turns the 'date' column into real datetime objects on load
df = pd.read_csv("../data/raw_rides.csv", parse_dates=["date"])
print("shape:", df.shape)
df.head()
"""),
    md("""
## 1. First look: `info`, `describe`, dtypes

`info()` shows column dtypes and non-null counts (spot the missing values).
`describe()` summarizes numeric columns — watch for impossible min/max.
"""),
    code("""
df.info()
"""),
    code("""
df.describe()
"""),
    md("""
Two red flags already: `humidity` max is absurd (should be 0–100) and `temp`
min/max are impossible for a city. We'll fix those. First, structure problems.
"""),
    md("""
## 2. Duplicate rows

The raw file contains a few exact-duplicate rows. Find and drop them.
"""),
    code("""
print("duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates().reset_index(drop=True)
print("shape after dropping:", df.shape)
"""),
    md("""
## 3. Sort by date

The rows were shuffled. Sorting chronologically lets us use time-based
interpolation later and makes the time-series plots meaningful.
"""),
    code("""
df = df.sort_values("date").reset_index(drop=True)
df[["date", "season", "weather", "temp"]].head()
"""),
    md("""
## 4. Clean the text columns

`season` has inconsistent casing (`SUMMER`, `Summer`, `summer`) and `weather`
has stray whitespace. Normalize both with vectorized string methods (`.str`).
"""),
    code("""
print("season BEFORE:", df["season"].unique())
df["season"] = df["season"].str.strip().str.lower()
df["weather"] = df["weather"].str.strip()        # drop padding; leaves NaN as NaN
print("season AFTER :", df["season"].unique())
print("weather vals :", df["weather"].dropna().unique())
"""),
    md("""
## 5. Quarantine impossible values → NaN

Replace physically impossible readings with `NaN` so we can impute them
uniformly with the genuinely-missing ones. Humidity must be 0–100; city temps
realistically sit within roughly -30…50 °C.
"""),
    code("""
bad_humidity = (df["humidity"] <= 0) | (df["humidity"] > 100)
bad_temp = (df["temp"] < -30) | (df["temp"] > 50)
print("impossible humidity:", int(bad_humidity.sum()),
      "| impossible temp:", int(bad_temp.sum()))

df.loc[bad_humidity, "humidity"] = np.nan
df.loc[bad_temp, "temp"] = np.nan

print("\\nMissing values now:")
print(df.isna().sum())
"""),
    md("""
## 6. Impute the gaps

Strategy depends on the column:
- **Numeric, time-ordered** (`temp`, `humidity`, `windspeed`): linear
  interpolation — neighbouring days are good estimates of a missing day.
- **Categorical** (`weather`): forward/back fill — yesterday's weather is a fine guess.
"""),
    code("""
for col in ["temp", "humidity", "windspeed"]:
    df[col] = df[col].interpolate(method="linear", limit_direction="both")

df["weather"] = df["weather"].ffill().bfill()

print("Missing values after imputation:")
print(df.isna().sum())
"""),
    md("""
## 7. Set sensible dtypes

Categorical columns as `category` (saves memory, signals intent); the binary
flags stay integer.
"""),
    code("""
for col in ["season", "weather"]:
    df[col] = df[col].astype("category")

df.dtypes
"""),
    md("""
## 8. Feature engineering: calendar columns

Pull structure out of the date so later notebooks can group and model by it.
"""),
    code("""
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["dayofweek"] = df["date"].dt.dayofweek          # 0=Mon ... 6=Sun
df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
df[["date", "year", "month", "dayofweek", "is_weekend"]].head()
"""),
    md("""
## 9. Sanity check & save

A quick consistency check, then write the clean table for the next notebooks.
"""),
    code("""
# total_riders should equal casual + registered
mismatch = (df["total_riders"] != df["casual_riders"] + df["registered_riders"]).sum()
print("rows where total != casual + registered:", int(mismatch))

assert df.isna().sum().sum() == 0, "still have missing values!"
df.to_csv("../data/rides_clean.csv", index=False)
print("wrote ../data/rides_clean.csv", df.shape)
df.head()
"""),
    md("""
### ✅ Takeaways
- `read_csv(parse_dates=...)`, then `info()` / `describe()` to triage.
- Drop duplicates, sort, normalize text with `.str`.
- Turn impossible values into `NaN`, then **impute** by column type
  (interpolate numerics, fill categoricals).
- Engineer calendar features and persist a clean dataset.

Next: **`02_eda_and_stats.ipynb`**.
"""),
]

# ===========================================================================
# 02 - EDA & statistics
# ===========================================================================
nb02 = [
    md("""
# 02 · Exploratory data analysis & statistics

Now that the data is clean, *understand it* before modelling. EDA answers:
what drives ridership, how do groups differ, and are those differences real or
just noise?
"""),
    code("""
import pandas as pd
import numpy as np
from scipy import stats

df = pd.read_csv("../data/rides_clean.csv", parse_dates=["date"])
for c in ["season", "weather"]:
    df[c] = df[c].astype("category")
df.shape
"""),
    md("""
## 1. Summary statistics & category counts
"""),
    code("""
display(df[["temp", "humidity", "windspeed", "total_riders"]].describe().round(1))
print("\\nDays per weather type:")
print(df["weather"].value_counts())
"""),
    md("""
## 2. Group comparisons with `groupby`

The data-science workhorse: split rows into groups, aggregate each.
"""),
    code("""
by_season = df.groupby("season", observed=True)["total_riders"].agg(["mean", "median", "std", "count"])
print("Ridership by season:")
display(by_season.round(0))

print("\\nMean ridership by weather:")
display(df.groupby("weather", observed=True)["total_riders"].mean().round(0).sort_values(ascending=False))
"""),
    md("""
## 3. Correlation: what moves with ridership?

Pearson correlation in `[-1, 1]`. Near 0 ≈ no *linear* relationship (a curved
relationship can still hide there — we'll see temperature is curved).
"""),
    code("""
num_cols = ["temp", "humidity", "windspeed", "casual_riders",
            "registered_riders", "total_riders", "is_weekend", "workingday"]
corr = df[num_cols].corr()
display(corr["total_riders"].sort_values(ascending=False).round(2).to_frame("corr_with_total"))
"""),
    md("""
## 4. Hypothesis test #1 — do working days differ from days off?

Question: is mean ridership different on working days vs. days off? Use an
**independent two-sample t-test**. The *p-value* is the probability of seeing a
gap this large if there were truly no difference; conventionally `p < 0.05`
counts as evidence of a real difference.
"""),
    code("""
work = df.loc[df["workingday"] == 1, "total_riders"]
off = df.loc[df["workingday"] == 0, "total_riders"]

t, p = stats.ttest_ind(work, off, equal_var=False)
print(f"working-day mean : {work.mean():.0f}")
print(f"day-off    mean : {off.mean():.0f}")
print(f"t = {t:.2f},  p = {p:.4f}")
print("=> difference is", "statistically significant" if p < 0.05 else "not significant")
"""),
    md("""
## 5. Hypothesis test #2 — does season matter? (ANOVA)

A t-test compares two groups; **one-way ANOVA** compares the means of several
groups at once (the four seasons here).
"""),
    code("""
groups = [g["total_riders"].values for _, g in df.groupby("season", observed=True)]
f, p = stats.f_oneway(*groups)
print(f"ANOVA across seasons:  F = {f:.1f},  p = {p:.2e}")
print("=> at least one season differs" if p < 0.05 else "=> no detectable difference")
"""),
    md("""
## 6. A confidence interval for the mean

Beyond "is there a difference", *how big* is the daily mean, with uncertainty?
A 95% CI gives a plausible range for the true mean.
"""),
    code("""
x = df["total_riders"]
mean = x.mean()
sem = stats.sem(x)                                  # standard error of the mean
lo, hi = stats.t.interval(0.95, len(x) - 1, loc=mean, scale=sem)
print(f"mean daily riders = {mean:.0f}  (95% CI: {lo:.0f} – {hi:.0f})")
"""),
    md("""
### ✅ Takeaways
- `groupby(...).agg(...)` to compare groups; `value_counts()` for categories.
- Correlation finds **linear** links (mind the curved ones).
- **t-test** = two groups, **ANOVA** = many groups; small *p* ⇒ likely real.
- A **confidence interval** reports an estimate *with* its uncertainty.

Next: **`03_visualization.ipynb`** — see all of this.
"""),
]

# ===========================================================================
# 03 - Visualization
# ===========================================================================
nb03 = [
    md("""
# 03 · Visualization with matplotlib & seaborn

A picture finds patterns no `describe()` will. **matplotlib** is the low-level
engine (full control); **seaborn** sits on top for fast statistical charts.
"""),
    code("""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (9, 4)

df = pd.read_csv("../data/rides_clean.csv", parse_dates=["date"])
for c in ["season", "weather"]:
    df[c] = df[c].astype("category")
df.head(3)
"""),
    md("""
## 1. The Figure / Axes model

Every matplotlib chart lives on an **Axes** inside a **Figure**. Create them
explicitly with `plt.subplots()` — it scales cleanly to multi-panel layouts.
"""),
    code("""
fig, ax = plt.subplots()
ax.plot(df["date"], df["total_riders"], lw=0.8, color="steelblue")
ax.set_title("Daily ride-share demand over time")
ax.set_xlabel("date")
ax.set_ylabel("total riders")
plt.show()
"""),
    md("""
The yearly wave is obvious — high summer, low winter. That's the seasonality our
model will need to capture.

## 2. Distributions — histogram + KDE
"""),
    code("""
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(df["total_riders"], kde=True, ax=axes[0], color="teal")
axes[0].set_title("Distribution of daily riders")
sns.histplot(df["temp"], kde=True, ax=axes[1], color="darkorange")
axes[1].set_title("Distribution of temperature (°C)")
plt.tight_layout()
plt.show()
"""),
    md("""
## 3. Relationships — scatter, coloured by season

Temperature vs. riders. The relationship rises then *falls* when it gets too
hot — a curve a plain correlation underrates.
"""),
    code("""
fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=df, x="temp", y="total_riders", hue="season",
                alpha=0.7, ax=ax)
ax.set_title("Riders vs. temperature, by season")
plt.show()
"""),
    md("""
## 4. Group comparison — boxplots by weather

Boxes show median, quartiles and outliers — great for comparing categories.
"""),
    code("""
order = ["clear", "cloudy", "rain", "heavy_rain"]
fig, ax = plt.subplots(figsize=(8, 4.5))
sns.boxplot(data=df, x="weather", y="total_riders",
            order=[w for w in order if w in df["weather"].cat.categories], ax=ax)
ax.set_title("Ridership drops as weather worsens")
plt.show()
"""),
    md("""
## 5. Correlation heatmap

The whole correlation matrix at a glance.
"""),
    code("""
num_cols = ["temp", "humidity", "windspeed", "casual_riders",
            "registered_riders", "total_riders", "is_weekend"]
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm",
            center=0, ax=ax)
ax.set_title("Correlation matrix")
plt.tight_layout()
plt.show()
"""),
    md("""
## 6. Seasonal pattern — monthly averages (and saving a figure)
"""),
    code("""
monthly = df.groupby("month", observed=True)["total_riders"].mean()
fig, ax = plt.subplots(figsize=(9, 4))
monthly.plot(kind="bar", color="mediumseagreen", ax=ax)
ax.set_title("Average daily riders by month")
ax.set_xlabel("month"); ax.set_ylabel("avg riders")
plt.tight_layout()
fig.savefig("../monthly_demand.png", dpi=120)   # export for a report/README
plt.show()
print("saved ../monthly_demand.png")
"""),
    md("""
### ✅ Takeaways
- Build charts on explicit **Figure/Axes**; `plt.subplots()` scales to grids.
- seaborn = fast statistical plots: `histplot`, `scatterplot` (with `hue`),
  `boxplot`, `heatmap`.
- Plots reveal **non-linear** structure (the temperature curve) that summary
  stats miss. Save with `fig.savefig(...)`.

Next: **`04_machine_learning.ipynb`** — predict demand.
"""),
]

# ===========================================================================
# 04 - Machine learning
# ===========================================================================
nb04 = [
    md("""
# 04 · Machine learning — predicting daily demand

Goal: predict `total_riders` from the weather and calendar features. This is a
**regression** problem (continuous target). We'll build a proper scikit-learn
**Pipeline** so preprocessing and the model travel together and we never leak
test information into training.
"""),
    code("""
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("../data/rides_clean.csv", parse_dates=["date"])
df.shape
"""),
    md("""
## 1. Choose features (X) and target (y)

We predict **total** riders, so we must *exclude* `casual_riders` and
`registered_riders` — they sum to the target and would be cheating (leakage).
"""),
    code("""
numeric_features = ["temp", "humidity", "windspeed", "month", "dayofweek"]
categorical_features = ["season", "weather", "holiday", "workingday", "is_weekend"]

X = df[numeric_features + categorical_features]
y = df["total_riders"]
print("X:", X.shape, "| y:", y.shape)
"""),
    md("""
## 2. Train / test split

Hold out 20% the model never sees in training, so our score estimates
performance on *new* days. `random_state` makes the split reproducible.
"""),
    code("""
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
print("train:", X_train.shape[0], "| test:", X_test.shape[0])
"""),
    md("""
## 3. Preprocessing with `ColumnTransformer`

Numeric columns get **standardized** (mean 0, std 1); categoricals get
**one-hot encoded** (each category → its own 0/1 column). Wrapping this in a
pipeline means the scaler/encoder are fit on *train only*.
"""),
    code("""
preprocess = ColumnTransformer([
    ("num", StandardScaler(), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
])
"""),
    md("""
## 4. Baseline model — linear regression

Always start with a simple, interpretable baseline before reaching for anything
fancier.
"""),
    code("""
def evaluate(name, model, X_te, y_te):
    pred = model.predict(X_te)
    mae = mean_absolute_error(y_te, pred)
    rmse = np.sqrt(mean_squared_error(y_te, pred))
    r2 = r2_score(y_te, pred)
    print(f"{name:18}  MAE={mae:7.1f}   RMSE={rmse:7.1f}   R2={r2:.3f}")
    return pred

lin = Pipeline([("prep", preprocess), ("model", LinearRegression())])
lin.fit(X_train, y_train)
_ = evaluate("LinearRegression", lin, X_test, y_test)
"""),
    md("""
- **MAE** — average absolute error in riders (same units as target; intuitive).
- **RMSE** — like MAE but punishes big misses harder.
- **R²** — fraction of variance explained; 1.0 perfect, 0 = no better than the mean.

## 5. A stronger model — random forest

A forest of decision trees captures **non-linear** effects (like that
temperature curve) and feature interactions without us hand-crafting them.
"""),
    code("""
rf = Pipeline([
    ("prep", preprocess),
    ("model", RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)),
])
rf.fit(X_train, y_train)
rf_pred = evaluate("RandomForest", rf, X_test, y_test)
"""),
    md("""
## 6. Cross-validation — is the gain real?

A single split can be lucky. **5-fold CV** trains/tests on five different splits
and reports the spread, a sturdier estimate.
"""),
    code("""
scores = cross_val_score(rf, X, y, cv=5, scoring="r2")
print("RF cross-val R2 per fold:", np.round(scores, 3))
print(f"mean R2 = {scores.mean():.3f}  (+/- {scores.std():.3f})")
"""),
    md("""
## 7. What did the model rely on? (feature importance)

Map importances back to the expanded (one-hot) feature names.
"""),
    code("""
feat_names = rf.named_steps["prep"].get_feature_names_out()
importances = rf.named_steps["model"].feature_importances_
imp = (pd.Series(importances, index=feat_names)
         .sort_values(ascending=False)
         .head(10))
display(imp.round(3).to_frame("importance"))
"""),
    md("""
## 8. Diagnostic — predicted vs. actual

On a perfect model every point sits on the diagonal. Scatter around it is error;
systematic curving away signals a pattern the model missed.
"""),
    code("""
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_test, rf_pred, alpha=0.5, edgecolor="none")
lims = [min(y_test.min(), rf_pred.min()), max(y_test.max(), rf_pred.max())]
ax.plot(lims, lims, "r--", lw=1.5, label="perfect")
ax.set_xlabel("actual riders"); ax.set_ylabel("predicted riders")
ax.set_title("Random forest: predicted vs. actual")
ax.legend()
plt.show()
"""),
    md("""
### ✅ Takeaways
- Frame the task, pick features, and **avoid leakage** (we dropped the rider
  sub-counts).
- **`train_test_split`** to estimate performance on unseen data.
- A **`Pipeline` + `ColumnTransformer`** fits preprocessing on train only.
- Read **MAE / RMSE / R²**; confirm with **cross-validation**; interpret via
  **feature importance** and a **predicted-vs-actual** plot.

### Where to go next
- Try `GradientBoostingRegressor` or `HistGradientBoostingRegressor`.
- Tune hyperparameters with `GridSearchCV`.
- Respect time order with `TimeSeriesSplit` (these are sequential days).
- Add lag features (yesterday's demand) for a real forecasting setup.

🎉 You've gone end-to-end: NumPy → clean → explore → visualize → model.
"""),
]

if __name__ == "__main__":
    write_notebook("00_numpy_foundations.ipynb", nb00)
    write_notebook("01_pandas_loading_cleaning.ipynb", nb01)
    write_notebook("02_eda_and_stats.ipynb", nb02)
    write_notebook("03_visualization.ipynb", nb03)
    write_notebook("04_machine_learning.ipynb", nb04)
    print("done.")
