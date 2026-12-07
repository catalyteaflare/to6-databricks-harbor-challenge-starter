# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "shap==0.49.1",
# ]
# ///
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------

import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")

# COMMAND ----------

# MAGIC %pip install shap==0.49.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Connection Test
# MAGIC %sql
# MAGIC SELECT COUNT(*) FROM training.to6_challenge4_inputs.new_returns

# COMMAND ----------

# DBTITLE 1,Connection Test
from pathlib import Path
import json

# This notebook's own folder, found when the cell runs: no path is typed, so none is saved.
notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
task_root = Path("/Workspace" + notebook_path).parent
assert (task_root / "CHALLENGE.md").is_file(), "Check the Git folder path"
practice_result = spark.sql("SELECT 1 AS connection_check").first().asDict()
assert practice_result == {"connection_check": 1}
(task_root / "outputs").mkdir(exist_ok=True)
(task_root / "outputs/connection-practice.json").write_text(
    json.dumps(practice_result) + "\n", encoding="utf-8"
)

# COMMAND ----------

# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
EXPERIMENT = f"/Users/{workspace_user}/week-04-challenge"  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# DBTITLE 1,Exploring the Closed Returns Data
# MAGIC %sql
# MAGIC SELECT * FROM training.to6_challenge4_inputs.closed_returns
# MAGIC LIMIT 10;

# COMMAND ----------

# DBTITLE 1,Train on 2020-2022 data: 2,000 rows
# MAGIC %sql
# MAGIC SELECT COUNT(*)
# MAGIC FROM training.to6_challenge4_inputs.closed_returns
# MAGIC WHERE exam_result IS NOT NULL AND tax_year BETWEEN 2020 AND 2022

# COMMAND ----------

# DBTITLE 1,Training Data Split: 192 change, 1808 no change
# MAGIC %sql
# MAGIC SELECT exam_result, COUNT(*)
# MAGIC FROM training.to6_challenge4_inputs.closed_returns
# MAGIC WHERE exam_result IS NOT NULL AND tax_year BETWEEN 2020 AND 2022
# MAGIC GROUP by exam_result

# COMMAND ----------

# DBTITLE 1,Testing Data Split: 95 change, 905 no-change
# MAGIC %sql
# MAGIC SELECT exam_result, COUNT(*)
# MAGIC FROM training.to6_challenge4_inputs.closed_returns
# MAGIC WHERE exam_result IS NOT NULL AND tax_year = 2023
# MAGIC GROUP by exam_result

# COMMAND ----------

training_accuracy = 1 - 192/(1808+192)
testing_accuracy = 1 - 95/(905+95)
print(training_accuracy, testing_accuracy)

# COMMAND ----------

# Your work here.

# The exam_result label records the outcome of exam: whether there was a change to how much tax the taxpayer owed. We will only take a look at returns that completed examination and have a recorded exam_result, so we excluded rows where exam_result IS NULL since that means we don't know the outcome of the exam, so the model will not learn from this. 
# Across training (tax year 2020-2022) and testing data (tax year 2023), only about 10% of examined returns resulted in a change, so there is an imbalance in our data. A model could always guess "no change" and be right ~90.5% of the time. We therefore want to beat 90.5% accuracy or above. 

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------

# DBTITLE 1,Revisit what columns we have
# MAGIC %sql
# MAGIC SELECT * FROM training.to6_challenge4_inputs.closed_returns
# MAGIC LIMIT 10;

# COMMAND ----------

# DBTITLE 1,NULL Columns
# MAGIC %sql
# MAGIC SELECT COUNT(*)
# MAGIC FROM training.to6_challenge4_inputs.closed_returns
# MAGIC WHERE withholding_amt IS NULL

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT withholding_amt, wages_amt, *
# MAGIC FROM training.to6_challenge4_inputs.closed_returns
# MAGIC WHERE withholding_amt IS NULL

# COMMAND ----------

# Your work here.

# return_id: Not a feature, since it is just an incremental ID for each return and does not give us information about what the taxpayer might owe
# tax_year: Not a feature. In real life, perhaps we can use it as a feature to correlate certain tax conditions and even fraud schemes with the times that they're popular, but in this scenario I think we should treat all returns (across different tax years) equally
# filer_zip: Not a feature. We cannot use filer's identifying information, such as where they live. 
# wages_amt: A feature. How much a taxpayer earned in wages is known at time of filing and can be a strong indicator of whether they are likely to have a change in tax owed. One example is low-income taxpayers, who earn less than the standard deduction amount, and will owe no taxes so likely their case will not result in a change
# wages_prior_year_amt: A feature. Prior year's data can help identify taxpayers whose earnings jumped, and may now be subject to different tax rules, and therefore are lilely to result in a change to amount owed
# agi_amt: A feature. Similar to wages_amt, AGI is known at time of filing and will give a clearer picture of the taxpayer's financial situation and is likely to be correlated with exam outcomes. Combined with tax already paid, we can estimate if a specific taxpayer paid less tax than they were supposed to
# deduction_amt: A feature. This is known at time of filing and will help us see how much of taxpayer's income is not taxable to estimate whether they paid the tax they owe. Very high or very low deductions are also informative, likley pointing to situations that need a closer look
# total_tax_amt: A feature. This is key to determining whether the taxpayer is likely to owe more tax on top of what they paid, in proportion to their earnings
# withholding_amt: A feature. This is known at time of filing and gives more information about the taxpayer's financial situation and will likely be correlated with whether a return will result in a change after examination. This is the only field that has nulls. Generally, at least the federal tax is deducted from employee's paycheck throughout the year. From the rows that have null withoholding_amt, mosty of them have non-null wages, meaning they earned money by working and likely did have withholdings. 
# prior_year_amended: A feature. This is an informative piece of data, since if a taxpayer's situation recently changed/they amended their return last year, it could be that this year will require another change as well.
# posted_adjustment_amt: Not a feature. This information is not available at time of filing, it is the numerical change resulting after exam, so using it as a feature would be "leaking" the result data ahead of time.
# synthetic_group: Not a feature. Due to rule 3.
# exam_result: Not a feature. This information is not available at time of filing, it is the outcome of the exam (change or no change)

# COMMAND ----------

# DBTITLE 1,Feature list
# Features the model may learn from 
# Raw columns, all known when a 2024 return is scored:
RAW_FEATURES = [
    "wages_amt",             # Form 1040 body, when filed
    "wages_prior_year_amt",  # previous year's Form 1040 body, before this return is filed
    "agi_amt",               # Form 1040 body, when filed
    "deduction_amt",         # Form 1040 body, when filed
    "total_tax_amt",         # Form 1040 body, when filed
    "withholding_amt",       # Form 1040 body, when filed; NULL = no amount in the extract
    "prior_year_amended",    # group's filing records, before this return is filed
]
# Derived from withholding_amt so a missing amount and a true zero stay different:
DERIVED_FEATURES = ["withholding_missing"]  # 1 when withholding_amt is NULL, else 0
FEATURES = RAW_FEATURES + DERIVED_FEATURES

# Left out: return_id, tax_year, filer_zip, posted_adjustment_amt, synthetic_group, exam_result
EXCLUDED = ["return_id", "tax_year", "filer_zip", "posted_adjustment_amt", "synthetic_group", "exam_result"]
LABEL = "exam_result"

# Check: every input column is either a raw feature or excluded, never both.
closed_cols = set(spark.table(CLOSED_TABLE).columns)
new_cols = set(spark.table(NEW_TABLE).columns)
assert closed_cols == set(RAW_FEATURES) | set(EXCLUDED), closed_cols ^ (set(RAW_FEATURES) | set(EXCLUDED))
assert not set(RAW_FEATURES) & set(EXCLUDED)
assert set(RAW_FEATURES) <= new_cols, set(RAW_FEATURES) - new_cols
print("FEATURES:", FEATURES)
print("EXCLUDED:", EXCLUDED)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

# DBTITLE 1,Prepare train, holdout and score frames
import numpy as np
import pandas as pd

# Pinned input versions (Delta time travel) so a replay reads the same rows.
CLOSED_VERSION = 34
NEW_VERSION = 13

# Fixed row order: sort by return_id.
closed_pd = (spark.read.option("versionAsOf", CLOSED_VERSION).table(CLOSED_TABLE)
             .toPandas().sort_values("return_id").reset_index(drop=True))
new_pd = (spark.read.option("versionAsOf", NEW_VERSION).table(NEW_TABLE)
          .toPandas().sort_values("return_id").reset_index(drop=True))

# Rule 4: only closed examinations have a result. Rule 5: train 2020-2022, judge 2023, list 2024.
eligible = closed_pd[closed_pd[LABEL].notna()]
train_pd = eligible[eligible["tax_year"].between(2020, 2022)]
holdout_pd = eligible[eligible["tax_year"] == 2023]

# Fill value for a missing withholding amount, learned from the training years only.
WITHHOLDING_FILL = float(train_pd["withholding_amt"].median())

def build_features(df):
    """Feature table indexed by return_id; a missing withholding amount stays distinct from a true zero."""
    X = df[RAW_FEATURES].astype(float).copy()
    X["withholding_missing"] = X["withholding_amt"].isna().astype(int)
    X["withholding_amt"] = X["withholding_amt"].fillna(WITHHOLDING_FILL)
    X.index = df["return_id"].values
    return X[FEATURES]

X_train, X_holdout, X_2024 = build_features(train_pd), build_features(holdout_pd), build_features(new_pd)
y_train = (train_pd[LABEL] == "change").astype(int).values   # 1 = change
y_holdout = (holdout_pd[LABEL] == "change").astype(int).values

# Baseline (outcome 1): majority class learned on 2020-2022, measured on 2023.
majority_class = int(round(y_train.mean())) if y_train.mean() != 0.5 else 0
BASELINE_ACCURACY = float((y_holdout == majority_class).mean())

assert X_train.isna().sum().sum() == 0 and X_holdout.isna().sum().sum() == 0 and X_2024.isna().sum().sum() == 0
print({"train_rows": len(X_train), "train_change": int(y_train.sum()),
       "holdout_rows": len(X_holdout), "holdout_change": int(y_holdout.sum()),
       "score_rows": len(X_2024), "withholding_fill": WITHHOLDING_FILL,
       "majority_class": "change" if majority_class else "no change",
       "baseline_accuracy": BASELINE_ACCURACY})

# COMMAND ----------

# Your work here
# Candidate 1: logistic regression
import mlflow
import sklearn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, average_precision_score

mlflow.set_experiment(EXPERIMENT)
SEED = 42
LR_SETTINGS = {"C": 1.0, "max_iter": 1000, "solver": "lbfgs"}

# StandardScaler keeps feature names and order, as the pushes helper requires.
lr_model = Pipeline([
    ("scale", StandardScaler()),
    ("model", LogisticRegression(random_state=SEED, **LR_SETTINGS)),
])

with mlflow.start_run(run_name="candidate_logistic_regression") as lr_run:
    lr_model.fit(X_train, y_train)
    lr_holdout_score = lr_model.predict_proba(X_holdout)[:, 1]   # score for change
    mlflow.log_params({
        "model_type": "LogisticRegression",
        **{f"setting_{k}": v for k, v in LR_SETTINGS.items()},
        "seed": SEED,
        "features": ",".join(FEATURES),
        "withholding_fill": WITHHOLDING_FILL,
        "split_train": "tax_year 2020-2022, closed results",
        "split_judge": "tax_year 2023, closed results",
        "measure": "accuracy vs majority baseline; confusion counts at capacity flags",
        "closed_version": CLOSED_VERSION,
        "new_version": NEW_VERSION,
        "sklearn_version": sklearn.__version__,
    })
    mlflow.log_metrics({
        "baseline_accuracy": BASELINE_ACCURACY,
        "accuracy_at_0_5": accuracy_score(y_holdout, (lr_holdout_score >= 0.5).astype(int)),
        "roc_auc": roc_auc_score(y_holdout, lr_holdout_score),
        "average_precision": average_precision_score(y_holdout, lr_holdout_score),
    })

LR_RUN_ID = lr_run.info.run_id
print("LR run:", LR_RUN_ID)

# COMMAND ----------

# DBTITLE 1,Candidate 2: decision tree
# Candidate 2: decision tree
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

# Rule 5: settings are chosen by 5-fold cross-validation on the 2020-2022 rows only; 2023 is never used to choose.
TREE_GRID = [{"max_depth": d, "min_samples_leaf": leaf} for d in (3, 4, 5, 6) for leaf in (20, 50)]
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
cv_results = []
for settings in TREE_GRID:
    cv_ap = cross_val_score(DecisionTreeClassifier(random_state=SEED, **settings),
                            X_train, y_train, cv=cv, scoring="average_precision").mean()
    cv_results.append({**settings, "cv_average_precision": round(float(cv_ap), 4)})
cv_table = pd.DataFrame(cv_results)
display(cv_table)

# Best CV average precision; ties go to the shallower, then larger-leaf (simpler) tree.
best = cv_table.sort_values(["cv_average_precision", "max_depth", "min_samples_leaf"],
                            ascending=[False, True, False]).iloc[0]
TREE_SETTINGS = {"max_depth": int(best["max_depth"]), "min_samples_leaf": int(best["min_samples_leaf"])}

tree_model = DecisionTreeClassifier(random_state=SEED, **TREE_SETTINGS)

with mlflow.start_run(run_name="candidate_decision_tree") as tree_run:
    tree_model.fit(X_train, y_train)
    tree_holdout_score = tree_model.predict_proba(X_holdout)[:, 1]   # score for change
    mlflow.log_params({
        "model_type": "DecisionTreeClassifier",
        **{f"setting_{k}": v for k, v in TREE_SETTINGS.items()},
        "settings_chosen_by": "5-fold CV average precision on 2020-2022 rows",
        "seed": SEED,
        "features": ",".join(FEATURES),
        "withholding_fill": WITHHOLDING_FILL,
        "split_train": "tax_year 2020-2022, closed results",
        "split_judge": "tax_year 2023, closed results",
        "measure": "accuracy vs majority baseline; confusion counts at capacity flags",
        "closed_version": CLOSED_VERSION,
        "new_version": NEW_VERSION,
        "sklearn_version": sklearn.__version__,
    })
    mlflow.log_metrics({
        "baseline_accuracy": BASELINE_ACCURACY,
        "cv_average_precision": float(best["cv_average_precision"]),
        "accuracy_at_0_5": accuracy_score(y_holdout, (tree_holdout_score >= 0.5).astype(int)),
        "roc_auc": roc_auc_score(y_holdout, tree_holdout_score),
        "average_precision": average_precision_score(y_holdout, tree_holdout_score),
        "distinct_holdout_scores": len(np.unique(tree_holdout_score)),
    })

TREE_RUN_ID = tree_run.info.run_id
print("Tree settings:", TREE_SETTINGS, "| run:", TREE_RUN_ID)

# COMMAND ----------

# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd


def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# Your work here.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------

# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

# Your work here.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.

# COMMAND ----------

# Your work here.