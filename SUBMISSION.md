# Report to the Harbor examination group

Complete this file in Databricks, at the root of your public fork of the Harbor starter. Keep its README.md as the task's navigation page. Write for the group's
manager; name the notebook section or export that holds each number. To hand in, commit and
push this file, `notebook.py` and your exports in `outputs/` to your fork's `main`, then submit
your fork's base URL, `main` and the final commit SHA in Classroom
([START_HERE.md](START_HERE.md), step 4).

## The group's result

The exam_result label records the outcome of exam: whether there was a change to how much tax the taxpayer owed. We will only take a look at returns that completed examination and have a recorded exam_result, so we excluded rows where exam_result IS NULL since that means we don't know the outcome of the exam, so the model will not learn from this.

Across training (tax year 2020-2022) and testing data (tax year 2023), only about 10% of examined returns resulted in a change, so there is an imbalance in our data. A model could always guess "no change" and be right ~90.5% of the time. We therefore want to beat 90.5% accuracy or above.

| Split | change | no change | Rows |
| --- | --- | --- | --- |
| Train (tax year 2020-2022) | 192 | 1,808 | 2,000 |
| Holdout (tax year 2023) | 95 | 905 | 1,000 |

Baseline: majority class (`no change`) learned on the 2,000 closed 2020-2022 returns, measured on the 1,000 closed 2023 returns: accuracy 0.905. Source: notebook section 1 and the "Prepare train, holdout and score frames" cell.

## What the model learns from

Feature vs Not Feature Decisions (notebook section 2):

- return_id: Not a feature, since it is just an incremental ID for each return and does not give us information about what the taxpayer might owe
- tax_year: Not a feature. In real life, perhaps we can use it as a feature to correlate certain tax conditions and even fraud schemes with the times that they're popular, but in this scenario I think we should treat all returns (across different tax years) equally
- filer_zip: Not a feature. We cannot use filer's identifying information, such as where they live.
- wages_amt: A feature. How much a taxpayer earned in wages is known at time of filing and can be a strong indicator of whether they are likely to have a change in tax owed. One example is low-income taxpayers, who earn less than the standard deduction amount, and will owe no taxes so likely their case will not result in a change
- wages_prior_year_amt: A feature. Prior year's data can help identify taxpayers whose earnings jumped, and may now be subject to different tax rules, and therefore are lilely to result in a change to amount owed
- agi_amt: A feature. Similar to wages_amt, AGI is known at time of filing and will give a clearer picture of the taxpayer's financial situation and is likely to be correlated with exam outcomes. Combined with tax already paid, we can estimate if a specific taxpayer paid less tax than they were supposed to
- deduction_amt: A feature. This is known at time of filing and will help us see how much of taxpayer's income is not taxable to estimate whether they paid the tax they owe. Very high or very low deductions are also informative, likley pointing to situations that need a closer look
- total_tax_amt: A feature. This is key to determining whether the taxpayer is likely to owe more tax on top of what they paid, in proportion to their earnings
- withholding_amt: A feature. This is known at time of filing and gives more information about the taxpayer's financial situation and will likely be correlated with whether a return will result in a change after examination. This is the only field that has nulls. Generally, at least the federal tax is deducted from employee's paycheck throughout the year. From the rows that have null withoholding_amt, mosty of them have non-null wages, meaning they earned money by working and likely did have withholdings.
- prior_year_amended: A feature. This is an informative piece of data, since if a taxpayer's situation recently changed/they amended their return last year, it could be that this year will require another change as well.
- posted_adjustment_amt: Not a feature. This information is not available at time of filing, it is the numerical change resulting after exam, so using it as a feature would be "leaking" the result data ahead of time.
- synthetic_group: Not a feature. Due to rule 3.
- exam_result: Not a feature. This information is not available at time of filing, it is the outcome of the exam (change or no change)

Source and timing of each kept feature (notebook "Feature list" cell): wages_amt, agi_amt, deduction_amt, total_tax_amt, withholding_amt: Form 1040 body, when filed. wages_prior_year_amt: previous year's Form 1040 body, before this return is filed. prior_year_amended: the group's filing records, before this return is filed.

Left out: return_id, tax_year, filer_zip, posted_adjustment_amt, synthetic_group, exam_result.

Empty amounts: a `withholding_missing` flag (1 when withholding_amt is empty, else 0) is added, and the empty amount is filled with the 2020-2022 training median (5,810), so a missing amount and a true zero stay different. Source: "Prepare train, holdout and score frames" cell.

## Two candidates, from the record

Read back from MLflow in the "Compare the runs and export runs.csv" cell; full record in `outputs/runs.csv`.

| Run name | Run ID | Model type | Accuracy (2023, final flags) | Baseline | ROC AUC | Average precision |
| --- | --- | --- | --- | --- | --- | --- |
| candidate_logistic_regression | 3df11ab03485473ba731a8261e72fb6c | LogisticRegression | 0.911 | 0.905 | 0.815 | 0.413 |
| candidate_decision_tree | ccba1d19570e4e4183a14dfc42d96b9b | DecisionTreeClassifier (depth 6, leaf 20, chosen by 5-fold CV on 2020-2022) | 0.907 | 0.905 | 0.772 | 0.352 |

The logistic regression achieves a higher accuracy (0.911) vs decision tree (0.907) and the baseline (0.905). The area under the curve is higher (0.815 vs 0.772) as well as average precision (0.413 vs 0.352). Therefore, logistic regression will be chosen for this task.

## Which error costs more for this group, and the list

**A missed change (false negative) costs Harbor more than a no-change examination (false positive).** A return that would have changed and is never opened leaves the tax as filed, is counted as missed in the director's yearly report, and its size is unknown until someone examines it. A no-change examination has a bounded cost (about six examiner hours and letters the taxpayer answers), and it still gives examiners experience with different situations.

From the changed returns from 2020-2022, the median change is $290, average change is $900, but the highest change is $7,530 - this illustrates that most changes are small, but a few changes are large and we can't tell which one it is until someone examines the return.

For 2023, the last 10 slots catch 3 more changes, and cost 7 more no-change exams. Going off the median change, $290 * 3 = $870. Therefore, if it costs examiners less than $124 (870/7) to examine a case, then a missed change case outweighs the chance that a case will result in no change.

**Decision:** choose the candidate with fewer missed changes at capacity, and use the full capacity (4 returns per 100 scored) rather than a stricter cutoff, because every extra slot gives a chance to catch a change. On 2023, cutting the list from 40 to 30 would save 7 no-change exams but miss 3 more changes.

**Tie rule:** when returns share the score at the cut, the higher score goes first, then `return_id` ascending, so the list never exceeds capacity and a replay gives the same list. The group may instead have its manager choose among the tied returns; neither rule uses who the taxpayer is.

2023 holdout, final flags at capacity (40 of 1,000), from the "2023 flags, confusion counts and holdout export" cell and `outputs/holdout_predictions.csv`:

| Candidate | TP | FP | FN | TN | Precision | Recall |
| --- | --- | --- | --- | --- | --- | --- |
| candidate_logistic_regression | 23 | 17 | 72 | 888 | 0.575 | 0.242 |
| candidate_decision_tree | 21 | 19 | 74 | 886 | 0.525 | 0.221 |

Chosen: candidate_logistic_regression (run 3df11ab03485473ba731a8261e72fb6c), full capacity. Capacity thresholds: 0.3754 on the 2023 batch (40 of 1,000; 1 return at the cut score) and 0.3909 on the 2024 batch (20 of 500; 1 return at the cut score, so no tie needed breaking). The 2024 list holds 20 returns, in `outputs/new_returns_list.csv` (`selected = 1`).

### Checks from the submitted notebook

Produced by the "Score 2024 and write the group's list" cell; saved as `outputs/check_table.csv`.

| What | Learned on | Learned rows | Measured on | Batch size | Accuracy | Capacity | Capacity cutoff | Above cutoff | Equal to cutoff | Flagged |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Majority baseline | tax_year 2020-2022 | 2000 | tax_year 2023 | 1000 | 0.905 | | | | | |
| candidate_logistic_regression on 2023 holdout | | | | 1000 | 0.911 | 40 | 0.37535719648772664 | 39 | 1 | 40 |
| candidate_decision_tree on 2023 holdout | | | | 1000 | 0.907 | 40 | 0.5652173913043478 | 36 | 18 | 40 |
| candidate_logistic_regression on 2024 batch | | | | 500 | | 20 | 0.390861506842472 | 19 | 1 | 20 |

## Why a return is on the list

Top return: **HN-2024-0429** (change score 0.826), from the "Top 2024 return and its pushes" cell.

The features with the largest push (above 1.0) are wages_amt, agi_amt, and deduction_amt. This makes sense as in determining whether a person paid the right amount of tax due, we would need to know how much they earned and how much they are not paying taxes on due to deductions.
For this specific return, it looks like the deduction amount is significantly larger than the wages/agi amount.

This is just a risk indicator for the examiner to review, not a definitive sign that the return is wrong.

## Groups A and B

From the "Group A vs B selection rates on 2023" cell (chosen candidate's final flags on the 1,000 closed 2023 returns):

| Group | Selected / scored | Selection rate |
| --- | --- | --- |
| A | 28 / 663 | 4.22% |
| B | 12 / 337 | 3.56% |

It looks like for the selected 40 returns, 28 came from group A and 12 came from group B. This is a proportionate selection to group A and B's overall sizes - the selection rates are about the same: 4.2% for group A and 3.6% for group B. While there is some slight variation, overall the model selected about 4 returns per every 100 from both groups, with slightly more returns (4.22 - 3.56 = 0.66 percentage points higher) selected from group A.


## Two tasks: trained model or prompting

For each task: your choice, your reasons by the labelled data the group has, the cost (to build,
and to run) and the harm of a wrong answer, and who checks the output.

### The cover-sheet summary

Training a model would require past examples to learn from and measure against. Rather than having a language model generate summaries, I would come up with a standardized method to make summaries short, to the point, with minimal effort/personal interpretation required from the examiner. Something like: The return was selected because ___ (for examiner to fill out in a few words, like "deduction amount is too high"). The exam resulted in ____ (change/ no change). If change: ____ (for examiner to fill out, like "deductions were incorrectly applied"). Since the prompts have a clear structure to follow, they are less likely to result in wrong interpretations, and it is easy for the examiner to check them for accuracy.

### Letters about paying over time, sent to one of three teams

Since we have previous data from 6,000 past letters labeled, we can train a lightweight text classifier to route the letters to one of three teams. Having a 3-class text classifier is easy to maintain, retrain over time to keep performance consistent.

## Files and limits

- Report files: `outputs/runs.csv`, `outputs/holdout_predictions.csv`, `outputs/new_returns_list.csv`, `outputs/check_table.csv`. Practice file, not part of the report: `outputs/connection-practice.json`.
- Notebook source commit SHA: 58655e62c4fc3f2669956829d0ee48d93a716f73
- Chosen MLflow run ID: 3df11ab03485473ba731a8261e72fb6c (candidate_logistic_regression)
- Pinned inputs: `training.to6_challenge4_inputs.closed_returns` version 34; `training.to6_challenge4_inputs.new_returns` version 13.
- Versions: Python 3.12.3 (serverless), scikit-learn 1.7.2, shap 0.49.1, pandas 2.3.3, numpy 2.3.4, mlflow 3.12.0.
- Seeds and order: seed 42 for both models and the CV folds; input rows sorted by `return_id`. Tie rule: score descending, then `return_id` ascending.
- To regenerate: attach the notebook to serverless Python 3.12, run all cells top to bottom (the `%pip install shap==0.49.1` and restart cells first). It reads the pinned versions, logs two fresh runs to `/Users/<user>/week-04-challenge`, and rewrites the CSVs under `outputs/`.

