# Loan Approval Scoring with Machine Learning

An academic project in Python: a Random Forest that scores loan applications, explains individual decisions with SHAP, checks approval rates by age group and illustrates a simple expected-profit rule for choosing loans.

*MSc Business Mathematics (NKUA & AUEB), course: Machine Learning & AI in Economics and Entrepreneurship.*

> **Scope.** The target is the *approval decision* in a *synthetic* dataset, not observed default. The model output is therefore an approval score, not a probability of default (PD).

## Data

- [Financial Risk for Loan Approval](https://www.kaggle.com/datasets/lorenzozoppelletto/financial-risk-for-loan-approval) (Kaggle, synthetic): 20,000 applications
- Target: `LoanApproved` (about 3 rejections for every approval)
- `RiskScore` removed to limit data leakage, because it is itself a risk assessment of the application
- One-hot encoding (33 → 44 features), 80/20 train/test split

## Method

| Step | Technique |
|---|---|
| Class imbalance | `class_weight='balanced'` |
| Tuning | `GridSearchCV`, 5-fold cross-validation, macro-F1 (best: 200 trees, max depth 20) |
| Evaluation | Confusion matrix, precision/recall, ROC–AUC |
| Explainability | Feature importance and a SHAP waterfall for one rejected applicant |
| Fairness | Disparate Impact Ratio by age group |
| Loan selection | Expected profit per loan, ranked by return, under a budget cap |

## Results (hold-out test set, 4,000 applications)

| Metric | Value |
|---|---|
| ROC–AUC | 0.98 |
| Accuracy | 92.2% (always predicting "reject" would give 74.6%) |
| Recall on approved applications | 88% (79% before class weighting and tuning) |
| Precision on approved applications | 82% |

![Confusion matrix](images/confusion_matrix.png)

Class weighting trades precision for recall: the unweighted model had 79% recall and 89% precision at the same accuracy.

### Robustness checks

Output of `robustness_checks.py` on the same test set:

| Model | AUC | Brier score |
|---|---|---|
| **Logistic regression** | **0.995** | **0.025** |
| Random Forest (main model) | 0.979 | 0.058 |
| Random Forest, calibrated | 0.979 | 0.051 |
| Random Forest, no interest rates | 0.966 | 0.069 |
| Random Forest, no pricing variables | 0.965 | 0.072 |
| Logistic regression, no pricing variables | 0.974 | 0.054 |

- **The simpler model wins.** A plain logistic regression beats the tuned Random Forest and is easier to explain. On this data it would be my choice.
- **An AUC this high points to the data.** The approval decision looks close to a linear rule in the inputs, which is plausible for a synthetic dataset. Real lending data would not be this easy to separate.
- **Pricing variables are not the main reason.** Removing them lowers the AUC only slightly.

**Most important feature:** total debt-to-income ratio, followed by annual and monthly income.

### Why was this applicant rejected?

![SHAP waterfall](images/shap_rejected_applicant.png)

A high interest rate contributed most to the rejection, followed by the debt-to-income ratio. Income and a long credit history partly offset them. SHAP describes how the model reached its score. It does not show causes.

### Approval rates by age

| Group | Approval rate (model) |
|---|---|
| Age < 30 | 16.3% |
| Age ≥ 30 | 30.3% |
| **Disparate Impact Ratio** | **0.54** |

The ratio is well below the 0.80 rule of thumb, so the gap needs investigation. On its own it does not prove bias. The gap is already in the data (14.2% against 28.3%, ratio 0.50), so the model reproduces it and does not widen it.

### Expected-profit rule (illustration)

Out of 100 test applications, 15 had positive expected profit (€237,156 lent, €31,734 expected profit; `robustness_checks.py` skips the scaling step and gives €31,708). The €1,000,000 budget was never reached, so it did not affect the choice of loans. With calibrated probabilities the same 15 loans are chosen, but the expected profit becomes €45,162, so the euro figure depends heavily on calibration.

## Limitations

- **Not a PD model.** The approval probability stands in for the repayment probability.
- **Uncalibrated probabilities.** On average the main model predicts 29% approval against 25% actual, while its high scores are too cautious. The expected profit in euros is therefore not reliable.
- **Simplified profit.** One year of interest, LGD = 100%, no loan duration or amortization.
- **Synthetic data**, so the results show the method and not real performance.

## Next steps

- Repeat the exercise on data with observed defaults

## How to run

```bash
pip install -r requirements.txt
# download Loan.csv from Kaggle into this folder
python credit_risk_model.py
python robustness_checks.py
```

## Tools

Python · pandas · NumPy · scikit-learn · SHAP · matplotlib · seaborn
