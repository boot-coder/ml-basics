# Machine Learning Basics

A practical, interview-ready path from first principles to building, evaluating, and explaining machine-learning systems. The goal is not just to memorize algorithms: learn to choose the right approach, validate it honestly, reason about failure, and communicate trade-offs.

> **Learning rule:** For every method, be able to explain (1) the problem it solves, (2) its assumptions, (3) how it learns, (4) how it is evaluated, and (5) when it fails.

## How to use this repository

Follow the modules in order. Each module should eventually have concise notes, runnable examples, exercises, and interview questions. Keep diagrams and figures in `assets/`; link them from the relevant lesson.

Start with the [00 — Learning Map](00-learning-map/README.md) for the course flow, study loop, and progress checkpoints.

### Suggested repository structure

```text
ml-basics/
├── Readme.md
├── assets/
│   ├── diagrams/
│   └── images/
├── 00-learning-map/
│   └── README.md
├── 01-foundations/
│   └── README.md
├── 02-data-and-problem-framing/
├── 03-supervised-learning/
├── 04-model-evaluation/
├── 05-feature-engineering/
├── 06-unsupervised-learning/
├── 07-neural-network-basics/
├── 08-experimentation-and-interpretability/
├── 09-ml-in-production/
├── 10-responsible-ml/
├── 11-projects/
└── 12-interview-practice/
```

The folders above are the planned content map; add a lesson file when you begin that topic. Prefer small, reproducible notebooks and keep datasets or large generated artifacts out of version control.

## The learning flow

```mermaid
flowchart TD
    A[Frame the real-world problem] --> B[Inspect and understand the data]
    B --> C[Create a simple baseline]
    C --> D[Split data correctly]
    D --> E[Build a preprocessing and model pipeline]
    E --> F[Evaluate with a metric tied to the goal]
    F --> G{Is the result reliable and useful?}
    G -- No: diagnose --> H[Check leakage, data quality, bias, variance, and slices]
    H --> I[Improve data, features, objective, or model]
    I --> E
    G -- Yes --> J[Explain trade-offs and limitations]
    J --> K[Deploy, monitor, and revisit]
```

The model is only one part of the system. Good problem framing, a trustworthy evaluation, and a plan for what happens after deployment matter just as much.

## Roadmap

| Stage | Module | You should be able to… |
|---|---|---|
| 0 | Learning map and setup | Reproduce an experiment and explain the end-to-end workflow. |
| 1 | [Math, statistics, and Python foundations](01-foundations/README.md) | Reason about vectors, probability, distributions, and uncertainty. |
| 2 | Data and problem framing | Turn a vague goal into a target, prediction unit, and validation strategy. |
| 3 | Supervised learning | Train and explain regression, classification, and tree-based models. |
| 4 | Model evaluation | Choose metrics, validation schemes, thresholds, and error analyses correctly. |
| 5 | Feature engineering and preprocessing | Build leakage-safe pipelines for real-world data. |
| 6 | Unsupervised learning | Use clustering and dimensionality reduction with appropriate caveats. |
| 7 | Neural-network basics | Explain the learning loop, gradients, regularization, and when deep learning helps. |
| 8 | Experimentation and interpretability | Compare models fairly and communicate what a model can and cannot tell us. |
| 9 | ML in production | Describe deployment, monitoring, drift, and retraining considerations. |
| 10 | Responsible ML | Identify privacy, fairness, safety, and governance concerns. |
| 11 | Projects | Demonstrate the full workflow on realistic problems. |
| 12 | Interview practice | Solve conceptual, metric-selection, debugging, and system-design questions. |

## Module details

### 0. Learning map and setup

- Set up Python, notebooks, Git, and a reproducible environment.
- Learn the basic roles of NumPy, pandas, Matplotlib/Seaborn, and scikit-learn.
- Use random seeds where appropriate; record data sources, assumptions, and experiment settings.
- Start with a baseline before trying a complex model.

**Checkpoint:** Explain the difference between training a model and building a useful ML solution.

### 1. [Math, statistics, and Python foundations](01-foundations/README.md)

- **Linear algebra:** scalars, vectors, matrices, dot products, norms, matrix multiplication, dimensions.
- **Calculus:** derivatives, partial derivatives, gradients, chain rule, and the intuition behind gradient descent.
- **Probability:** conditional probability, Bayes' rule, independence, expectation, variance, common distributions.
- **Statistics:** sampling, estimators, confidence intervals, hypothesis tests, correlation versus causation.
- **Python/data work:** arrays versus tables, indexing, missing values, joins, grouping, visualization.

**Critical thinking:** A statistically significant result is not automatically practically important. Ask how the sample was collected, what uncertainty remains, and whether the effect matters for the decision.

### 2. Data and problem framing

- Define the user or business decision the prediction will support.
- Specify the **unit of prediction**, target, prediction time, available features, and action taken on the output.
- Identify whether the task is regression, classification, ranking, clustering, forecasting, or something else.
- Audit data types, missingness, duplicates, outliers, label quality, sampling, and class balance.
- Decide what data would genuinely be available at prediction time.

**Interview-ready framing:** State the objective, baseline, split strategy, primary metric, operational constraints, and the cost of each error before naming an algorithm.

### 3. Supervised learning

#### Regression

- Linear regression, regularization (Ridge and Lasso), polynomial features.
- Losses: squared error, absolute error, and robust alternatives.
- Residuals, feature scales, collinearity, extrapolation, and uncertainty caveats.

#### Classification

- Logistic regression, decision trees, random forests, and gradient-boosted trees.
- Scores versus probabilities versus final class decisions.
- Decision thresholds, class weights, and the consequences of false positives and false negatives.

#### Core concepts

- Parameters versus hyperparameters; loss versus metric.
- Generalization, underfitting, overfitting, bias-variance trade-off.
- Regularization, model capacity, and learning curves.
- Why fitting the training data well does not prove that the model will work on new data.

**Checkpoint:** Compare a linear model and a tree model on the same task. Explain their assumptions, strengths, and likely failure modes.

### 4. Model evaluation and validation

- Train/validation/test splits and cross-validation.
- Random, stratified, grouped, and time-based splits; choose based on how future examples arise.
- Regression metrics: MAE, MSE/RMSE, and \(R^2\), including their limitations.
- Classification metrics: confusion matrix, precision, recall, F1, specificity, ROC-AUC, PR-AUC, log loss.
- Calibration, threshold selection, confidence intervals, and metric uncertainty.
- Error analysis by meaningful cohorts and operating conditions.

**Tricky cases to master**

- Accuracy can look excellent when the positive class is rare.
- ROC-AUC can obscure poor precision when positives are very rare; inspect the precision-recall trade-off.
- AUC evaluates ranking across thresholds; it does not select the operating threshold.
- \(R^2\) can be negative on held-out data and does not mean “percent accurate.”
- A random split is misleading when records share people, devices, locations, or time dependencies.
- Repeatedly tuning against a validation set can overfit the validation set; keep the test set for final evaluation.

### 5. Feature engineering and preprocessing

- Imputation, scaling, one-hot encoding, ordinal encoding, and handling unknown categories.
- Text/date feature basics, transformations, interactions, and domain-derived features.
- Feature selection and dimensionality; avoid assuming that more features always help.
- Use a single preprocessing/model pipeline and fit learned transformations on training data only.
- Handle class imbalance with sensible metrics and training-only methods; do not casually resample before splitting.

**Leakage test:** For each feature, ask: “Would this value be known, in this form, at the exact moment the prediction is made?” If not, it may leak the answer or future information.

### 6. Unsupervised learning

- Clustering: k-means, hierarchical clustering, and density-based approaches.
- Dimensionality reduction: PCA and visualization-oriented methods such as t-SNE/UMAP.
- Scaling, distance metrics, cluster stability, and choosing the number of clusters.
- Anomaly detection and the difference between “unusual” and “wrong.”

**Critical thinking:** Clusters are not automatically real-world categories. Validate stability and usefulness, and do not infer causal or semantic meaning from a plot alone.

### 7. Neural-network basics

- Neurons, layers, activations, logits, and output layers for regression/classification.
- Forward pass, loss, backpropagation, gradient descent, and mini-batches.
- Learning rate, initialization, batch size, epochs, and training/validation curves.
- Regularization: weight decay, dropout, and early stopping.
- When a neural network is appropriate versus a simpler model or a tree-based method.

**Checkpoint:** Explain why a model can have low training loss but poor validation performance, and give more than one remedy.

### 8. Experimentation and interpretability

- Establish a baseline; change one meaningful factor at a time.
- Keep data splits, metrics, and comparison conditions consistent.
- Track configurations, results, random seeds, and failed experiments.
- Global versus local explanations; permutation importance and SHAP-style explanations.
- Correlated features can make importance hard to interpret; predictive importance is not causality.
- Communicate limitations, uncertainty, and performance across subgroups.

### 9. ML in production

- Batch versus online predictions; latency, throughput, cost, and reliability.
- Training-serving skew, feature availability, data validation, and model/version management.
- Monitor input quality, missingness, prediction behavior, delayed labels, and business outcomes.
- Data drift versus concept drift; drift signals do not alone prove performance has degraded.
- Retraining triggers, rollback plans, human review, and post-deployment evaluation.

**System-design prompt:** Sketch how you would serve a model, detect a broken input pipeline, and roll back a harmful release.

### 10. Responsible ML

- Privacy, consent, data minimization, security, and retention.
- Fairness: define the affected groups and the harm before choosing a fairness metric.
- Subgroup evaluation, accessibility, human oversight, and contestability.
- Document intended use, known limitations, and conditions where the model should not be used.
- Consider whether ML is necessary; a transparent rule or improved data collection may be safer and more effective.

### 11. Projects

Build projects that demonstrate reasoning, not just model fitting. For each one, include:

1. Problem statement and who uses the result.
2. Data provenance, target definition, and prediction-time assumptions.
3. Exploratory analysis and data-quality findings.
4. A simple baseline and a justified evaluation split.
5. Leakage-safe preprocessing and at least one model comparison.
6. Metric choice, error analysis, limitations, and next steps.
7. A short README, reproducible run instructions, and diagrams where useful.

**Suggested progression**

- Tabular regression with a clear baseline and residual analysis.
- Imbalanced classification where threshold choice depends on error costs.
- Grouped or time-based prediction where a random split would leak information.
- Unsupervised analysis that tests whether discovered groups are stable and actionable.
- End-to-end capstone: frame, train, evaluate, explain, and propose monitoring for a real use case.

### 12. Interview practice

Practice answering out loud in this order: **clarify → state assumptions → propose a baseline → choose validation and metric → compare options → inspect errors → discuss risks and trade-offs.**

#### Conceptual questions

- What is the difference between a parameter and a hyperparameter?
- Explain bias versus variance without relying only on definitions.
- Why does regularization help, and when might it hurt?
- What assumptions does linear regression make? Which assumptions are about unbiased estimation, and which affect inference?
- What does a predicted probability mean, and how would you check calibration?

#### Tricky reasoning questions

- A model has 99% accuracy. What do you need to know before deciding it is good?
- Your validation score is much higher than your test score. Give plausible causes and a diagnostic order.
- A feature is highly predictive. How would you rule out leakage, proxy effects, and unstable correlation?
- The metric improved, but users complain. What could be wrong with the metric, threshold, data, or deployment?
- Your new model beats the baseline by a tiny amount. How do you decide if the gain is real and worth the added complexity?
- Can a model have high ROC-AUC but poor precision at the chosen threshold? Explain.
- Why can adding more data make a metric worse?
- When is a random train/test split the wrong choice?

#### Answering well

- Make assumptions explicit; ask for missing context rather than inventing it.
- Distinguish what is measured from what is desired.
- Explain at least one alternative and why you would or would not choose it.
- Name a failure mode and how you would detect it.
- Avoid claiming causality from predictive performance or feature importance.

## A repeatable lesson format

Use this outline for each future lesson:

1. **Problem and intuition** — what question does this method answer?
2. **Key idea and minimal math** — what is optimized or computed?
3. **Assumptions** — when are its conclusions meaningful?
4. **Small worked example** — calculate or visualize one case by hand.
5. **Code and experiment** — compare against a baseline on a suitable split.
6. **Evaluation and failure modes** — what can go wrong, and how would we notice?
7. **Interview questions** — include one direct question and one tricky scenario.
8. **Summary and practice** — explain it from memory, then solve a new problem.

## Visuals to add as the course grows

- `assets/diagrams/ml-lifecycle.png` — the end-to-end workflow and feedback loop.
- `assets/diagrams/data-splitting.png` — random, grouped, and time-based split examples.
- `assets/diagrams/bias-variance.png` — underfitting, generalization, and overfitting.
- `assets/diagrams/confusion-matrix.png` — classification outcomes and error costs.
- `assets/diagrams/neural-network-learning.png` — forward pass, loss, and gradient update.

Use Mermaid for diagrams that benefit from version control and quick edits; use image files for hand-drawn or detailed visuals. Give every visual a descriptive title and alt text.

## Completion checklist

- [ ] I can frame a prediction problem without starting from an algorithm.
- [ ] I can build a baseline and explain why it is appropriate.
- [ ] I can choose a split that matches the real prediction setting.
- [ ] I can choose and interpret a metric based on the cost of errors.
- [ ] I can identify leakage and explain how a pipeline prevents it.
- [ ] I can compare a simple model with a more complex one fairly.
- [ ] I can diagnose errors, uncertainty, subgroup behavior, and drift.
- [ ] I can explain limitations and trade-offs clearly in an interview.
- [ ] I can reproduce and communicate an end-to-end project.
