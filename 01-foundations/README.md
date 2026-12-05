# 01 — Math, Statistics, and Python Foundations

This module builds the minimum useful foundation for understanding machine learning. The aim is not to memorize formulas in isolation: connect each idea to data, a model, and a decision.

## Outcomes

By the end, you should be able to:

- Read a dataset as examples, features, and (when available) targets.
- Track the dimensions of vectors, matrices, model parameters, and predictions.
- Explain the intuition behind a linear model and gradient descent.
- Use probability and statistics to describe uncertainty and variation.
- Write small NumPy calculations and inspect array shapes.
- Identify common reasoning mistakes such as confusing correlation with causation.

## Learning sequence

| Lesson | Topic | Practical question |
|---|---|---|
| 1 | ML data and notation | What exactly are the inputs and expected outputs? |
| 2 | Vectors and matrices | How does a model combine many features? |
| 3 | Derivatives and optimization | How can a model improve its parameters? |
| 4 | Probability | How do we reason about uncertain events? |
| 5 | Statistics and sampling | How much should we trust a result from observed data? |
| 6 | Python and NumPy essentials | How do we inspect and calculate with real data safely? |

These lessons are connected. Return to earlier sections when an example exposes a gap.

## Lesson 1 — Data, features, targets, and model notation

Imagine predicting the sale price of a home from its size and age.

| Size (square meters) | Age (years) | Sale price |
|---:|---:|---:|
| 80 | 20 | 300 |
| 120 | 10 | 450 |
| 100 | 5 | 420 |

- Each **row** is an example (one home).
- The **features** are the input measurements: size and age.
- The **target** is the quantity we want to predict: sale price.
- A **model** maps the features to a prediction.

For example, a linear model might be written as:

\[
\hat{y} = w_1 x_1 + w_2 x_2 + b
\]

Here \(x_1\) and \(x_2\) are the home's features, \(w_1\) and \(w_2\) are learned weights, \(b\) is a learned bias, and \(\hat{y}\) is the predicted price. The model's prediction is not necessarily the true value \(y\).

For \(n\) examples and \(d\) features, we commonly write:

- \(X \in \mathbb{R}^{n \times d}\): the feature matrix.
- \(y \in \mathbb{R}^{n}\): the observed target values.
- \(\hat{y} \in \mathbb{R}^{n}\): the model's predictions for those examples.

```text
                  d features
              ┌────────────────┐
n examples    │                │  X: (n, d)
              │                │
              └────────────────┘
                      │ model
                      ▼
             y-hat: (n,) predictions
```

### Training and prediction are different moments

During **training**, the model uses examples with known targets to choose parameters that reduce a training objective. At **prediction time**, it receives features for examples whose target is not yet known.

Ask of every feature: **Would this value be available, in this form, at the moment we need the prediction?** A feature created after the outcome is known may make training scores look impressive while being unusable in practice.

### Checkpoint

For a model that predicts whether a customer will cancel a subscription:

1. What is one row?
2. What is the target?
3. Give two possible features.
4. Name one feature that could accidentally reveal the answer.

**Answer check:** A row represents a customer at a defined prediction time; the target might be cancellation within the next 30 days. Current plan and tenure could be features. A cancellation-confirmation timestamp or a post-cancellation support code would leak future information.

## Lesson 2 — Vectors, matrices, and dimensions

A vector is an ordered list of numbers. A feature row can be represented as a vector:

\[
x = [80,\ 20]
\]

The weights form another vector. A dot product multiplies corresponding entries and adds the results:

\[
[80,\ 20] \cdot [3,\ -2] = 80(3) + 20(-2) = 200
\]

Including a bias gives a prediction of \(200 + b\). This is the basic computation behind a linear model.

For many rows at once, arrange features into a matrix and compute:

\[
\hat{y} = Xw + b
\]

If \(X\) has shape \((n,d)\), then \(w\) must have shape \((d,)\), and \(\hat{y}\) has shape \((n,)\). The inner dimensions must match.

```text
X (n, d)  ×  w (d,)  →  predictions (n,)
       shared dimension d
```

### Why dimensions matter

- A shape mismatch often means the data is oriented differently than expected.
- A transpose changes rows into columns; do not transpose just to silence an error.
- A one-dimensional array `(n,)` differs from a column matrix `(n, 1)` in some operations.
- If a feature's values are thousands of times larger than another's, scale may affect optimization and some models.

### Small NumPy example

```python
import numpy as np

# Three examples, two features per example.
X = np.array([
    [80.0, 20.0],
    [120.0, 10.0],
    [100.0, 5.0],
])
weights = np.array([3.0, -2.0])
bias = 10.0

predictions = X @ weights + bias
print(X.shape)           # (3, 2)
print(weights.shape)     # (2,)
print(predictions.shape) # (3,)
print(predictions)       # [210. 350. 300.]
```

The values are made up to illustrate the calculation, not to represent a useful home-price model.

### Checkpoint

If \(X\) has shape `(500, 12)`, how many examples and features are represented? What shape should a single linear-model weight vector have? What shape should its predictions have?

**Answer check:** 500 examples, 12 features, weights `(12,)`, predictions `(500,)` (assuming one scalar target per example).

## Lesson 3 — Derivatives, loss, and gradient descent

A model needs a way to measure how wrong its predictions are. A **loss function** assigns a number to the mismatch between predictions and observed targets. For one example, squared error is:

\[
L(\hat{y}, y) = (\hat{y} - y)^2
\]

Training adjusts model parameters to reduce the average loss on training examples. A derivative describes how a small change in a parameter changes the loss. A gradient collects these derivatives for all parameters.

Gradient descent updates parameters in the direction that locally reduces loss:

\[
\theta_{\text{new}} = \theta_{\text{old}} - \eta \nabla_\theta L
\]

- \(\theta\) represents model parameters.
- \(\nabla_\theta L\) is the gradient of the loss with respect to those parameters.
- \(\eta\) is the learning rate, the step size.

```mermaid
flowchart LR
    A[Choose initial parameters] --> B[Make predictions]
    B --> C[Calculate loss]
    C --> D[Calculate gradient]
    D --> E[Update parameters]
    E --> B
```

### Learning-rate intuition

- Too small: learning may be very slow.
- Too large: updates may overshoot, oscillate, or make loss worse.
- A decreasing loss is useful evidence, but it does not prove that the model generalizes to new data.

### Tiny worked example

Suppose \(L(w) = (w - 3)^2\). Its derivative is \(2(w - 3)\). Start at \(w=0\) with learning rate \(\eta=0.1\):

\[
w_{\text{new}} = 0 - 0.1 \cdot 2(0-3) = 0.6
\]

The update moves \(w\) toward 3, the value where this simple loss is minimized. Real models can have many parameters, and their loss surfaces can be more complicated.

### Checkpoint

If training loss is still decreasing but validation loss starts increasing, what might be happening?

**Answer check:** The model may be overfitting the training data. Consider whether the split is trustworthy, inspect learning curves and data leakage, and then evaluate remedies such as regularization, simpler models, or more representative training data.

## Lesson 4 — Probability

Probability gives a language for uncertainty. A probability is between 0 and 1, but its interpretation depends on the event and the assumptions used.

- **Conditional probability:** \(P(A \mid B)\) is the probability of event \(A\) given that \(B\) occurred.
- **Independence:** \(A\) and \(B\) are independent when learning \(B\) does not change the probability of \(A\).
- **Bayes' rule:**

\[
P(A \mid B) = \frac{P(B \mid A)P(A)}{P(B)}
\]

Bayes' rule is important when evidence updates a prior belief. It also explains why a seemingly accurate test can still produce many false alarms when the event being detected is rare.

### Rare-event example

Suppose 1% of a population has a condition. A test detects 90% of true cases and has a 5% false-positive rate. Out of 10,000 people:

- About 100 have the condition; the test catches about 90.
- About 9,900 do not; 5% of them gives about 495 false positives.
- Of roughly 585 positive results, only about 90 are true positives.

So the probability of having the condition given a positive result is about \(90/585 \approx 15\%\), not 90%. The 90% figure was sensitivity \(P(\text{positive} \mid \text{condition})\), not \(P(\text{condition} \mid \text{positive})\).

This same base-rate issue appears in fraud detection, medical screening, moderation, and other imbalanced classification tasks.

### Checkpoint

Why is \(P(A \mid B)\) generally different from \(P(B \mid A)\)?

**Answer check:** They condition on different events and have different denominators. Bayes' rule relates them; neither can be substituted for the other without considering base rates.

## Lesson 5 — Statistics, sampling, and uncertainty

Statistics describes data and helps us reason from observed samples to a broader population.

- **Population:** the full group or process we care about.
- **Sample:** the observed subset.
- **Mean:** arithmetic average; sensitive to extreme values.
- **Median:** middle value; often more robust to extreme values.
- **Variance / standard deviation:** measures of spread around the mean.
- **Estimator:** a rule for estimating a population quantity from sample data.

Two samples from the same population can give different results. A single score is not the whole story; consider sample size, how the data was collected, variability, and uncertainty.

### Correlation is not causation

Correlation describes an association between variables. It does not by itself establish that changing one variable would cause a change in the other. Possible explanations include:

- The apparent cause and outcome move together by coincidence.
- A third variable affects both.
- The direction of influence is reversed.
- Selection or measurement processes create the association.

Predictive models can use stable associations without proving causal relationships. If the question is “what will happen?”, prediction may be appropriate. If the question is “what would happen if we intervene?”, causal reasoning and a suitable study design are needed.

### Statistical versus practical importance

A small effect can be statistically detectable with a very large sample and still be too small to matter in practice. Conversely, an important effect may be uncertain when the sample is small. Always ask:

1. How large is the effect in meaningful units?
2. How uncertain is the estimate?
3. Is the sample representative of the people or conditions we care about?
4. Would acting on this result improve the real decision?

### Checkpoint

A model performs well on a large random sample of rows but poorly on a new hospital. What might a random row split have failed to test?

**Answer check:** It may have placed records from the same hospitals, patients, devices, or time periods in both train and test. The evaluation may measure interpolation within familiar groups rather than generalization to a new hospital. Use a split that reflects the intended deployment setting.

## Lesson 6 — Python and NumPy essentials

For ML work, become comfortable inspecting data before transforming it:

- Check row and column counts, names, data types, and example values.
- Check missing values, duplicates, ranges, and unexpected categories.
- Verify array shapes before matrix calculations.
- Keep transformations reproducible and apply learned transformations using training data only.

```python
import numpy as np

values = np.array([2.0, 4.0, 6.0])
print(values.mean())  # 4.0
print(values.std())   # population standard deviation for this array

matrix = np.array([
    [1.0, 10.0],
    [2.0, 20.0],
    [3.0, 30.0],
])
print(matrix.shape)       # (3, 2)
print(matrix.mean(axis=0))  # [ 2. 20.] — mean per feature/column
print(matrix.mean(axis=1))  # [ 5.5 11.  16.5] — mean per example/row
```

Be explicit about the axis: `axis=0` reduces rows and gives a result per column; `axis=1` reduces columns and gives a result per row. Verify this with a tiny array rather than relying on memorized wording.

## Common traps

- **Mixing up features and target:** State what is known at prediction time and what is being predicted.
- **Ignoring shape:** Print `.shape` before debugging matrix operations.
- **Assuming probability is accuracy:** A predicted probability is a score with a meaning that should be checked, including calibration where relevant.
- **Confusing conditional probabilities:** \(P(A \mid B)\) is not \(P(B \mid A)\).
- **Treating a sample as the population:** Ask how data was sampled and what groups or time periods are absent.
- **Claiming causality from correlation:** Predictive association alone is not intervention evidence.
- **Trusting a training score:** Training performance measures fit to observed examples, not future performance.
- **Equating statistical significance with usefulness:** Consider effect size, uncertainty, costs, and context.

## Interview practice

Try answering before reading the answer checks above:

1. What is the difference between a feature and a target?
2. Why does the shape of the feature matrix matter?
3. What does gradient descent do, and how can the learning rate cause trouble?
4. A screening test is 95% accurate. Why is that not enough information to interpret a positive result?
5. Does a strongly predictive feature prove that intervening on it will change the outcome?
6. Why can a random split overestimate performance when data contains repeated people or time periods?

For each answer, include an example, a limitation, and what additional information you would ask for.

## Practice exercises

### Exercise 1 — Shapes

A dataset contains 2,000 examples and 8 numeric features. Write the expected shapes for `X`, a single-target `y`, linear-model weights, and predictions.

**Check:** `X` is `(2000, 8)`, `y` is `(2000,)`, weights are `(8,)`, and predictions are `(2000,)`.

### Exercise 2 — Base rates

Create your own 2x2 count example for a rare event. Calculate the positive predictive value (true positives divided by all positive predictions). Then change only the event prevalence and see how the predictive value changes.

### Exercise 3 — Prediction-time audit

Choose a prediction problem. List five candidate features and the time each becomes available. Flag any feature that would not be available at prediction time.

### Exercise 4 — Explain a model update

Using \(L(w)=(w-3)^2\), start at \(w=0\). Calculate one gradient-descent update with learning rate 0.1. Repeat once and check whether the loss decreased.

## Completion checklist

- [ ] I can identify examples, features, targets, parameters, predictions, and loss.
- [ ] I can reason about matrix dimensions and verify array shapes.
- [ ] I can explain a gradient update without treating it as a magic formula.
- [ ] I can distinguish conditional probability from its reverse and account for base rates.
- [ ] I can describe sampling uncertainty and why representativeness matters.
- [ ] I do not treat correlation, statistical significance, or a training score as proof of practical success.
- [ ] I can complete the exercises and explain my reasoning aloud.

## Next module

Continue to [02 — Data and Problem Framing](../02-data-and-problem-framing/README.md) when that lesson is available. The next step is to define the prediction task and data contract before selecting an algorithm.
