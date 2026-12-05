# 00 — Learning Map

Welcome! This module explains how to work through the repository, what to learn and in what order, and how to tell whether you can apply each idea—not just recognize its name.

## What you will be able to do

By the end of this roadmap, you should be able to take a machine-learning problem from an unclear request to a reasoned solution:

- Translate a real need into a prediction or analysis task.
- Understand the data, its limits, and when each feature is available.
- Establish a simple baseline before choosing a complex model.
- Select a validation strategy and metric that reflect the real use case.
- Build a reproducible, leakage-safe experiment.
- Diagnose errors and explain uncertainty, trade-offs, and limitations.
- Describe what it would take to deploy and monitor the solution responsibly.

## The course at a glance

```mermaid
flowchart LR
    A[00 Learning map] --> B[01 Foundations]
    B --> C[02 Problem framing and data]
    C --> D[03 Supervised learning]
    D --> E[04 Evaluation]
    E --> F[05 Features and preprocessing]
    F --> G[06 Unsupervised learning]
    G --> H[07 Neural-network basics]
    H --> I[08 Experiments and interpretability]
    I --> J[09 Production]
    J --> K[10 Responsible ML]
    K --> L[11 Projects]
    L --> M[12 Interview practice]
    E -. revisit while experimenting .-> D
    L -. identify gaps and revisit .-> B
```

The sequence builds from foundations toward complete projects. In practice, learning is iterative: projects may send you back to review a metric, a data split, or a modeling assumption.

| Stage | Focus | Main question |
|---|---|---|
| 00 | Learning map | How will I learn and demonstrate understanding? |
| 01 | Foundations | What math, statistics, and coding ideas support ML? |
| 02 | Problem framing and data | What are we predicting, for whom, and with what information? |
| 03 | Supervised learning | How can labeled examples support predictions? |
| 04 | Evaluation | How do we know whether a model generalizes and is useful? |
| 05 | Features and preprocessing | How do we make raw data usable without leaking information? |
| 06 | Unsupervised learning | What structure can we explore without known labels? |
| 07 | Neural-network basics | How do layered models learn useful representations? |
| 08 | Experiments and interpretability | How do we compare results and explain model behavior? |
| 09 | Production | How does a model remain dependable after release? |
| 10 | Responsible ML | Who could be affected, and what safeguards are needed? |
| 11 | Projects | Can I apply the whole workflow to realistic problems? |
| 12 | Interview practice | Can I reason clearly under new constraints? |

## The learning loop

Use the same loop for each new topic. Do not move on just because the notebook ran; move on when you can explain the result and its limitations.

```mermaid
flowchart TD
    A[Preview the question] --> B[Learn the intuition]
    B --> C[Work a small example by hand]
    C --> D[Implement and run an experiment]
    D --> E[Check assumptions and evaluation]
    E --> F[Explain a failure case]
    F --> G[Answer an interview question from memory]
    G --> H{Can I explain and apply it?}
    H -- Not yet --> B
    H -- Yes --> I[Record a concise summary]
    I --> J[Apply it in a project]
```

For every algorithm or technique, answer these five prompts:

1. **Purpose:** What problem does it address, and what would be a reasonable baseline?
2. **Mechanism:** What does it learn or compute?
3. **Assumptions:** What conditions make the result useful or interpretable?
4. **Evaluation:** What split and metric fit the actual prediction setting?
5. **Failure:** How can it fail, how would you detect that, and what alternative might help?

## How to study each module

1. Read the lesson and write down unfamiliar terms as questions.
2. Draw the idea in your own words. A rough diagram is better than copying one you cannot explain.
3. Work through a tiny example by hand before relying on a library.
4. Run the code and inspect inputs, outputs, metrics, and errors.
5. Change one assumption or setting and predict what will happen before rerunning it.
6. Explain the concept aloud without notes, including at least one limitation.
7. Complete the checkpoint and add a short note about what still feels uncertain.

### A flexible weekly rhythm

Adapt this to your schedule; consistency and retrieval practice matter more than a fixed number of hours.

- **Learn:** Read one topic and write a short intuition-first summary.
- **Practice:** Solve a small exercise or implement the idea on a toy dataset.
- **Challenge:** Change the data or constraints and explain how the solution should change.
- **Review:** Revisit earlier notes without looking, then correct gaps.
- **Communicate:** Give a short interview-style explanation and answer one follow-up.

## Prerequisites and setup

You do not need advanced mathematics to begin. Be ready to practice:

- Basic Python: variables, functions, lists/dictionaries, imports, and reading errors.
- Basic data work: tables, columns, filtering, missing values, and simple plots.
- Basic algebra: equations, averages, percentages, and reading graphs.

When a topic needs more math, learn that math alongside it. Keep examples small and reproducible. Record the data source, target definition, split method, metric, and important assumptions for each experiment.

Suggested tools used across the course:

- Python and Jupyter notebooks.
- NumPy and pandas for numerical and tabular data.
- Matplotlib or Seaborn for visual inspection.
- scikit-learn for standard preprocessing, models, and evaluation.
- Git for tracking code and notes.

## Checkpoints: evidence of understanding

Use these as gates, not exams. If you cannot do one yet, revisit the relevant lesson and try a different example.

### Checkpoint A — Foundations

- Explain what a feature, target, example, parameter, and loss are.
- Distinguish a sample statistic from a population quantity.
- Explain why correlation alone does not establish causation.

### Checkpoint B — Framing and data

- State the prediction unit, target, prediction time, and intended action.
- Identify which features would not be available at prediction time.
- Propose a simple non-ML or simple-model baseline.

### Checkpoint C — Modeling and evaluation

- Choose a split that matches how future data will arrive.
- Pick a metric and explain which errors it values or hides.
- Compare training and validation results and describe plausible causes of a gap.

### Checkpoint D — End-to-end reasoning

- Build a preprocessing/model pipeline without fitting transformations on held-out data.
- Diagnose a poor result using data checks, baselines, slices, and error analysis.
- Explain whether added model complexity earns its cost.

### Checkpoint E — Interview and deployment

- Give a concise answer, state assumptions, and handle a changed constraint.
- Describe monitoring signals, a rollback plan, and a limitation of the system.
- Explain who could be harmed by a mistake and what review or safeguards are appropriate.

## Interview practice method

For open-ended questions, use this structure:

1. **Clarify:** What decision is being made, and what constraints matter?
2. **Assume explicitly:** State reasonable assumptions and invite correction.
3. **Start simple:** Offer a baseline and explain why it is informative.
4. **Validate honestly:** Describe the split, metric, and leakage risks.
5. **Compare:** Explain a more complex alternative and its trade-offs.
6. **Diagnose:** Name likely failure modes and how you would investigate them.
7. **Operationalize:** Mention user impact, monitoring, and fallback behavior when relevant.

Good interview practice is not about guessing the interviewer’s preferred algorithm. It is about showing that your choices follow from the problem and that you know what evidence could change your mind.

## Diagrams and visual notes

Keep visuals close to the lesson they explain. Suggested conventions:

- Use `assets/diagrams/` for reusable course-wide diagrams and `assets/images/` for other figures.
- Prefer Mermaid for small editable flows; use image files for detailed or hand-drawn visuals.
- Give each diagram a descriptive title and alt text.
- Annotate axes, units, classes, and train/validation/test portions where applicable.
- In your own notes, write one sentence describing the takeaway and one sentence describing what the figure does **not** prove.

Useful first drawings:

- The ML lifecycle, including the feedback loop after deployment.
- Examples of random, grouped, and time-based data splits.
- A confusion matrix with the real-world costs of each error.
- Training and validation curves showing underfitting and overfitting.

## Progress tracker

Mark a topic complete only when you can explain it, apply it, and identify a limitation.

- [ ] 00 — I can use this roadmap and describe the end-to-end learning loop.
- [ ] 01 — I can explain the essential math, statistics, and Python concepts in context.
- [ ] 02 — I can frame a task and audit the data before selecting a model.
- [ ] 03 — I can train and compare suitable supervised-learning baselines.
- [ ] 04 — I can choose a trustworthy validation strategy and metric.
- [ ] 05 — I can build leakage-safe preprocessing and feature workflows.
- [ ] 06 — I can explore structure without overstating what clusters mean.
- [ ] 07 — I can explain the neural-network learning loop and its trade-offs.
- [ ] 08 — I can compare experiments fairly and interpret model behavior carefully.
- [ ] 09 — I can outline deployment, monitoring, and rollback considerations.
- [ ] 10 — I can discuss affected users, risks, and safeguards.
- [ ] 11 — I have completed and documented an end-to-end project.
- [ ] 12 — I can answer unfamiliar interview scenarios with structured reasoning.

## Start here

1. Read the [main repository roadmap](../Readme.md).
2. Begin [01 — Foundations](../01-foundations/README.md) when its lesson is available.
3. Keep a learning log of questions, experiments, mistakes, and explanations you can now give.
4. Return to this map after each project and update your progress based on evidence.

Some lesson folders are planned and may not have content yet. Continue with the corresponding module in the main README until its dedicated lesson is added.
