# Noise-Aware CART under Label Noise

## Project information

**Authors**
- Benedita Gonçalves (202205903)
- Diogo Ribeiro (202610155)

**Algorithm:** Classification and Regression Trees (CART), Gini impurity

**Research question:** Can a noise-informed CART split criterion improve clean-test generalization beyond a conventionally regularized CART when training labels are corrupted?

## Project overview

This project investigates the robustness of decision trees to symmetric label noise in small-sample multiclass classification.

Standard CART relies on observed class proportions when calculating Gini impurity and selecting splits. Incorrectly labelled observations may therefore lead to unreliable splits, particularly in small nodes, where individual observations have a greater influence on estimated class proportions.

Our hypothesis is that accounting for label noise and uncertainty in class proportion estimates during split selection can improve CART's predictive performance under label noise.

We propose an experimental CART variant that combines:

1. **Noise correction:** Estimation of the original class proportions using the known symmetric label-noise rate.
2. **Adaptive smoothing:** Adjustment of class proportion estimates towards a uniform distribution using a heuristic effective sample size, with stronger smoothing in small or noisy nodes.
3. **Modified Gini criterion:** Calculation of Gini impurity and gain using the adjusted class proportions.

Our proposed method, **Noise-Aware CART (Oracle CART)**, is compared against four other configurations:

- **Standard CART** — the default scikit-learn implementation.
- **Tuned CART** — conventionally regularized CART using cross-validation.
- **Custom CART** — our custom implementation without smoothing or noise correction.
- **Smoothed CART** — our custom implementation with smoothing but without noise correction.

Our primary comparison is between Oracle CART and Tuned CART, allowing us to assess whether the proposed modification improves predictive performance beyond conventional regularization.

The comparison between Custom CART and Smoothed CART allows us to isolate the contribution of smoothing.

The oracle variant assumes that the true injected noise rate is known. The proposed method is an experimental research heuristic without a theoretical guarantee of improvement.

## Project structure

- `CART_Label_Noise_CC18.ipynb` — Research notebook with theory, methodology, experiments, results, discussion, limitations, and references.
- `cart_noise.py` — Custom CART implementation and label-noise injection functions.
- `cart_variant.py` — Noise-aware CART implementation.
- `cc18_benchmark.py` — Experimental benchmark, hyperparameter tuning, evaluation, and result generation.
- `requirements.txt` — Python dependencies.
- `data/` — Local copies of the six selected datasets.
- `results/` — Benchmark outputs, summaries, comparisons, configuration, and plots.
- `slides.pdf` — Final project presentation.

## Experimental setup

The benchmark uses six datasets selected from OpenML-CC18 (study 99):

- balance-scale
- vehicle
- vowel
- mfeat-morphological
- segment
- mfeat-fourier

Experimental configuration:

- Stratified outer train/test split: 70% / 30%.
- Training sample sizes: 150 and 300 observations.
- Symmetric label-noise rates: 0%, 10%, 20%, and 30%.
- Three random seeds: 0, 1, and 2.
- Five classification models.
- Three-fold stratified cross-validation for tuned models.
- Primary evaluation metric: balanced accuracy.
- Secondary evaluation metric: macro-F1.
- Additional diagnostics: tree depth, number of leaves, and frequency of trees with fewer leaves than classes.

The complete experiment contains:

**6 datasets × 2 training sizes × 4 noise levels × 3 seeds × 5 models = 720 evaluations.**

Label noise is introduced only into the training labels. Test labels remain uncorrupted.

All methods receive the same training observations, corrupted labels, and test observations within each experimental scenario.

The benchmark uses controlled stratified splits rather than the official OpenML-CC18 task folds. Therefore, its results should not be interpreted as directly comparable to official CC18 benchmark scores.

## Evaluated models

| Model | Implementation identifier | Description |
|---|---|---|
| Standard CART | `cart_standard` | Default scikit-learn CART |
| Tuned CART | `cart_tuned` | Cross-validated scikit-learn CART |
| Custom CART | `cart_custom_tuned` | Tuned custom CART without smoothing or noise correction |
| Smoothed CART | `smooth_no_eta_tuned` | Tuned custom CART with smoothing but without noise correction |
| Oracle CART | `smooth_oracle_eta_tuned` | Tuned custom CART with adaptive smoothing and noise correction using the known noise rate |

### Hyperparameter tuning

All four tuned methods use the same hyperparameter search grid and stratified cross-validation procedure.

| Hyperparameter | Candidate values |
|---|---|
| `min_samples_leaf` | 1, 5, 15 |
| `max_depth` | 6, None (unlimited) |

Each method evaluates six hyperparameter combinations using three-fold stratified cross-validation.

Hyperparameters are selected independently for each method by maximizing mean validation balanced accuracy using the available training labels, which may contain noise.

Preprocessing is fitted within each training fold. The selected model is subsequently refitted on the full training subset and evaluated against the original held-out test labels.

## Installation

Python 3.10 or later is required.

Install the dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Run the commands from the project directory, with all source files available.

## Running the project

### Option 1 — Open the notebook

Open `CART_Label_Noise_CC18.ipynb` in Jupyter Notebook, JupyterLab or another compatible environment.

Use **Restart & Run All**.

When the following files are available in `results/`, the notebook loads the saved benchmark results without repeating all training experiments:

- `full_results.csv`
- `full_summary.csv`
- `full_paired_comparisons.csv`

The notebook validates the completeness of the benchmark by checking for 720 distinct evaluations across 144 experimental scenarios, with five models per scenario.

It also generates the additional analyses and displays the figures directly within the notebook.

If the detailed results CSV exists but the summary or paired comparison files are missing, run the benchmark command below to regenerate them.

### Option 2 — Run the complete benchmark

```bash
python3 cc18_benchmark.py --preset full --output-dir results
```

The benchmark writes its outputs to `results/`.

The script supports resuming interrupted executions and skips previously completed evaluations.

To rerun the entire benchmark from scratch, use a new output directory:

```bash
python3 cc18_benchmark.py --preset full --output-dir results_fresh
```

Update `OUTPUT_DIR` in the notebook accordingly.

Setting `RUN_BENCHMARK=True` alone may still result in previously completed evaluations being skipped.

### Other presets

```bash
python3 cc18_benchmark.py --preset pilot
python3 cc18_benchmark.py --preset quick
```

The `pilot` preset uses built-in scikit-learn datasets for code validation and is not part of the CC18 study.

The `quick` preset uses a smaller experimental configuration.

### Dataset availability

When the local `data/` directory contains the required CSV files, the benchmark loads them directly.

Otherwise, it attempts to download the datasets using `fetch_openml`, which requires internet access.

## Results

The complete benchmark generates:

- `results/full_results.csv`
- `results/full_summary.csv`
- `results/full_paired_comparisons.csv`
- `results/full_config.json`
- `results/full_accuracy_n150.png`
- `results/full_accuracy_n300.png`

The configuration file records the main experimental settings and library versions.

The notebook additionally generates and displays the following figures:

- `results/balanced_accuracy_n150.png`
- `results/balanced_accuracy_n300.png`
- `results/performance_vs_complexity.png`

### Balanced accuracy under label noise

#### Training sample size of 150 observations

![Balanced accuracy under label noise with 150 training observations](results/balanced_accuracy_n150.png)

#### Training sample size of 300 observations

![Balanced accuracy under label noise with 300 training observations](results/balanced_accuracy_n300.png)

### Predictive performance and tree complexity

![Predictive performance and tree complexity under label noise](results/performance_vs_complexity.png)

## Main findings

Predictive performance generally decreased with increasing label noise across all five models.

The following table summarises mean performance and tree complexity across the three nonzero noise levels (10%, 20%, and 30%), corresponding to 108 evaluations per model.

| Model | Balanced accuracy | Macro-F1 | Mean depth | Mean leaves |
|---|---:|---:|---:|---:|
| Standard CART | 53.68% | 53.58% | 12.48 | 83.38 |
| Tuned CART | 59.76% | 59.23% | 7.60 | 31.31 |
| Custom CART | 59.47% | 59.00% | 7.74 | 32.48 |
| Smoothed CART | 59.58% | 57.86% | 6.06 | 19.21 |
| Oracle CART | 56.90% | 53.34% | 5.20 | 13.69 |

### Effect of the proposed modification

Oracle CART achieved a mean balanced accuracy of 56.90%, compared with 59.76% for conventionally tuned CART, corresponding to a difference of -2.86 percentage points.

Despite having access to the true injected noise rate, the proposed method did not consistently improve predictive performance beyond conventional regularization.

### Effect of smoothing alone

Compared with Custom CART, Smoothed CART produced:

- A 0.11 percentage point increase in mean balanced accuracy.
- A 1.15 percentage point decrease in mean macro-F1.
- A 40.85% reduction in the mean number of leaves.
- A 21.77% reduction in mean tree depth.

Differences were calculated before rounding.

After averaging across random seeds, smoothing improved balanced accuracy in 19 of the 36 combinations of dataset, training sample size, and nonzero noise level.

These findings suggest that smoothing can substantially reduce tree complexity while maintaining similar mean balanced accuracy, although some deterioration in macro-F1 was observed.

### Potential over-regularization

An additional diagnostic examined how frequently the resulting trees contained fewer leaves than the number of classes.

Since each leaf predicts a single class, such trees cannot predict every class represented in the classification problem.

Across all four noise levels, including the noise-free condition, the following results were observed:

| Model | Trees with fewer leaves than classes | Percentage |
|---|---:|---:|
| Standard CART | 0/144 | 0.00% |
| Tuned CART | 1/144 | 0.69% |
| Custom CART | 1/144 | 0.69% |
| Smoothed CART | 12/144 | 8.33% |
| Oracle CART | 23/144 | 15.97% |

This behaviour was particularly frequent for Oracle CART and is consistent with excessive regularization, especially in small training samples with high label-noise rates.

The diagnostic provides a possible explanation for the observed performance deterioration. It does not establish a causal relationship.

## Conclusions

The experimental results did not support the hypothesis that combining noise correction and adaptive smoothing would consistently improve CART's predictive performance beyond conventional regularization under symmetric label noise.

However, smoothing alone substantially reduced tree complexity while maintaining similar mean balanced accuracy to the unsmoothed custom implementation.

These findings highlight a potential trade-off between predictive performance and model complexity and suggest that the strength of smoothing warrants further investigation.

## Limitations

- Only six selected CC18 datasets were evaluated.
- The original OpenML task folds were not used.
- Label noise is synthetic, homogeneous, and symmetric.
- The oracle method assumes the noise rate is known.
- The effective sample size formula is a heuristic.
- The oracle method changes both noise correction and smoothing strength, preventing their individual contributions from being fully isolated.
- Only three random seeds were evaluated.
- Comparisons are descriptive and do not establish statistical significance.

## Future work

Potential extensions include:

- Investigating alternative effective sample size formulations.
- Tuning the strength of smoothing.
- Evaluating noise correction and noise-dependent smoothing separately.
- Estimating the noise rate from training data.
- Evaluating additional datasets, training sample sizes, and noise mechanisms.

## Reproducibility

The final submission includes the source code, notebook, local datasets, and recorded results.

The benchmark changes a copy of the training labels in memory. The original data files remain unchanged.

The benchmark uses fixed random seeds and applies the same train/test splits and injected noise to all methods within each experimental scenario.

## References

The notebook contains the scientific references supporting the research motivation and methodological discussion.
