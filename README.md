# Noise-Aware CART under Label Noise

## Project information

**Authors**
- Benedita Gonçalves (202205903)
- Diogo Ribeiro (202610155)

**Algorithm:** Classification and Regression Trees (CART), Gini impurity

**Research question:** Can a noise-informed CART split criterion improve clean-test generalization beyond a conventionally regularized CART when training labels are corrupted?

## Project overview

This project investigates the robustness of decision trees to symmetric label noise in small-sample multiclass classification.

We propose an experimental CART variant that combines:

1. Correction of observed class proportions under symmetric label noise.
2. Sample-size-dependent smoothing using a heuristic effective sample size.
3. A modified Gini criterion for selecting splits.

The method is compared against standard CART, cross-validated CART, and two custom CART control configurations.

The oracle variant assumes that the true injected noise rate is known. The proposed method is a research heuristic, not a theoretically guaranteed improvement.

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
- Evaluation metrics: balanced accuracy and macro-F1.
- Additional diagnostics: tree depth and number of leaves.

The complete experiment contains:

6 datasets × 2 training sizes × 4 noise levels × 3 seeds × 5 models = 720 evaluations.

Label noise is introduced only into the training labels. Test labels remain uncorrupted.

The benchmark uses controlled stratified splits rather than the official OpenML-CC18 task folds. Therefore, its results should not be interpreted as directly comparable to official CC18 benchmark scores.

## Evaluated models

1. `cart_standard` — Standard scikit-learn CART.
2. `cart_tuned` — Cross-validated scikit-learn CART.
3. `cart_custom_tuned` — Custom CART without smoothing or noise correction.
4. `smooth_no_eta_tuned` — Custom CART with smoothing but no noise-rate correction.
5. `smooth_oracle_eta_tuned` — Custom CART with smoothing and the known injected noise rate.

All tuned methods use the same hyperparameter search grid and cross-validation procedure.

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

If `results/full_results.csv` already exists, the notebook loads the saved benchmark results without repeating all training experiments.

### Option 2 — Run the complete benchmark

```bash
python3 cc18_benchmark.py --preset full --output-dir results
```

The benchmark writes its outputs to `results/`.

If `results/full_results.csv` already contains completed evaluations, the script skips those evaluations. To rerun everything from scratch, first move the existing `results/` directory to a backup location, then run the command again.

The script supports resuming interrupted executions.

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

The notebook reads these outputs and presents the main experimental findings.

## Main findings

The proposed noise-aware method did not consistently outperform conventional cross-validated CART.

Smoothing alone produced only a small average change in balanced accuracy, while incorporating the true noise rate generally did not improve predictive performance.

The results varied across datasets, sample sizes, and noise levels.

These findings are discussed in detail in the notebook. The project does not claim statistical significance, universal superiority, or proven algorithmic novelty.

## Limitations

- Only six selected CC18 datasets were evaluated.
- The original OpenML task folds were not used.
- Label noise is synthetic, homogeneous, and symmetric.
- The oracle method assumes the noise rate is known.
- The effective sample size formula is a heuristic.
- Only three random seeds were evaluated.

## Reproducibility

The final submission includes the source code, notebook, local datasets, and recorded results.

No original training data are intentionally modified when injecting noise.

The benchmark uses fixed random seeds and applies the same train/test splits and injected noise to all methods within each experimental scenario.

## References

The notebook contains the scientific references supporting the research motivation and methodological discussion.
