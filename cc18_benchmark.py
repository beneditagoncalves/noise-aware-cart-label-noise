
"""Reproducible, controlled-noise benchmark for a selected subset of OpenML-CC18.

Run from the same directory as cart_noise.py and cart_variant.py:
  python3 cc18_benchmark.py --preset quick
  python3 cc18_benchmark.py --preset full
  python3 cc18_benchmark.py --preset pilot  # offline code validation (NOT CC18)

Requires numpy, pandas, scikit-learn, matplotlib. OpenML downloads use
sklearn.datasets.fetch_openml (no extra 'openml' pip package needed).

Study 99 contains 72 tasks. The CC18 datasets below were selected *a priori*:
small/medium, multiclass (K>=3), and primarily numeric, making them suitable
for numeric-split CART and the controlled small-sample question. Full benchmark
coverage is NOT claimed. This study uses new stratified splits instead of the
official CC18 task splits, so that injected label noise and training size can
be controlled; this change must be documented and approved by the teachers.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml, load_iris, load_wine, load_digits
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from cart_noise import inject_symmetric_noise
from cart_variant import NoiseAwareCART

# Verified members of OpenML-CC18 (study 99); identifiers refer to DATASET IDs,
# not task IDs. These data are not yet shipped locally; fetch_openml caches them.
CC18_DATASETS = {
    'balance-scale': 11,       # 625 rows, 3 classes, ordinal numeric predictors
    'vehicle': 54,             # 846 rows, 4 classes
    'vowel': 307,              # 990 rows, 11 classes
    'mfeat-morphological': 18, # 2,000 rows, 10 classes
    'segment': 40984,          # 2,310 rows, 7 classes
    'mfeat-fourier': 14,       # 2,000 rows, 10 classes
}
QUICK_NAMES = list(CC18_DATASETS)[:4]
FULL_NAMES = list(CC18_DATASETS)
GRID = [(1, None), (5, None), (15, None), (1, 6), (5, 6), (15, 6)]
METHODS = ('cart_standard', 'cart_tuned', 'cart_custom_tuned',
           'smooth_no_eta_tuned', 'smooth_oracle_eta_tuned')


def load_dataset(name: str, pilot=False):
    local_encoded = False
    if pilot:
        bunch = {'iris': load_iris, 'wine': load_wine,
                 'digits': load_digits}[name](as_frame=True)
        X, y = bunch.data.copy(), pd.Series(bunch.target)
        data_id = -1
    else:
        data_id = CC18_DATASETS[name]
        local_csv = Path(__file__).resolve().parent / 'data' / f'{name}.csv'
        if local_csv.exists():
            cached = pd.read_csv(local_csv)
            if '__target_cc18__' not in cached.columns:
                raise ValueError(f'Offline dataset {local_csv} has no target column')
            y = cached.pop('__target_cc18__')
            X = cached
            local_encoded = True
        else:
            ds = fetch_openml(data_id=data_id, as_frame=True, cache=True)
            X, y = ds.data.copy(), pd.Series(ds.target)
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    y = pd.Series(y).reset_index(drop=True)
    X = X.reset_index(drop=True)
    mask = y.notna()
    X, y = X.loc[mask].reset_index(drop=True), y.loc[mask].reset_index(drop=True)
    # Offline targets are already encoded as 0..K-1. Re-encoding them as
    # strings would permute multi-digit labels (e.g. class 10 in vowel).
    if local_encoded:
        y = pd.to_numeric(y, errors='raise').to_numpy()
        if not np.all(np.isfinite(y)) or not np.all(y == np.floor(y)):
            raise ValueError(f'{name}: non-integer offline labels')
        y = y.astype(int)
        if not np.array_equal(np.unique(y), np.arange(len(np.unique(y)))):
            raise ValueError(f'{name}: offline labels must be encoded as 0..K-1')
    else:
        y = LabelEncoder().fit_transform(y.astype(str))
    if len(np.unique(y)) < 3:
        raise ValueError(f'{name} has fewer than 3 classes; not in our scope')
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype(object).where(X[c].notna(), '__MISSING__').astype(str)
    return X, y, data_id


def prepare_matrices(train_x: pd.DataFrame, other_x: pd.DataFrame):
    """Train-only preprocessing: median imputation + categorical one-hot.

    Tree models do not require scaling. This transformation is fitted separately
    in every inner fold and again on the outer training subset (no leakage).
    """
    numeric_cols = list(train_x.select_dtypes(include=[np.number]).columns)
    cat_cols = [c for c in train_x.columns if c not in numeric_cols]
    transformers = []
    if numeric_cols:
        transformers.append(('numeric', SimpleImputer(strategy='median'), numeric_cols))
    if cat_cols:
        transformers.append(('categorical', OneHotEncoder(handle_unknown='ignore',
                                                          sparse_output=False), cat_cols))
    if not transformers:
        raise ValueError('Dataset has no predictive columns')
    ct = ColumnTransformer(transformers, remainder='drop', sparse_threshold=0)
    Xtr = np.asarray(ct.fit_transform(train_x), dtype=float)
    Xot = np.asarray(ct.transform(other_x), dtype=float)
    if not np.all(np.isfinite(Xtr)) or not np.all(np.isfinite(Xot)):
        raise ValueError('Preprocessing produced non-finite numeric values')
    return Xtr, Xot


def build_model(method: str, params: tuple[int, int | None], eta: float):
    leaf, depth = params
    if method in ('cart_standard', 'cart_tuned'):
        return DecisionTreeClassifier(min_samples_leaf=leaf,
                                      max_depth=depth, random_state=0)
    if method == 'cart_custom_tuned':
        return NoiseAwareCART(eta=0.0, prior_strength=0.0,
                              min_samples_leaf=leaf, max_depth=depth)
    if method == 'smooth_no_eta_tuned':
        return NoiseAwareCART(eta=0.0, min_samples_leaf=leaf, max_depth=depth)
    if method == 'smooth_oracle_eta_tuned':
        return NoiseAwareCART(eta=eta, min_samples_leaf=leaf, max_depth=depth)
    raise ValueError(f'Unknown method: {method}')


def choose_hyperparams(method: str, X: pd.DataFrame, y_noisy: np.ndarray,
                       eta: float, seed: int):
    """Use exactly the same grid and CV folds for every tuned method.

    Validation labels are the observed (corrupted) ones. At no point do we use
    clean holdout labels, original uncorrupted training labels, or test data.
    """
    min_count = int(np.bincount(y_noisy).min())
    if min_count < 3:
        raise ValueError(f'At least three examples per observed class required, got {min_count}')
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=444 + seed)
    folds = []
    for tr, va in cv.split(X, y_noisy):
        Xtr, Xva = prepare_matrices(X.iloc[tr], X.iloc[va])
        folds.append((Xtr, Xva, y_noisy[tr], y_noisy[va]))
    results = []
    for params in GRID:
        scores = []
        for Xtr, Xva, ytr, yva in folds:
            model = build_model(method, params, eta)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                model.fit(Xtr, ytr)
            scores.append(balanced_accuracy_score(yva, model.predict(Xva)))
        results.append((float(np.mean(scores)), params))
    # Explicit tie break: first candidate in GRID, a predeclared ordering.
    best_idx = int(np.argmax([r[0] for r in results]))
    return results[best_idx][1], results[best_idx][0]


def scenario(X: pd.DataFrame, y: np.ndarray, name: str, data_id: int,
             seed: int, eta: float, train_size: int, methods=None):
    Xouter, Xtest, youter, ytest = train_test_split(
        X, y, test_size=0.30, random_state=seed, stratify=y)
    if len(youter) < train_size:
        raise ValueError(f'{name}: train_size {train_size} > outer train size {len(youter)}')
    _, counts = np.unique(youter, return_counts=True)
    if counts.min() < 3:
        raise ValueError('Insufficient examples per class for 3-fold CV')
    # Fixed training size makes the small-sample regime comparable.
    Xtrain, _, ytrain, _ = train_test_split(
        Xouter, youter, train_size=train_size, random_state=10_000 + seed,
        stratify=youter)
    rng = np.random.default_rng(99_000 + seed * 100 + int(round(eta * 100)))
    noisy_y = inject_symmetric_noise(ytrain, eta, rng, K=len(np.unique(y)))
    if np.bincount(noisy_y, minlength=len(np.unique(y))).min() < 3:
        raise ValueError('Noise produced <3 samples in a class; cannot 3-fold stratify')

    outer_xtr, outer_xte = prepare_matrices(Xtrain, Xtest)
    res = []
    for method in (METHODS if methods is None else methods):
        t0 = time.perf_counter()
        if method == 'cart_standard':
            params, cv_score = (1, None), np.nan
        else:
            params, cv_score = choose_hyperparams(method, Xtrain, noisy_y, eta, seed)
        model = build_model(method, params, eta)
        model.fit(outer_xtr, noisy_y)
        pred = model.predict(outer_xte)
        elapsed = time.perf_counter() - t0
        depth = model.get_depth() if hasattr(model, 'get_depth') else model.depth_
        leaves = model.get_n_leaves() if hasattr(model, 'get_n_leaves') else model.n_leaves_
        res.append(dict(dataset=name, openml_data_id=data_id, n_rows=len(y),
                        n_features_input=X.shape[1], n_features_encoded=outer_xtr.shape[1],
                        n_classes=len(np.unique(y)), seed=seed, eta=eta,
                        n_train=train_size, n_test=len(ytest), method=method,
                        balanced_accuracy=balanced_accuracy_score(ytest, pred),
                        macro_f1=f1_score(ytest, pred, average='macro', zero_division=0),
                        n_leaves=int(leaves), depth=int(depth),
                        best_leaf=params[0], best_max_depth=params[1],
                        inner_cv_bal_acc=cv_score, seconds=elapsed,
                        flip_rate_observed=float(np.mean(noisy_y != ytrain))))
    return res


def save_results(rows: list[dict], folder: Path, label: str):
    folder.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(folder / f'{label}_results.csv', index=False)
    summ = df.groupby(['dataset', 'n_train', 'eta', 'method'], as_index=False).agg(
        balanced_accuracy_mean=('balanced_accuracy', 'mean'),
        balanced_accuracy_sd=('balanced_accuracy', 'std'),
        macro_f1_mean=('macro_f1', 'mean'),
        n_leaves_mean=('n_leaves', 'mean'),
        depth_mean=('depth', 'mean'),
        n_seeds=('seed', 'nunique'),
    )
    summ.to_csv(folder / f'{label}_summary.csv', index=False)
    comp = df.pivot_table(index=['dataset', 'seed', 'n_train', 'eta'],
                          columns='method', values='balanced_accuracy').reset_index()
    comp['oracle_minus_tuned_pp'] = 100 * (comp['smooth_oracle_eta_tuned'] - comp['cart_tuned'])
    comp['oracle_minus_blind_pp'] = 100 * (comp['smooth_oracle_eta_tuned'] - comp['smooth_no_eta_tuned'])
    comp['blind_minus_tuned_pp'] = 100 * (comp['smooth_no_eta_tuned'] - comp['cart_tuned'])
    if 'cart_custom_tuned' in comp.columns:
        comp['custom_minus_tuned_pp'] = 100 * (comp['cart_custom_tuned'] - comp['cart_tuned'])
        comp['smooth_minus_custom_pp'] = 100 * (comp['smooth_no_eta_tuned'] - comp['cart_custom_tuned'])
        comp['oracle_minus_custom_pp'] = 100 * (comp['smooth_oracle_eta_tuned'] - comp['cart_custom_tuned'])
    comp.to_csv(folder / f'{label}_paired_comparisons.csv', index=False)
    return df, summ, comp


def plot_results(summary: pd.DataFrame, folder: Path, label: str):
    # Each chart is a standalone figure. Plot only if at least one group exists.
    for train_size in sorted(summary.n_train.unique()):
        sub = summary[summary.n_train == train_size]
        fig, ax = plt.subplots(figsize=(8, 4.8))
        for method in METHODS:
            line = sub[sub.method == method].groupby('eta', as_index=False)['balanced_accuracy_mean'].mean()
            ax.plot(line.eta, line.balanced_accuracy_mean, marker='o', label=method)
        ax.set(xlabel='Injected symmetric label noise (eta)', ylabel='Mean balanced accuracy',
               title=f'{label.upper()} | n_train={train_size} | average across datasets')
        ax.legend(fontsize=8, loc='best')
        fig.tight_layout()
        fig.savefig(folder / f'{label}_accuracy_n{train_size}.png', dpi=180)
        plt.close(fig)


def run(preset: str, output_dir: Path):
    if preset == 'pilot':
        names, seeds, etas, sizes = ['iris', 'wine', 'digits'], [0], [0.0, 0.2], [75]
    elif preset == 'quick':
        names, seeds, etas, sizes = QUICK_NAMES, [0, 1], [0.0, 0.2, 0.3], [300]
    elif preset == 'full':
        names, seeds, etas, sizes = FULL_NAMES, [0, 1, 2], [0.0, 0.1, 0.2, 0.3], [150, 300]
    else:
        raise ValueError(preset)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = dict(preset=preset, datasets=names, seeds=seeds, noise_levels=etas,
                  train_sizes=sizes, grid=GRID, methods=list(METHODS), sklearn_version=sklearn.__version__,
                  numpy_version=np.__version__, pandas_version=pd.__version__,
                  python_version=platform.python_version(),
                  note='OpenML CC18 subset; fresh stratified splits; clean test; known eta is oracle only')
    (output_dir / f'{preset}_config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    output_file = output_dir / f'{preset}_results.csv'
    rows = (pd.read_csv(output_file).to_dict('records') if output_file.exists() else [])
    # Resume per method (not per scenario), so newly added models also run.
    completed = set()
    for row in rows:
        completed.add((row['dataset'], int(row['seed']), round(float(row['eta']), 5),
                       int(row['n_train']), str(row['method'])))
    failures = []
    for name in names:
        print(f'\nLoading {name}...', flush=True)
        try:
            X, y, data_id = load_dataset(name, pilot=(preset == 'pilot'))
            print(f'  n={len(y)}, p={X.shape[1]}, K={len(np.unique(y))}', flush=True)
        except Exception as e:
            message = f'COULD NOT LOAD {name}: {type(e).__name__}: {e}'
            print(message, flush=True)
            failures.append({'dataset': name, 'stage': 'load', 'error': message})
            continue
        for size in sizes:
            for seed in seeds:
                for eta in etas:
                    key = (name, seed, round(eta, 5), size)
                    missing = [method for method in METHODS if (*key, method) not in completed]
                    if not missing:
                        print(f'SKIP complete: {name} n={size} seed={seed} eta={eta}', flush=True)
                        continue
                    print(f'RUN: {name} n={size} seed={seed} eta={eta} methods={missing}', flush=True)
                    try:
                        new_rows = scenario(X, y, name, data_id, seed, eta, size,
                                            methods=missing)
                        rows.extend(new_rows)
                        # Save after each scenario to survive interruptions.
                        save_results(rows, output_dir, preset)
                        completed.update((*key, row['method']) for row in new_rows)
                        print('  ' + ' | '.join(f'{r["method"]}: {r["balanced_accuracy"]:.3f}'
                                               for r in new_rows), flush=True)
                    except Exception as e:
                        message = f'{type(e).__name__}: {e}'
                        failures.append({'dataset': name, 'n_train': size,
                                         'seed': seed, 'eta': eta, 'stage': 'experiment',
                                         'error': message})
                        print(f'  FAILED: {message}', flush=True)
    failures_path = output_dir / f'{preset}_failures.csv'
    if failures:
        pd.DataFrame(failures).to_csv(failures_path, index=False)
    elif failures_path.exists():
        failures_path.unlink()
    if not rows:
        print('No completed scenario. Check internet access to OpenML and error file.')
        return
    detail, summary, comparisons = save_results(rows, output_dir, preset)
    plot_results(summary, output_dir, preset)
    print('\n=== BALANCED ACCURACY BY DATASET / ETA ===')
    print(summary.pivot_table(index=['dataset', 'n_train', 'eta'],
                              columns='method', values='balanced_accuracy_mean').round(3).to_string())
    print('\n=== PAIRED EFFECTS IN PERCENTAGE POINTS (descriptive) ===')
    columns = ['oracle_minus_tuned_pp', 'oracle_minus_blind_pp', 'blind_minus_tuned_pp']
    columns += [c for c in ('custom_minus_tuned_pp', 'smooth_minus_custom_pp',
                            'oracle_minus_custom_pp') if c in comparisons.columns]
    print(comparisons.groupby(['n_train', 'eta'])[columns]
          .agg(['mean', 'std', 'count']).round(2).to_string())
    print(f'\nSaved {len(detail)} evaluations to {output_dir.resolve()}')
    expected = len(names) * len(seeds) * len(etas) * len(sizes) * len(METHODS)
    if len(detail) != expected:
        print(f'WARNING: expected {expected} evaluations, found {len(detail)}')
    if failures:
        print(f'WARNING: {len(failures)} failure(s) logged. Do not ignore exclusions.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preset', choices=['pilot', 'quick', 'full'], default='quick')
    parser.add_argument('--output-dir', type=Path, default=Path('results'))
    args = parser.parse_args()
    run(args.preset, args.output_dir)
