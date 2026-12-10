"""Exploratory paired bootstrap for the direct UmBERTo MTL preprocessing ablation.

Uses the original bootstrap ID alignment and seed protocol. This is separate
from the original 24 McNemar/Holm tests; intervals are not multiplicity adjusted.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from paired_bootstrap import (ITERATIONS, RANDOM_SEED, MODELS, SPLITS, TASKS,
                              _read_frame, _binary_values, _load_model_predictions)

ROOT = Path(__file__).resolve().parents[1]


def macro_f1_samples(gold, predictions, indices):
    """Macro-F1 over the two fixed labels, averaged across fitted seeds."""
    y = gold[indices]
    scores = []
    for pred in predictions:
        p = pred[indices]
        tp = ((y == 1) & (p == 1)).sum(axis=1)
        tn = ((y == 0) & (p == 0)).sum(axis=1)
        errors = (y != p).sum(axis=1)
        def safe_ratio(n, d):
            return np.divide(n, d, out=np.zeros_like(n, dtype=float), where=d != 0)
        scores.append((safe_ratio(2*tp, 2*tp+errors) + safe_ratio(2*tn, 2*tn+errors))/2)
    return np.mean(scores, axis=0)


def run(predictions_dir, output_dir):
    rng = np.random.default_rng(RANDOM_SEED)
    rows = []
    for split in SPLITS:
        for task in TASKS:
            path = predictions_dir / MODELS['svm'].filename(split, task)
            reference = _read_frame(path)
            if reference['id'].isna().any() or reference['id'].duplicated().any():
                raise ValueError(f'Invalid reference IDs: {path}')
            ids = reference['id'].tolist()
            gold = _binary_values(reference[task], str(path))
            raw, prep = [_load_model_predictions(predictions_dir, MODELS[key], split, task, ids, gold)
                         for key in ('umberto_mtl', 'umberto_mtl_preprocessed')]
            sample = rng.integers(0, len(gold), size=(ITERATIONS, len(gold)), dtype=np.int64)
            original = np.arange(len(gold))[None, :]
            raw_f1 = macro_f1_samples(gold, raw, original)[0]
            prep_f1 = macro_f1_samples(gold, prep, original)[0]
            differences = macro_f1_samples(gold, prep, sample) - macro_f1_samples(gold, raw, sample)
            lo, hi = np.quantile(differences, [.025, .975])
            rows.append(dict(split=split, task=task, raw_macro_f1=raw_f1, preprocessed_macro_f1=prep_f1,
                             delta_prep_minus_raw=prep_f1-raw_f1, bootstrap_mean_delta=differences.mean(),
                             ci95_lower=lo, ci95_upper=hi, n_samples=len(gold), iterations=ITERATIONS,
                             bootstrap_seed=RANDOM_SEED, ci_adjusted=False))
    frame = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / 'preprocessing_bootstrap.csv'
    frame.to_csv(path, index=False)
    print(frame.to_string(index=False))
    print(f'[+] {path}')
    return frame


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions-dir', type=Path, default=ROOT/'results'/'predictions')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'results'/'tables')
    args = parser.parse_args()
    run(args.predictions_dir, args.output_dir)
