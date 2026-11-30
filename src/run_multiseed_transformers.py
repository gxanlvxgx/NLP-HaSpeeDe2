"""Multi-seed robustness evaluation on the fixed HaSpeeDe-2 validation set.

Reuse verified completed runs; execute missing single-task or multi-task runs
sequentially in separate processes. Never train on the official test splits.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

RESULTS_DIR = Path('results/metrics')
PREDICTIONS_DIR = Path('results/predictions')
CHECKPOINTS_DIR = Path('checkpoints')
PROCESSED_DIR = Path('data/processed')
SEEDS = [42, 123, 999]
MODELS = [
    'Musixmatch/umberto-commoncrawl-cased-v1',
    'dbmdz/bert-base-italian-xxl-cased',
    'dbmdz/bert-base-italian-xxl-uncased',
]
TASKS = ('hs', 'stereotype')
CONFIGS = [(m, 'st', False) for m in MODELS] + [
    (m, 'mtl', False) for m in MODELS
] + [(MODELS[0], 'mtl', True)]


def summarize_runs(runs: dict) -> dict:
    """Sample standard deviation (ddof=1); retain the original public API."""
    if len(runs) < 2:
        raise ValueError('At least two seed runs are required for sample SD.')

    def summarize(scores):
        return {
            'mean': float(np.mean(scores)), 'std': float(np.std(scores, ddof=1)),
            'min': float(np.min(scores)), 'max': float(np.max(scores)),
            'scores': [float(x) for x in scores],
        }

    return {
        'task_a_hs': summarize([r['hs']['macro_f1'] for r in runs.values()]),
        'task_b_st': summarize([r['stereotype']['macro_f1'] for r in runs.values()]),
        'combined': summarize([r['combined_macro_f1'] for r in runs.values()]),
    }


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def slug(model):
    return model.split('/')[-1]


def artifact(model, mode, pre, seed, task=None):
    if mode == 'st':
        return f'{slug(model)}_{task}_seed_{seed}'
    return f"multitask_{slug(model)}{'_preprocessed' if pre else ''}_seed_{seed}"


def validate_config(config, model, seed, train, val, hashes, mode, task=None):
    expected = {
        'model_name': model, 'seed': seed, 'learning_rate': 2e-5,
        'batch_size': 32, 'max_epochs': 4, 'max_length': 128,
        'weight_decay': 0.01, 'warmup_ratio': 0.1,
        'early_stopping_patience': 2,
        'train_samples': len(train), 'validation_samples': len(val),
    }
    if mode == 'st':
        expected['target_col'] = task
    else:
        expected.update({'train_sha256': hashes['train'], 'validation_sha256': hashes['val']})
    for key, value in expected.items():
        require(config.get(key) == value,
                f'Cached configuration mismatch: {key}: {config.get(key)!r} != {value!r}')


def validate_predictions(path, reports, val):
    require(path.is_file(), f'Missing prediction file: {path}')
    df = pd.read_csv(path, sep='\t', dtype={'id': str}, keep_default_na=False)
    require(len(df) == len(val), f'Wrong prediction count: {path}')
    require(df['id'].is_unique and val['id'].is_unique, f'Duplicate IDs: {path}')
    for col in ('id', 'text', 'hs', 'stereotype'):
        require(df[col].equals(val[col]), f'Validation {col} mismatch: {path}')
    for task, report in reports.items():
        pred = df[f'pred_{task}']
        require(pred.isin([0, 1]).all(), f'Invalid labels: {path}')
        f1 = f1_score(val[task], pred, labels=[0, 1], average='macro', zero_division=0)
        require(math.isclose(f1, report['macro_f1'], rel_tol=0, abs_tol=1e-8),
                f'Macro-F1 mismatch between TSV and JSON: {path} ({task})')


def cached_st(model, seed, task, train, val, hashes):
    # Original seed 42 runs use a both-task JSON. New runs use task-specific JSONs.
    paths = [RESULTS_DIR / f'{slug(model)}_seed_{seed}_{t}_val.json' for t in (task, 'both')]
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        return None
    report = read_json(path)[task]
    config = report['training_config']
    validate_config(config, model, seed, train, val, hashes, 'st', task)
    name = artifact(model, 'st', False, seed, task)
    checkpoint = CHECKPOINTS_DIR / name
    require(Path(config['saved_model_dir']) == checkpoint, f'Unexpected checkpoint: {path}')
    require((checkpoint / 'config.json').is_file() and any(
        (checkpoint / p).is_file() for p in ('model.safetensors', 'pytorch_model.bin')
    ), f'Missing saved ST model: {checkpoint}')
    require((checkpoint / 'tokenizer_config.json').is_file(), f'Missing tokenizer: {checkpoint}')
    validate_predictions(PREDICTIONS_DIR / f'{name}_val.tsv', {task: report}, val)
    return report


def cached_mtl(model, seed, pre, train, val, hashes):
    name = artifact(model, 'mtl', pre, seed)
    path = RESULTS_DIR / f'{name}_val.json'
    if not path.is_file():
        return None
    report = read_json(path)
    config = report['training_config']
    validate_config(config, model, seed, train, val, hashes, 'mtl')
    require(report['preprocessing'] == pre, f'Preprocessing mismatch: {path}')
    checkpoint = CHECKPOINTS_DIR / f'{name}_best.pt'
    require(Path(config['best_checkpoint']) == checkpoint and checkpoint.is_file(),
            f'Missing or unexpected MTL checkpoint: {checkpoint}')
    require((CHECKPOINTS_DIR / f'{name}_tokenizer' / 'tokenizer_config.json').is_file(),
            f'Missing MTL tokenizer: {name}')
    validate_predictions(PREDICTIONS_DIR / f'{name}_val.tsv',
                         {t: report[t] for t in TASKS}, val)
    mean = (report['hs']['macro_f1'] + report['stereotype']['macro_f1']) / 2
    require(math.isclose(mean, report['combined_macro_f1'], rel_tol=0, abs_tol=1e-8),
            f'Combined score mismatch: {path}')
    return report


def command(model, mode, pre, seed, task=None):
    script = 'train_transformer.py' if mode == 'st' else 'train_multitask.py'
    cmd = [sys.executable, '-u', str(Path(__file__).resolve().parent / script),
           '--model_name', model, '--seed', str(seed), '--epochs', '4',
           '--batch_size', '32', '--lr', '2e-5']
    if mode == 'st':
        cmd += ['--task', task]
    if pre:
        cmd += ['--preprocess']
    return cmd


def run_all(configs, dry_run=False):
    train_path = PROCESSED_DIR / 'train_split.tsv'
    val_path = PROCESSED_DIR / 'val_split.tsv'
    train = pd.read_csv(train_path, sep='\t', dtype={'id': str}, keep_default_na=False)
    val = pd.read_csv(val_path, sep='\t', dtype={'id': str}, keep_default_na=False)
    require((len(train), len(val)) == (5426, 1357), 'Unexpected split sizes: expected clean 5426/1357.')
    hashes = {'train': sha256(train_path), 'val': sha256(val_path)}
    # Inspect all caches before starting any expensive training.
    jobs = []
    for model, mode, pre in configs:
        for seed in SEEDS:
            for task in (TASKS if mode == 'st' else (None,)):
                cached = (cached_st(model, seed, task, train, val, hashes) if mode == 'st'
                          else cached_mtl(model, seed, pre, train, val, hashes))
                jobs.append((model, mode, pre, seed, task, cached))
    missing = sum(j[-1] is None for j in jobs)
    print(f'[*] Completed and validated: {len(jobs)-missing}/{len(jobs)} | Missing: {missing}', flush=True)
    if dry_run:
        for model, mode, pre, seed, task, cached in jobs:
            print(f"{'REUSE' if cached is not None else 'TRAIN':5} | {artifact(model, mode, pre, seed, task)}")
        return

    collected = {}
    for model, mode, pre, seed, task, cached in jobs:
        name = artifact(model, mode, pre, seed, task)
        if cached is None:
            print(f'\n[TRAIN] {name}', flush=True)
            subprocess.run(command(model, mode, pre, seed, task), check=True)
            cached = (cached_st(model, seed, task, train, val, hashes) if mode == 'st'
                      else cached_mtl(model, seed, pre, train, val, hashes))
            require(cached is not None, f'Training did not produce metrics: {name}')
        else:
            print(f'[REUSE] {name}', flush=True)
        key = (model, mode, pre)
        run = collected.setdefault(key, {}).setdefault(f'seed_{seed}', {})
        if mode == 'st':
            run[task] = cached
        else:
            run.update(cached)

    require(sha256(train_path) == hashes['train'] and sha256(val_path) == hashes['val'],
            'Dataset changed during evaluation.')
    report = {'split': 'validation', 'seeds': SEEDS, 'dataset_sha256': hashes,
              'std_ddof': 1, 'configurations': {}}
    print('\nFINAL MULTI-SEED VALIDATION REPORT (mean +/- sample SD)')
    for (model, mode, pre), runs in collected.items():
        require(len(runs) == len(SEEDS), 'Missing seed results.')
        for run in runs.values():
            if mode == 'st':
                run['combined_macro_f1'] = (run['hs']['macro_f1'] + run['stereotype']['macro_f1']) / 2
        name = f"{slug(model)}_{mode}{'_preprocessed' if pre else ''}"
        summary = {'model': model, 'mode': mode, 'preprocessing': pre, 'seeds': SEEDS,
                   'runs': runs, **summarize_runs(runs)}
        report['configurations'][name] = summary
        write_json(RESULTS_DIR / f'multiseed_{name}_summary.json', summary)
        a, b = summary['task_a_hs'], summary['task_b_st']
        print(f"{name:55} HS {a['mean']:.4f} +/- {a['std']:.4f} | ST {b['mean']:.4f} +/- {b['std']:.4f}")
    out = RESULTS_DIR / 'multiseed_transformers_summary.json'
    if len(configs) != len(CONFIGS):
        out = RESULTS_DIR / 'multiseed_transformers_subset_summary.json'
    write_json(out, report)
    print(f'[+] Summary saved to {out}')


def run_transformer_multiseed(model_name=MODELS[0]):
    """Backward-compatible entry point: run the original raw MTL experiment."""
    run_all([(model_name, 'mtl', False)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true', help='Validate existing artifacts and list missing jobs without training.')
    parser.add_argument('--model', choices=MODELS, help='Optional restriction to one backbone.')
    args = parser.parse_args()
    configs = [c for c in CONFIGS if args.model is None or c[0] == args.model]
    run_all(configs, dry_run=args.dry_run)


if __name__ == '__main__':
    main()
