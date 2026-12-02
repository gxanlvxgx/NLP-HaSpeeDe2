"""HaSpeeDe-2: held-out evaluation of the cleaned supervised experiments.

From repository root: python -u src/evaluate_heldout.py --dry-run
Then: python -u src/evaluate_heldout.py
No training, no LLM inference, no selection on test scores.
"""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from evaluate import compute_official_metrics
from run_multiseed_transformers import (
    CONFIGS, SEEDS, TASKS, artifact, slug, cached_st, cached_mtl,
    validate_predictions, summarize_runs, read_json, write_json, require,
)

DATA = Path('data/processed')
METRICS = Path('results/metrics')
PRED = Path('results/predictions')
CKPT = Path('checkpoints')
SPLITS = {'test_tw': 1263, 'test_news': 500}
COLUMNS = ['id', 'text', 'hs', 'stereotype']
PROTOCOL = 'haspeede2-supervised-heldout-v1'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def load_split(filename, size):
    df = pd.read_csv(DATA / filename, sep='\t', dtype={'id': str}, keep_default_na=False)
    require(set(COLUMNS).issubset(df.columns), f'Missing columns: {filename}')
    require(len(df) == size and df.id.is_unique and not df.id.eq('').any(),
            f'Wrong size or duplicate/empty IDs: {filename}')
    for t in TASKS:
        require(df[t].isin([0, 1]).all(), f'Invalid gold labels: {filename}/{t}')
    return df[COLUMNS].copy()


def preflight():
    train = load_split('train_split.tsv', 5426)
    val = load_split('val_split.tsv', 1357)
    tests = {s: load_split(s + '.tsv', n) for s, n in SPLITS.items()}
    frames = {'train': train, 'val': val, **tests}
    files = {'train': 'train_split.tsv', 'val': 'val_split.tsv',
             **{s: s + '.tsv' for s in SPLITS}}
    hashes = {k: sha(DATA / p) for k, p in files.items()}
    names = list(frames)
    for i, a in enumerate(names):
        for b in names[i+1:]:
            require(not (set(frames[a].id) & set(frames[b].id)), f'ID overlap: {a}/{b}')
            norm = lambda df: {' '.join(str(t).casefold().split()) for t in df.text}
            require(not (norm(frames[a]) & norm(frames[b])), f'Text overlap: {a}/{b}')
    for a in ('train', 'val'):
        require(len({' '.join(str(t).casefold().split()) for t in frames[a].text}) == len(frames[a]),
                f'Internal text overlap: {a}')
    saved = read_json(METRICS / 'multiseed_transformers_summary.json')
    require(saved['dataset_sha256'] == {k: hashes[k] for k in ('train', 'val')},
            'Train/validation files differ from the multi-seed experiment.')
    # The definitive LLM reports establish that all paradigms used the same split files.
    llm_names = ('qwen2.5:7b', 'qwen2.5:14b-instruct-q4_K_M',
                 'minerva:7b-q4_K_M-native', 'Almawave/Velvet:14b-q4_K_M')
    for split in ('val', *SPLITS):
        reports = list(METRICS.glob(f'llm_*_{split}_v3.json'))
        seen = set()
        for p in reports:
            r = read_json(p)
            c = r['config']
            require(c['protocol_version'] == 'haspeede2-icl-v3' and c['limit'] is None
                    and r['split'] == split and r['num_samples'] == len(frames[split])
                    and r['evaluated_count'] == len(frames[split])
                    and c['train_sha256'] == hashes['train'] and c['split_sha256'] == hashes[split],
                    f'LLM provenance mismatch: {p}')
            seen.add((r['model'], r['mode']))
        require(len(reports) == 12 and seen == {(m, mode) for m in llm_names
                for mode in ('zero_shot', 'few_shot', 'cot')}, f'Incomplete/duplicate LLM reports: {split}')
    svm = read_json(METRICS / 'baseline_svm_val.json')
    svm_reports = {t: svm[k]['metrics'] for t, k in zip(TASKS, ('task_a_hs', 'task_b_stereotype'))}
    validate_predictions(PRED / 'baseline_svm_val.tsv', svm_reports, val)
    for t in TASKS:
        require((CKPT / f'baseline_svm_{t}.joblib').is_file(), f'Missing SVM checkpoint: {t}')
    jobs = []
    for model, mode, pre in CONFIGS:
        for seed in SEEDS:
            for task in (TASKS if mode == 'st' else (None,)):
                report = (cached_st(model, seed, task, train, val, hashes) if mode == 'st'
                          else cached_mtl(model, seed, pre, train, val, hashes))
                name = artifact(model, mode, pre, seed, task)
                require(report is not None, f'Missing validation report: {name}')
                jobs.append((model, mode, pre, seed, task, name, report))
    require(len(jobs) == 30, 'Expected exactly 30 Transformer checkpoints.')
    print('[+] Preflight: clean split sizes, dataset hashes, 36 LLM reports, 30 Transformer checkpoints, SVM checkpoints and validation exports verified.', flush=True)
    return val, tests, hashes, svm, jobs


def check_replay(name, val, predictions):
    old = pd.read_csv(PRED / f'{name}_val.tsv', sep='\t', dtype={'id': str}, keep_default_na=False)
    require(old[COLUMNS].equals(val[COLUMNS]), f'Validation alignment mismatch: {name}')
    for task, pred in predictions.items():
        mismatch = int(np.count_nonzero(old[f'pred_{task}'].to_numpy() != np.asarray(pred)))
        require(mismatch == 0, f'Validation replay mismatch {name}/{task}: {mismatch}/{len(val)}. '
                'Check precision, tokenizer, checkpoint and library versions before held-out evaluation.')
    print(f'[+] Validation replay exact: {name}', flush=True)


def export(name, split, df, preds, metadata):
    out = df.copy()
    scores = {}
    for task, p in preds.items():
        p = np.asarray(p)
        require(p.shape == (len(df),) and np.isin(p, [0, 1]).all(), f'Invalid predictions: {name}/{task}')
        out[f'pred_{task}'] = p.astype(int)
        scores[task] = compute_official_metrics(df[task].to_numpy(), p, task_name=f'{name} - {split} - {task}')
    report = {'protocol_version': PROTOCOL, 'configuration': name, 'split': split,
              'num_samples': len(df), 'config': metadata, **scores}
    if len(scores) == 2:
        report['combined_macro_f1'] = float(np.mean([s['macro_f1'] for s in scores.values()]))
    mp = METRICS / f'{name}_{split}.json'
    pp = PRED / f'{name}_{split}.tsv'
    if mp.exists():
        old = read_json(mp)
        require(old.get('protocol_version') == PROTOCOL and old.get('config') == metadata,
                f'Existing result has different provenance: {mp}. Archive it before rerunning.')
    if pp.exists():
        old = pd.read_csv(pp, sep='\t', dtype={'id': str}, keep_default_na=False)
        require(old.equals(out), f'Existing prediction file differs: {pp}. Archive it before rerunning.')
    tmp = pp.with_suffix('.tsv.tmp')
    out.to_csv(tmp, sep='\t', index=False)
    tmp.replace(pp)
    write_json(mp, report)
    print(f'[+] {name} | {split} | ' + ' | '.join(f'{t} F1={s["macro_f1"]:.4f}' for t,s in scores.items()), flush=True)
    return report


def svm_predictors(svm):
    result = {}
    for task, key in zip(TASKS, ('task_a_hs', 'task_b_stereotype')):
        path = CKPT / f'baseline_svm_{task}.joblib'
        pipe = joblib.load(path)  # Only load locally created, trusted checkpoints.
        clf = pipe.steps[-1][1]
        require(float(clf.C) == float(svm[key]['best_c']), f'SVM C mismatch: {path}')
        result[task] = pipe
    return result


def load_transformer(job, device):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    from train_multitask import MultiTaskTransformer
    model_name, mode, pre, seed, task, name, report = job
    cfg = report['training_config']
    if mode == 'st':
        path = CKPT / name
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        net, info = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, output_loading_info=True)
        require(not info.get('missing_keys') and not info.get('mismatched_keys') and not info.get('error_msgs'),
                f'Incomplete ST checkpoint: {name}: {info}')
        weight = next(path / p for p in ('model.safetensors', 'pytorch_model.bin') if (path / p).is_file())
    else:
        tokenizer = AutoTokenizer.from_pretrained(CKPT / f'{name}_tokenizer', local_files_only=True)
        # Reuse the exact training architecture. Full state_dict overwrites all weights.
        net = MultiTaskTransformer(model_name, dropout_prob=cfg['dropout'])
        weight = CKPT / f'{name}_best.pt'
        net.load_state_dict(torch.load(weight, map_location='cpu', weights_only=True), strict=True)
    net.to(device).eval()
    return net, tokenizer, weight


def transformer_predict(net, tokenizer, job, df, device):
    import torch
    from preprocess import preprocess_tweet
    _, mode, pre, _, task, _, report = job
    cfg = report['training_config']
    texts = df.text.astype(str).tolist()
    if pre:
        texts = [preprocess_tweet(t) for t in texts]
    tasks = (task,) if mode == 'st' else TASKS
    pred = {t: [] for t in tasks}
    amp = bool(cfg['fp16']) and device.type == 'cuda'
    with torch.inference_mode():
        for start in range(0, len(df), cfg['batch_size']):
            batch = tokenizer(texts[start:start + cfg['batch_size']], padding='max_length',
                              truncation=True, max_length=cfg['max_length'], return_tensors='pt')
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast('cuda', enabled=amp):
                if mode == 'st':
                    logits = (net(**batch).logits,)
                else:
                    logits = net(batch['input_ids'], batch['attention_mask'], batch.get('token_type_ids'))
            for t, tensor in zip(tasks, logits):
                pred[t].extend(tensor.argmax(dim=1).cpu().tolist())
    return {t: np.asarray(p, dtype=int) for t,p in pred.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true', help='Check files and provenance; do not load models or infer.')
    args = parser.parse_args()
    val, tests, hashes, svm, jobs = preflight()
    if args.dry_run:
        for job in jobs:
            print('READY', job[5])
        print('[+] READY: 30 Transformer runs + 1 dual-task SVM run; 62 output pairs across two test splits.')
        return
    import torch
    from importlib.metadata import version
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    versions = {k: version(k) for k in ('torch', 'transformers', 'scikit-learn', 'joblib', 'pandas')}
    METRICS.mkdir(parents=True, exist_ok=True)
    PRED.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    collected = {s: {} for s in tests}
    base = {'dataset_sha256': hashes, 'versions': versions, 'script_sha256': sha(__file__)}
    # SVM: use saved fitted pipelines, never fit on test or train again.
    pipes = svm_predictors(svm)
    predict_svm = lambda df: {t: p.predict(df.text.astype(str).to_numpy()) for t,p in pipes.items()}
    check_replay('baseline_svm', val, predict_svm(val))
    meta = {**base, 'model': 'TF-IDF + LinearSVC', 'mode': 'svm', 'seed': 42,
            'checkpoint_sha256': {t: sha(CKPT / f'baseline_svm_{t}.joblib') for t in TASKS}}
    for s, df in tests.items():
        collected[s]['baseline_svm'] = export('baseline_svm', s, df, predict_svm(df), meta)
    # All pre-selected seeds, same validation precision and tokenization.
    for job in jobs:
        model, mode, pre, seed, task, name, report = job
        print(f'\n[*] Loading {name} on {device}', flush=True)
        net, tok, weight = load_transformer(job, device)
        check_replay(name, val, transformer_predict(net, tok, job, val, device))
        meta = {**base, 'model': model, 'mode': mode, 'preprocessing': pre, 'seed': seed,
                'task': task, 'checkpoint': str(weight), 'checkpoint_sha256': sha(weight),
                'training_config': report['training_config'], 'device': str(device)}
        for s, df in tests.items():
            collected[s][name] = export(name, s, df, transformer_predict(net, tok, job, df, device), meta)
        del net, tok
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    summary = {'protocol_version': PROTOCOL, 'dataset_sha256': hashes, 'seeds': SEEDS,
               'std_ddof': 1, 'splits': {}}
    for s, reports in collected.items():
        require(len(reports) == 31, f'Incomplete results: {s}')
        groups = {}
        print(f'\n=== {s}: mean +/- sample SD across seeds ===')
        for model, mode, pre in CONFIGS:
            runs = {}
            for seed in SEEDS:
                if mode == 'st':
                    r = {t: reports[artifact(model, mode, pre, seed, t)][t] for t in TASKS}
                else:
                    r = {t: reports[artifact(model, mode, pre, seed)][t] for t in TASKS}
                r['combined_macro_f1'] = float(np.mean([r[t]['macro_f1'] for t in TASKS]))
                runs[f'seed_{seed}'] = r
            name = f"{slug(model)}_{mode}{'_preprocessed' if pre else ''}"
            stats = summarize_runs(runs)
            groups[name] = {'model': model, 'mode': mode, 'preprocessing': pre, 'runs': runs, **stats}
            a,b = stats['task_a_hs'], stats['task_b_st']
            print(f'{name:55} HS {a["mean"]:.4f} +/- {a["std"]:.4f} | ST {b["mean"]:.4f} +/- {b["std"]:.4f}')
        summary['splits'][s] = {'num_samples': len(tests[s]), 'svm': reports['baseline_svm'], 'configurations': groups}
    for key, filename in {'train':'train_split.tsv','val':'val_split.tsv',**{s:s+'.tsv' for s in SPLITS}}.items():
        require(sha(DATA / filename) == hashes[key], f'Dataset changed during execution: {key}')
    write_json(METRICS / 'supervised_heldout_multiseed_summary.json', summary)
    print(f'\n[+] COMPLETE: 62 prediction TSVs and 62 metric JSONs. Elapsed {time.perf_counter()-start:.1f}s.')


if __name__ == '__main__':
    main()
