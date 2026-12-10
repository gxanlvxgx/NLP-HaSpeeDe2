"""Compare each local model family's observed test maximum with EVALITA 2020.

Historical reference only, not a current SOTA claim or validation selection.
Transformer scores are means across three seeds; SVM and LLM are single runs.
"""
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from aggregate_results import LLM_MODELS, LLM_MODES, TRANSFORMER_NAMES

ROOT = Path(__file__).resolve().parents[1]
METRICS_DIR = ROOT / 'results' / 'metrics'
TABLES_DIR = ROOT / 'results' / 'tables'
TASKS = {'hs': 'Hate Speech', 'stereotype': 'Stereotype'}
SPLIT_NAMES = {'test_tw': 'Test Twitter', 'test_news': 'Test News'}
# Historical reference: Sanguinetti et al. (2020), documented in docs/sota_evalita2020.md.
OFFICIAL = {
    ('hs', 'test_tw'): (0.8088, 'TheNorth_2'),
    ('hs', 'test_news'): (0.7744, 'CHILab_1'),
    ('stereotype', 'test_tw'): (0.7719, 'TheNorth_1'),
    ('stereotype', 'test_news'): (0.7203, 'CHILab_1'),
}
SEEDS = (42, 123, 999)


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def build_rows(metrics_dir):
    heldout = load_json(metrics_dir / 'supervised_heldout_multiseed_summary.json')
    rows = []
    for task, task_name in TASKS.items():
        for split, split_name in SPLIT_NAMES.items():
            info = heldout['splits'][split]
            transformer = []
            for key, name in TRANSFORMER_NAMES.items():
                scores = [float(info['configurations'][key]['runs'][f'seed_{seed}'][task]['macro_f1']) for seed in SEEDS]
                transformer.append((name, mean(scores), stdev(scores), scores))
            llm = []
            for model, slug in LLM_MODELS:
                for mode, label in LLM_MODES:
                    report = load_json(metrics_dir / f'llm_{mode}_{slug}_{split}_v3.json')
                    llm.append((f'{model} ({label})', float(report[task]['macro_f1']), None, []))
            candidates = {
                'SVM': ('TF-IDF + LinearSVC', float(info['svm'][task]['macro_f1']), None, []),
                'Transformer': max(transformer, key=lambda x: x[1]),
                'LLM': max(llm, key=lambda x: x[1]),
            }
            official_score, official_team = OFFICIAL[(task, split)]
            for family, (name, score, std, seeds) in candidates.items():
                rows.append(dict(task=task_name, split=split_name, family=family,
                                 our_model=name, our_mean=score, our_std=std,
                                 **{f'seed_{s}': seeds[i] if seeds else None for i, s in enumerate(SEEDS)},
                                 official_team=official_team, official_macro_f1=official_score,
                                 delta=score-official_score, selection='observed_test_maximum'))
    return rows


def score_text(row, latex=False):
    score = f"{row['our_mean']:.4f}"
    if row['our_std'] is not None:
        score += (r' $\pm$ ' if latex else ' ± ') + f"{row['our_std']:.4f}"
    return score


def main():
    rows = build_rows(METRICS_DIR)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = TABLES_DIR / 'sota_comparison.csv'
    with csv_path.open('w', encoding='utf-8', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f'{v:.4f}' if isinstance(v, float) else v for k,v in row.items()})
    md = ['# Confronto storico con EVALITA 2020', '',
          '| Task | Split | Famiglia | Configurazione | Macro-F1 | Riferimento 2020 | Team | Delta |',
          '|---|---|---|---|---:|---:|---|---:|']
    tex = [r'\begin{table*}[t]', r'\centering', r'\small', r'\resizebox{\textwidth}{!}{%',
           r'\begin{tabular}{llllrllr}', r'\toprule',
           r'Task & Split & Famiglia & Configurazione & Macro-F1 & Rif. 2020 & Team & $\Delta$ \\', r'\midrule']
    for row in rows:
        md.append(f"| {row['task']} | {row['split']} | {row['family']} | {row['our_model']} | {score_text(row)} | {row['official_macro_f1']:.4f} | {row['official_team']} | {row['delta']:+.4f} |")
        team = row['official_team'].replace('_', r'\_')
        tex.append(f"{row['task']} & {row['split']} & {row['family']} & {row['our_model']} & {score_text(row, True)} & {row['official_macro_f1']:.4f} & {team} & {row['delta']:+.4f}" + r' \\')
    md += ['', 'Massimi osservati sul test per famiglia: confronto descrittivo a posteriori, non selezione sulla validation. Transformer: media e deviazione standard campionaria sui tre seed; SVM e LLM: una run, deviazione standard non disponibile. Riferimento storico, non stato dell’arte corrente. Nessun test statistico contro le submission ufficiali; i protocolli di training differiscono.', '']
    tex += [r'\bottomrule', r'\end{tabular}}',
            r'\caption{Massimi locali osservati sul test per famiglia e riferimenti storici EVALITA 2020. Media $\pm$ deviazione standard su tre seed per i Transformer, singola run per SVM e LLM. Confronto descrittivo a posteriori, non selezione sulla validation.}',
            r'\label{tab:sota_comparison}', r'\end{table*}', '']
    (TABLES_DIR / 'sota_comparison.md').write_text('\n'.join(md), encoding='utf-8')
    (TABLES_DIR / 'sota_comparison.tex').write_text('\n'.join(tex), encoding='utf-8')
    print(f'[+] {len(rows)} confronti storici per famiglia: {csv_path}')


if __name__ == '__main__':
    main()
