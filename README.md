# HaSpeeDe-2: fine-tuning e prompting a confronto

Progetto di Natural Language Processing, Università di Bologna — Gianluigi Romano e Kevin Sica. A.A. 2026/2027.

Confronto sperimentale sul benchmark italiano HaSpeeDe-2 (EVALITA 2020) per Hate Speech Detection (HS) e Stereotype Detection (ST): baseline TF-IDF + LinearSVC, Transformer supervisionati Single-Task/Multi-Task (UmBERTo e BERT Italian XXL cased/uncased, tre seed), LLM quantizzati Q4_K_M (Qwen 2.5 7B/14B, Minerva 7B, Velvet 14B) con Zero-shot, Few-shot e una variante Chain-of-Thought. È incluso uno studio di ablazione sul preprocessing. Metrica principale: Macro-F1 per task.

## Struttura

| Percorso | Contenuto |
| --- | --- |
| `src/` | Preparazione dati, training, inferenza, valutazione e analisi |
| `tests/` | Test unitari, inclusi test LLM con risposte simulate |
| `configs/ollama/` | Configurazione del template nativo Minerva |
| `data/raw/`, `data/processed/` | Corpus e split fissi (locali, esclusi da Git) |
| `checkpoints/` | Pesi e classificatori addestrati (locali, esclusi da Git) |
| `results/metrics/` | Report JSON e riepiloghi sperimentali |
| `results/predictions/` | TSV, manifest e log JSONL (locali, esclusi da Git) |
| `results/tables/`, `results/figures/` | Artefatti delle analisi e della relazione |
| `docs/` | Relazione, bibliografie, paper e documentazione |
| `legacy/` | Script preliminari esclusi dal protocollo definitivo |
| `WORKLOG.md` | Cronologia delle attività |

## Ambiente e verifiche rapide

Dalla root del repository, con Python e un ambiente virtuale attivo:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -q
```

`requirements.txt` specifica intervalli di compatibilità, non un lockfile dell'ambiente originale. Per ripetere gli addestramenti servono anche PyTorch con supporto CUDA compatibile e i modelli originali; per l'inferenza servono Ollama e i relativi pesi/tag. La suite di test non richiede una nuova inferenza reale. L'ambiente di verifica della patch precedente è documentato in `docs/code_corrections.md`.

## Dati e risultati

Split definitivi: training 5.426, validation 1.357, test tweet 1.263, test news 500. Il protocollo comprende 30 addestramenti Transformer, 2 classificatori SVM e 36 valutazioni LLM. I 129 TSV contengono 212.160 etichette predette, con 204 valori Macro-F1 per task verificabili nei report.

I dati, i checkpoint e le predizioni non sono inclusi nel solo clone Git. Conservare separatamente gli artefatti originali e condividerli soltanto nel rispetto delle condizioni del corpus. Non rigenerare gli split definitivi né eseguire training o inferenze soltanto per ricompilare la relazione.

## Riprodurre le analisi dai risultati esistenti

I seguenti comandi aggiornano tabelle o figure, **non** i pesi o le predizioni. Eseguirli dalla root, con i dati e i risultati originali a disposizione. Le tabelle già presenti sono utilizzabili senza rilanciare gli script.

```bash
python src/aggregate_results.py
python src/compute_multiseed_metrics.py
python src/paired_bootstrap.py
python src/compute_bootstrap_ci.py
python src/compute_mcnemar.py
python src/apply_holm_correction.py
python src/statistical_analysis.py
python src/compare_preprocessing_bootstrap.py
python src/compare_sota.py
```

Il bootstrap originale comprende 24 confronti con 2.000 ricampionamenti ciascuno; l'ablazione diretta MTL raw/preprocessed costituisce un'analisi esplorativa separata. Il confronto con EVALITA 2020 è storico e descrittivo, non una rivendicazione di nuovo stato dell'arte.

Gli script `compare_*`, `compute_domain_shift.py` e `analyze_llm_efficiency.py` producono ulteriori tabelle comparative. Gli script `create_*` generano le tabelle riepilogative e le figure; alcuni leggono tabelle già generate. Per l'analisi degli errori seguire l'ordine e i comandi in `docs/code_corrections.md`. Usare `MPLBACKEND=Agg` per la generazione delle figure senza interfaccia grafica.

Le tabelle sono documentate in `docs/table_legend.md`. L'analisi linguistica automatica si basa su euristiche, da interpretare con cautela; eventuali revisioni qualitative assistite devono essere validate dagli autori prima di presentarle come annotazione umana.

## Relazione

Il documento principale è `docs/relazione.tex`, con i capitoli in `docs/chapters/` e la bibliografia in `docs/references_relazione.bib`.

```bash
cd docs
latexmk -pdf -interaction=nonstopmode -halt-on-error relazione.tex
```

In alternativa, con pdfLaTeX e BibTeX installati:

```bash
pdflatex relazione.tex
bibtex relazione
pdflatex relazione.tex
pdflatex relazione.tex
```

I capitoli 1–3 sono scritti; i capitoli 4–5 e l'abstract devono essere integrati prima della consegna. `results_chapter.tex`, `results_discussion.*` e `references.bib` sono materiali di lavoro precedenti, da preservare finché il capitolo 4 definitivo non sarà pronto. I PDF delle bozze non sono il documento finale.

Per ulteriori dettagli e per la cronologia delle decisioni sperimentali consultare `WORKLOG.md` e `docs/code_corrections.md`.
