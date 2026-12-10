# Correzioni di riproducibilità (post-esperimenti)

- Sette script di analisi ora risolvono `results/predictions` rispetto alla root del progetto, indipendentemente dal sistema operativo.
- Aggiornati i test offline di `prompt_llm.py` al protocollo V3 (parser, retry, fallback, errori infrastrutturali, metriche full-split e resume). Il sorgente sperimentale V3 non è stato modificato.
- Aggiunta analisi esplorativa appaiata MTL preprocessed vs raw: 2.000 bootstrap, seed 42, media F1 sui tre seed. Intervalli percentile individuali al 95%, non corretti per molteplicità. La famiglia dei 24 confronti originali rimane invariata.
- `compare_sota.py` include i massimi osservati sul test di tutte e tre le famiglie, con deviazione standard solo per Transformer. Riferimento storico EVALITA 2020 come documentato in `docs/sota_evalita2020.md`, non claim di SOTA attuale. Le configurazioni sono selezionate a posteriori per questa tabella descrittiva.
- Aggiornate le corrispondenti parti di `results_chapter.tex`; il PDF precedente e le bozze `results_discussion.*` non sono stati rigenerati.

## Riproduzione dalla root

```bash
python -m unittest discover -s tests -q
python src/compare_preprocessing_bootstrap.py
python src/compare_sota.py
```

Per verificare le analisi portabili (necessitano delle predizioni già ottenute):

```bash
export MPLBACKEND=Agg
for script in create_confusion_matrices select_error_examples analyze_common_errors analyze_sarcasm_implicit_hate analyze_quotes_negations analyze_stereotype_combinations analyze_cot_reasoning; do
    python "src/$script.py" || exit 1
done
```

Verifica effettuata in ambiente Python 3.13.5, numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, scipy 1.17.0, statsmodels 0.14.6, matplotlib 3.10.8, seaborn 0.13.2, requests 2.32.5. Queste sono le versioni dell'ambiente di verifica, non necessariamente quelle usate negli esperimenti originali. 29 test unittest passati; pytest: 29 test e 11 sottotest passati. Tutti e sette gli script eseguiti con successo; le undici tabelle CSV rigenerate risultano equivalenti per contenuto alle precedenti. Le figure originali vengono conservate. Non sono stati rieseguiti training o inferenze reali. I valori storici sono ripresi dal documento già presente nel progetto; da verificare sulle fonti primarie per la relazione definitiva.
