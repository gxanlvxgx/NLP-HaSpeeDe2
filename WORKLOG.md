# WORKLOG & STATO DELL'ARTE — NLP HaSpeeDe-2

> **MEMORIA CONDIVISA PER LA COLLABORAZIONE MULTI-ASSISTENTE (GitHub Copilot & Cline)**

---

## 🚨 STATO CORRENTE DEL LAVORO
- **PROSSIMO PASSO DA ESEGUIRE**: `[ ] F3 — Scrivere in LaTeX il capitolo Metodologia`
- **ULTIMO PASSO COMPLETATO**: `[x] E7 — Preparare la legenda delle tabelle e la bibliografia`
  - *Output prodotti*: `docs/table_legend.md`, `docs/references.bib`, bibliografia inclusa e citata in `docs/results_discussion.tex`.
  - *Risultato*: documentati i campi delle tabelle, le metriche e le convenzioni; aggiunti riferimenti alle linee guida HaSpeeDe-2, ai risultati ufficiali, a TheNorth e agli studi successivi.
  - *Valutazione*: il deliverable bibliografico prima segnato come mancante è ora completato; i riferimenti sono collegati alle citazioni nel documento LaTeX.
- **NUOVA FASE ATTIVA**: `[ ] Stesura della relazione, un capitolo alla volta`
  - *Struttura concordata*: Introduzione; Stato dell'arte; Metodologia; Risultati; Conclusioni.
  - *Ordine modificato per la stesura*: prima Risultati, poi Metodologia, Introduzione, Stato dell'arte e infine Conclusioni.
  - *Formato di lavoro*: scrivere i capitoli in LaTeX; un PDF per capitolo può essere compilato solo come verifica temporanea; assemblare e compilare la relazione completa al termine.
  - *Deliverable*: il PDF separato `docs/results_discussion.pdf` non è un deliverable della relazione; mantenere il sorgente LaTeX e integrare i risultati nel capitolo Risultati.
  - *Obiettivo da mantenere*: confrontare i metodi per Hate Speech e Stereotype in italiano su HaSpeeDe-2, interpretando con cautela fine-tuning, prompting LLM, differenze tra Twitter e News, analisi degli errori e limiti sperimentali.
- **F4 completato**: creato `docs/results_chapter.tex` con il capitolo Risultati; compilato in `docs/results_chapter.pdf`, 14 pagine. Il PDF è una verifica temporanea del capitolo, non il PDF finale della relazione.
  - *Correzione impaginazione tabelle*: nelle tabelle ampie sono stati introdotti acronimi leggibili (`ZS`, `FS`, `CoT`, `HS`, `ST`, `Macro-F1`, `UmB`, `Qwn`, `Gold+/-`, `Ctx warn.`) e wrapping al bordo pagina; rigenerati i frammenti LaTeX dei confronti coinvolti e ricompilato il capitolo senza `Overfull hbox`.
  - *Figure aggiunte*: nella panoramica iniziale è stata inserita `macro_f1_heatmap.pdf`; accanto ai risultati bootstrap è stato inserito `bootstrap_forest_plot.pdf`; nella sezione delle matrici di confusione sono stati inseriti i quattro PDF `confusion_test_tw_hs.pdf`, `confusion_test_tw_stereotype.pdf`, `confusion_test_news_hs.pdf` e `confusion_test_news_stereotype.pdf`. Mantenuto `quality_vs_latency.pdf` già presente.
  - *Correzione ordine float e dimensione Tabella 17*: aggiunti `\usepackage{flafter}`, `\usepackage{placeins}` (`\FloatBarrier` prima di ogni `\section` e `\subsection` e dopo `confusion_matrices.tex`) e mapping di `table*` a `table` `[htbp]` in modalità colonna singola in `docs/results_chapter.tex`, eliminando lo slittamento delle tabelle tra sottosezioni diverse; rimosso `\resizebox{\textwidth}{!}` dalla seconda tabella di `src/analyze_stereotype_combinations.py` (`tab:stereotype_predicted_distributions`) così da evitare l'ingrandimento anomalo rispetto alle altre tabelle; separate le figure delle matrici di confusione Twitter e News con caption dedicate e ridotta `quality_vs_latency.pdf` a `0.96\textwidth`. Ricompilato `docs/results_chapter.pdf` (24 pagine, 0 `Overfull \hbox`, 0 riferimenti indefiniti).
  - *Rimozione codici interni di processo*: sostituiti i riferimenti interni (`D2`, `D4`, `D5`) e i rimandi generici (`dello stesso frammento`, `tabella analoga`, ecc.) in `docs/results_chapter.tex`, `src/analyze_cot_reasoning.py` (`results/tables/cot_reasoning_analysis.tex`), `docs/results_discussion.tex` e `docs/results_discussion.md` con descrizioni esplicite e riferimenti incrociati LaTeX (`\ref{...}`).
  - *Revisione qualitativa esplorativa*: aggiunta in `docs/results_chapter.tex` una sottosezione autonoma sui 40 esempi bilanciati, distinta dall'euristica CoT originale. Nel testo della relazione non viene esposto il processo interno di produzione delle note: sono presentati soltanto protocollo, definizione di coerenza rispetto alla predizione HS, tabella riassuntiva (32 coerenti, 8 indeterminate, 0 incoerenti), fenomeni ricorrenti, esempi rappresentativi e limiti di validità. La provenienza del lavoro resta documentata internamente nel WORKLOG per tracciabilità.
  - *Analisi statistica del preprocessing*: integrato nel capitolo il confronto diretto MTL raw vs MTL preprocessed con paired bootstrap esplorativo su 2.000 ricampionamenti e risultati da `results/tables/preprocessing_bootstrap.csv`; gli intervalli escludono lo zero solo sui due split News e l'analisi resta individuale, non corretta per confronti multipli.
  - *Impaginazione compatta senza ridimensionamento*: ridotti solo gli spazi verticali di float e caption e resa più compatta la gestione dei `table*` in documento a colonna singola; nessuna tabella/figura diversa dalle Tabelle 10 e 11 è stata scalata. Il capitolo passa da 25 a 23 pagine, senza `Overfull hbox/vbox` o riferimenti indefiniti.
  - *Confronto storico completo*: il capitolo ora presenta il confronto descrittivo con EVALITA 2020 per tutte e tre le famiglie (SVM, Transformer, LLM), includendo il caso News Stereotype in cui SVM e Qwen 14B superano numericamente il riferimento storico. Non viene presentato come nuovo stato dell'arte.
  - *Revisione interpretativa*: aggiunte frasi di lettura per le tabelle di confronto fine-tuning/prompting, SOTA, scaling, prompting, specializzazione, ST/MTL, preprocessing, domain shift, efficienza, bootstrap, Holm, errori comuni, confusion matrix, combinazioni HS/ST, euristiche linguistiche e CoT. Le figure principali sono state portate al 92--96% della larghezza utile.
- **ULTIMO PASSO COMPLETATO**: `[x] E6 — Documentare i risultati principali`
  - *Output prodotti*: `docs/results_discussion.md`, `docs/results_discussion.tex`
  - *Risultato*: bozza completa delle sezioni Results e Discussion con prestazioni, statistica, letteratura, error analysis e limiti.
  - *Valutazione*: documentazione basata sugli output verificati e qualificata dove i confronti non sono perfettamente appaiati.
- **ULTIMO PASSO COMPLETATO**: `[x] E5 — Creare Confusion Matrix`
  - *Script*: `src/create_confusion_matrices.py`
  - *Output prodotti*: `results/tables/confusion_matrices.csv`, `.md`, `.tex` e PNG/PDF per quattro split/task.
  - *Risultato*: TN/FP/FN/TP e accuracy per SVM, UmBERTo ST seed 42, UmBERTo MTL seed 42 e Qwen 14B Zero-shot.
  - *Valutazione*: matrici allineate per ID sui test ufficiali, separando Hate Speech/Stereotype e Twitter/News.
- **ULTIMO PASSO COMPLETATO**: `[x] E4 — Creare grafici qualità vs latenza`
  - *Script*: `src/create_quality_latency_plot.py`
  - *Output prodotti*: `results/tables/quality_latency.csv`, `results/tables/quality_latency.tex`, `results/figures/quality_vs_latency.png`, `.pdf`
  - *Risultato*: scatter plot Macro-F1/latenza per i quattro LLM, tre strategie e tre split, separato per Hate Speech/Stereotype.
  - *Valutazione*: l'asse latenza usa log scale; modello e modalità sono identificati da colore e marker.
- **ULTIMO PASSO COMPLETATO**: `[x] E3 — Creare grafici con intervalli di confidenza`
  - *Script*: `src/create_forest_plot.py`
  - *Output prodotti*: `results/figures/bootstrap_forest_plot.png`, `.pdf`, `results/tables/bootstrap_forest_plot.csv`, `.tex`
  - *Risultato*: forest plot dei 24 confronti appaiati con intervalli bootstrap individuali al 95% e linea a zero.
  - *Valutazione*: intervalli individuali non corretti per confronti multipli; la tabella conserva il confronto A-B e i limiti esatti.
- **ULTIMO PASSO COMPLETATO**: `[x] E2 — Creare Heatmap delle Macro-F1`
  - *Script*: `src/create_macro_f1_heatmap.py`
  - *Output prodotti*: `results/tables/macro_f1_heatmap.csv`, `results/figures/macro_f1_heatmap.png`, `.pdf`
  - *Risultato*: heatmap dei principali modelli sulle quattro celle: Tweets HS/ST e News HS/ST.
  - *Valutazione*: punteggi Transformer mediati su tre seed; LLM singola configurazione per strategia; SVM su test ufficiali.
- **ULTIMO PASSO COMPLETATO**: `[x] E1 — Creare tabelle comparative definitive`
  - *Script*: `src/create_definitive_tables.py`
  - *Output prodotti*: `results/tables/definitive_main_results.csv`, `definitive_statistical_results.csv`, `definitive_literature_results.csv`, `definitive_efficiency_results.csv`, `.md`, `.tex`
  - *Risultato*: consolidati i migliori sistemi SVM/Transformer/LLM, i tre confronti Holm significativi, la letteratura rilevante e l'efficienza LLM.
  - *Valutazione*: tabelle pronte per la relazione, mantenendo separati task, split e limiti di comparabilità.
- **ULTIMO PASSO COMPLETATO**: `[x] D6 — Analizzare le spiegazioni generate dal CoT`
  - *Script*: `src/analyze_cot_reasoning.py`
  - *Output prodotti*: `results/tables/cot_reasoning_analysis.csv`, `.md`, `.tex` e `results/tables/error_analysis.csv`
  - *Risultato*: analisi euristica della coerenza tra spiegazioni CoT del Qwen 14B e predizioni HS/ST nel campione D5.
  - *Valutazione*: “coherent/incoherent/ambiguous/missing” descrivono marker lessicali semplici, non una valutazione semantica completa delle spiegazioni.
- **ULTIMO PASSO COMPLETATO**: `[x] D5 — Selezionare esempi con criteri riproducibili`
  - *Script*: `src/select_error_examples.py`
  - *Output prodotti*: `results/tables/selected_error_examples.csv`, `.md`, `.tex`
  - *Risultato*: campione deterministico di 40 testi, bilanciato su 10 esempi per entrambe le categorie corrette/esclusive e entrambi errati, con 5 Twitter e 5 News per categoria.
  - *Valutazione*: il campione usa seed 42 e permette una revisione qualitativa comparabile; non è rappresentativo di tutti gli errori per frequenza oltre i vincoli imposti.
- **ULTIMO PASSO COMPLETATO**: `[x] D4 — Analizzare citazioni e ambiguità linguistiche`
  - *Script*: `src/analyze_quotes_negations.py`
  - *Output prodotti*: `results/tables/quotes_negations_ambiguity.csv`, `.md`, `.tex` e `quotes_negations_ambiguity_examples.csv`
  - *Risultato*: euristiche riproducibili per citazioni/virgolette, negazioni e marker di ambiguità.
  - *Valutazione*: i conteggi non sostituiscono annotazioni linguistiche umane e saranno letti separatamente per task/split.
- **ULTIMO PASSO COMPLETATO**: `[x] D3 — Analizzare stereotipi e generalizzazioni`
  - *Script*: `src/analyze_stereotype_combinations.py`
  - *Output prodotti*: `results/tables/stereotype_label_combinations.csv`, `.md`, `.tex` e `stereotype_predicted_distributions.csv`
  - *Risultato*: studio delle quattro combinazioni oro (HS/ST) 00, 01, 10, 11 e delle predizioni per UmBERTo ST seed 42 e Qwen 14B Zero-shot.
  - *Valutazione*: i conteggi distinguono dove entrambi i modelli riproducono la coppia oro, dove uno solo la trova e dove entrambi la sbagliano.
- **ULTIMO PASSO COMPLETATO**: `[x] D2 — Analizzare sarcasmo e odio implicito`
  - *Script*: `src/analyze_sarcasm_implicit_hate.py`
  - *Output prodotti*: `results/tables/implicit_sarcasm_analysis.csv`, `.md`, `.tex`, più `implicit_sarcasm_examples.csv`
  - *Risultato*: euristiche riproducibili per marker di ironia/sarcasmo e per hate speech positivo senza termini dispregiativi.
  - *Valutazione*: i conteggi sono descrittivi e non sostituiscono annotazioni umane di sarcasmo o implicito.
- **ULTIMO PASSO COMPLETATO**: `[x] D1 — Individuare errori comuni tra modelli`
  - *Script*: `src/analyze_common_errors.py`
  - *Output prodotti*: `results/tables/common_error_categories.csv`, `results/tables/common_error_categories.md`, `results/tables/common_error_categories.tex`
  - *Risultato*: allineamento per ID tra UmBERTo ST seed 42 e Qwen 14B Zero-shot su Twitter/News e Hate Speech/Stereotype.
  - *Valutazione*: categorie complete per entrambi corretti, esclusivi Transformer/LLM e entrambi errati; i conteggi descrivono sovrapposizione degli errori, non causalità.
- **ULTIMO PASSO COMPLETATO**: `[x] A4 — Aggregare risultati LLM, Transformer e SVM`
  - *Script*: `src/aggregate_results.py`
  - *Output prodotti*: `results/tables/all_results.csv`, `results/tables/all_results.md`, `results/tables/all_results.tex`
  - *Risultato*: tabella unica con SVM, Transformer a 3 seed e LLM Zero-shot/Few-shot/CoT su Validation/Twitter/News.
  - *Valutazione*: aggregazione completa e riproducibile dai report JSON; nessun file originale modificato.
- **ULTIMO PASSO COMPLETATO**: `[x] C10 — Confrontare Fine-Tuning vs Prompting`
  - *Script*: `src/compare_finetuning_prompting.py`
  - *Output prodotti*: `results/tables/fine_tuning_vs_prompting.csv`, `results/tables/fine_tuning_vs_prompting.md`, `results/tables/fine_tuning_vs_prompting.tex`
  - *Risultato*: confronto centralizzato SVM vs Transformer vs LLM, scegliendo il migliore per famiglia sulla validation e riportando i test Twitter/News.
  - *Valutazione*: Twitter premia i Transformer (HS UmBERTo MTL prep `0.8159`; ST UmBERTo ST `0.7599`), mentre News premia Qwen 14B Zero-shot (HS `0.7158`; ST `0.7426`). Differenze cross-famiglia non supportate da test statistici.
- **ULTIMO PASSO COMPLETATO**: `[x] C9 — Analizzare latenza, throughput e affidabilità`
  - *Script*: `src/analyze_llm_efficiency.py`
  - *Output prodotti*: `results/tables/llm_efficiency.csv`, `results/tables/llm_efficiency.md`, `results/tables/llm_efficiency.tex`
  - *Risultato*: aggregazione di 36 report LLM con latenza, token/s, validità, fallback, retry e termine per lunghezza.
  - *Valutazione*: confronto operativo descrittivo tra modelli e strategie; nessuna inferenza causale sulle differenze di performance.
- **ULTIMO PASSO COMPLETATO**: `[x] C8 — Analizzare il Domain Shift`
  - *Script*: `src/compute_domain_shift.py`
  - *Output prodotti*: `results/tables/domain_shift.csv`, `results/tables/domain_shift.md`, `results/tables/domain_shift.tex`
  - *Risultato*: calcolo Macro-F1 News meno Twitter per tutti i Transformer supervisionati e per i 4 LLM nelle 3 strategie.
  - *Valutazione*: valori negativi indicano degrado fuori dominio; valori positivi indicano migliore risultato sui titoli News rispetto ai tweet.
- **ULTIMO PASSO COMPLETATO**: `[x] C7 — Analizzare l'impatto del preprocessing`
  - *Script*: `src/compare_umberto_preprocessing.py`
  - *Output prodotti*: `results/tables/umberto_mtl_preprocessing.csv`, `results/tables/umberto_mtl_preprocessing.md`, `results/tables/umberto_mtl_preprocessing.tex`
  - *Risultato*: ablation raw/preprocessed per UmBERTo MTL su Validation, Twitter e News, separando Hate Speech e Stereotype.
  - *Valutazione*: confronto descrittivo sulle medie dei seed 42/123/999, con Std campionaria ddof=1.
- **ULTIMO PASSO COMPLETATO**: `[x] C6 — Analizzare Single-Task vs Multi-Task Learning`
  - *Script*: `src/compare_st_mtl.py`
  - *Output prodotti*: `results/tables/st_vs_mtl.csv`, `results/tables/st_vs_mtl.md`, `results/tables/st_vs_mtl.tex`
  - *Risultato*: confronto ST/MTL per UmBERTo, BERT cased e BERT uncased su Validation, Twitter e News, separando Hate Speech e Stereotype.
  - *Valutazione*: confronto descrittivo sulle medie dei seed 42/123/999, con Std campionaria ddof=1.
- **ULTIMO PASSO COMPLETATO**: `[x] C5 — Analizzare Zero-shot vs Few-shot vs CoT`
  - *Script*: `src/compare_llm_prompting.py`
  - *Output prodotti*: `results/tables/llm_prompting_comparison.csv`, `results/tables/llm_prompting_comparison.md`, `results/tables/llm_prompting_comparison.tex`
  - *Risultato*: confronto delle tre strategie per Qwen 7B/14B, Minerva 7B e Velvet 14B su Task A/Task B e Validation/Twitter/News.
  - *Valutazione*: confronto descrittivo di run singole; il worklog registra i miglioramenti o regressioni rispetto a Zero-shot senza attribuire significatività statistica.
- **ULTIMO PASSO COMPLETATO**: `[x] C4 — Analizzare Language Specialization`
  - *Script*: `src/compare_language_specialization.py`
  - *Output prodotti*: `results/tables/language_specialization.csv`, `results/tables/language_specialization.md`, `results/tables/language_specialization.tex`
  - *Risultato*: confronto generale vs italiano tra Qwen 7B/Minerva 7B e Qwen 14B/Velvet 14B su Zero-shot, Few-shot e CoT, Validation, Twitter e News.
  - *Valutazione*: il confronto descrive l'effetto della specializzazione italiana nelle configurazioni disponibili; non esegue test statistico perché i report LLM sono run singole deterministiche.
- **ULTIMO PASSO COMPLETATO**: `[x] C3 — Analizzare Model Scaling`
  - *Script*: `src/compare_qwen_scaling.py`
  - *Output prodotti*: `results/tables/qwen_scaling.csv`, `results/tables/qwen_scaling.md`, `results/tables/qwen_scaling.tex`
  - *Risultato*: confronto Qwen 7B vs 14B a parità di Zero-shot, Few-shot e CoT su Validation, Twitter e News, per Hate Speech e Stereotype.
  - *Valutazione*: il confronto descrive l'effetto di scala dei parametri nelle configurazioni disponibili; non esegue test statistico perché ciascun report LLM rappresenta una singola run deterministica.
- **ULTIMO PASSO COMPLETATO**: `[x] C2 — Confrontare i risultati con lo stato dell'arte`
  - *Script*: `src/compare_sota.py`
  - *Output prodotti*: `results/tables/sota_comparison.csv`, `results/tables/sota_comparison.md`, `results/tables/sota_comparison.tex`
  - *Risultato*: tabella dei migliori risultati locali mediati su 3 seed contro i massimi ufficiali EVALITA 2020, separando Task A/Task B e Twitter/News.
  - *Valutazione*: confronto descrittivo completato; i punteggi ufficiali non provengono dallo stesso protocollo sperimentale dei nostri seed e non sono stati testati statisticamente contro di essi.
- **PASSO PRECEDENTE COMPLETATO**: `[x] C1 — Recuperare paper e risultati ufficiali HaSpeeDe-2`
  - *Output prodotto*: `docs/sota_evalita2020.md`, sintesi critica delle fonti ufficiali 2020 e di tre studi successivi.
  - *Risultato*: classifiche ufficiali distinte per task e dominio; verificato che due studi successivi usano HaSpeeDe-2 con protocolli diversi, mentre Grotti (2024) usa HaSpeeDe 2018 su Facebook.
  - *Valutazione*: C1 completato. Le fonti forniscono riferimenti utili per C2, ma i punteggi non sono tutti direttamente confrontabili; split, task e configurazioni devono essere dichiarati.
- **PASSO PRECEDENTE COMPLETATO**: `[x] B5 — Applicare Holm-Bonferroni`
  - *Output prodotti*: `results/tables/holm_correction_results.csv`, `results/tables/holm_correction_results.tex`
  - *Risultato*: Holm applicato ai 24 p-value esatti di McNemar come un'unica famiglia; 3 restano < 0,05.
- **PASSO PRECEDENTE COMPLETATO**: `[x] B4 — Applicare il test di McNemar`
  - *Output prodotti*: `results/tables/mcnemar_results.csv`, `results/tables/mcnemar_results.tex`
  - *Risultato*: 24 confronti appaiati; 9 p-value esatti non corretti < 0,05. Edwards dà le stesse 9 decisioni nominali.
- **PASSO PRECEDENTE COMPLETATO**: `[x] B3 — Calcolare gli intervalli di confidenza al 95%`
  - *Script implementato*: `src/compute_bootstrap_ci.py`
  - *Output prodotti*: `results/tables/paired_bootstrap_ci.csv`, `results/tables/paired_bootstrap_ci.tex`
  - *Risultato*: 13 intervalli individuali escludono zero, 11 lo includono; intervalli non corretti per confronti multipli.
  - *Interpretazione*: zero indica differenza di Macro-F1 nulla tra i modelli, non assenza di errori.
- **PASSO PRECEDENTE COMPLETATO**: `[x] B2 — Implementare Paired Bootstrap con 2.000 ricampionamenti`
  - *Script implementato*: `src/paired_bootstrap.py`
  - *Output prodotti*: `results/tables/paired_bootstrap_summary.csv`, `results/tables/paired_bootstrap_samples.csv`, `results/tables/paired_bootstrap_summary.tex`
  - *Dettagli calcolati*: 6 confronti prioritari, separati per Hate Speech/Stereotype e Tweets/News; 2.000 campioni appaiati per confronto, seed 42; macro-F1 Transformer mediata sui seed 42/123/999.
  - *Integrità*: predizioni originali lette soltanto.
- **PASSO PRECEDENTE COMPLETATO**: `[x] B1 — Calcolare media e deviazione standard dei Transformer`
  - *Script implementato*: `src/compute_multiseed_metrics.py`
  - *Output prodotti*: `results/tables/multiseed_analysis.md`, `results/tables/multiseed_analysis.tex`
  - *Dettagli calcolati*: statistiche su 7 configurazioni (3 Single-Task, 3 Multi-Task, 1 MTL prep), 3 seed e 3 split (Validation, Test Twitter, Test News), per Task A e Task B separatamente, con ddof=1 e Best Seed.
  - *Regola di integrità rispettata*: Nessun file JSON originale in `results/metrics/` è stato modificato o sovrascritto.

## Regole obbligatorie per il coordinamento dei passi
- Procedere un solo passo alla volta e fermarsi dopo averne completato e documentato uno.
- Per ogni passo statistico completato (a partire da B1), aggiornare la relativa sezione qui sotto includendo:
  1. **Significato/motivo**: quale domanda risponde il calcolo e perché viene eseguito.
  2. **Aspettativa/ipotesi**: quale risultato ci si aspettava; indicare l'ipotesi a priori, se era stata definita.
  3. **Risultato prodotto**: numeri principali e percorsi di tutti gli output.
  4. **Valutazione**: dire se l'ipotesi è supportata, non supportata o non valutabile. Non inventare ipotesi retroattive; distinguere descrizione da inferenza, segnalare limiti e non attribuire causalità.
- Ogni tabella prodotta deve essere salvata anche in LaTeX (`.tex`), oltre agli altri formati necessari. Verificare che i valori nelle versioni tabellari coincidano.

---

## Mappatura Risorse e Percorsi Verificati
- **Repository Root**: `d:\nlp\hate_speech_detection\NLP-HaSpeeDe2`
- **Contesto Dati e Risultati Ufficiali**:
  - Locale: `data/processed/`, `results/metrics/`, `results/predictions/`
  - Workspace esterno convalidato (`NLP-Project-final-results`):
    - `C:\Users\kevin\Downloads\NLP-Project-final-results\datafinal\processed\` (gold labels: `train_split.tsv`, `val_split.tsv`, `test_tw.tsv`, `test_news.tsv`)
    - `C:\Users\kevin\Downloads\NLP-Project-final-results\resultsfinal\metrics\` (138 report JSON)
    - `C:\Users\kevin\Downloads\NLP-Project-final-results\resultsfinal\predictions\` (201 file TSV con predizioni per-sample di tutti i modelli/seed)

---

# MASTER TO-DO LIST — NLP HaSpeeDe-2
## Fase di analisi scientifica dei risultati

### Premessa
La fase implementativa e sperimentale è stata completata. Tutti i modelli sono stati addestrati e valutati, e i 129 file di predizioni hanno superato i controlli di integrità.
L'obiettivo di questa seconda fase è analizzare i risultati ottenuti, rispondere alle Research Questions del progetto e produrre il materiale scientifico necessario per la relazione finale.

**Materiale disponibile:**
- `results/metrics/`: report JSON delle metriche sperimentali.
- `results/predictions/`: predizioni individuali, gold label, ID dei campioni e artefatti LLM.
- `data/processed/`: dataset definitivo.
- `src/`: codice implementativo.
- `configs/ollama/`: configurazioni dei modelli LLM.

Non è necessario effettuare nuovi addestramenti o inferenze.

---

# A — Completamento e aggregazione sperimentale

### [x] A1 — Verificare i test dei Transformer per tutti e tre i seed
Già completato. Tutti i 30 Transformer sono stati valutati sui due test set ufficiali, utilizzando i checkpoint migliori selezionati sulla validation.

### [x] A2 — Valutare la baseline SVM sui test ufficiali
Già completato. Sono state caricate le pipeline SVM precedentemente addestrate ed effettuate le predizioni su Tweets e News.

### [x] A3 — Verificare integrità e allineamento delle predizioni per ID
Già completato. Tutti i 129 file TSV hanno superato i controlli relativi a numero campioni, ID, gold label, predizioni binarie e coerenza Macro-F1.

### [x] A4 — Aggregare risultati LLM, Transformer e SVM
- **SIGNIFICATO / MOTIVO**: creare una vista unica e riproducibile dei risultati definitivi, leggendo automaticamente i report JSON per evitare omissioni tra famiglie, task e split.
- **ASPETTATIVA / IPOTESI**: ci si aspettava una tabella molto densa ma ordinata per famiglia/modello/split/task, con un segnale di variabilità solo dove sono disponibili più seed.
- **RISULTATO**: creato `src/aggregate_results.py` e prodotte `results/tables/all_results.csv`, `.md`, `.tex`. La tabella aggrega SVM, sette configurazioni Transformer e quattro LLM nelle tre strategie su Validation/Twitter/News, separando Hate Speech, Stereotype e Combined.
- **VALUTAZIONE**: A4 completato. La tabella automatica ha una origine verificabile nei report JSON; non modifica dati o predizioni originali e distingue i risultati medi Transformer dai singoli run LLM.

---

# B — Analisi statistica

### [x] B1 — Calcolare media e deviazione standard dei Transformer
Per ogni configurazione Transformer calcolare media e deviazione standard campionaria delle Macro-F1 ottenute con i seed 42, 123 e 999.
Mantenere separati Hate Speech, Stereotype e i tre split.
- **STATO**: COMPLETATO tramite `src/compute_multiseed_metrics.py`.
- **OUTPUT**: `results/tables/multiseed_analysis.md` e `results/tables/multiseed_analysis.tex`.
- **SIGNIFICATO / MOTIVO**: media e deviazione standard descrivono performance media e variabilità tra seed, evitando di basare il confronto su una singola esecuzione.
- **ASPETTATIVA / IPOTESI**: ci si aspettava una fotografia più robusta della prestazione e della stabilità; non era stata definita un'ipotesi direzionale a priori per tutte le configurazioni.
- **RISULTATO**: sette configurazioni, tre seed, tre split e due task. Esempio su News/HS: UmBERTo Single-Task `0.6535 ± 0.0617`; Multi-Task `0.7357 ± 0.0078`.
- **VALUTAZIONE**: descrittivamente, in questo esempio il Multi-Task ha media più alta e variabilità minore. B1 non è un test d'ipotesi: non dimostra significatività, causalità o una superiorità generale.

### [x] B2 — Implementare Paired Bootstrap
L'obiettivo è verificare quanto siano robuste le differenze di Macro-F1 tra due classificatori rispetto alla variabilità del campione di test.
Procedura:
1. Caricare le predizioni dei due modelli.
2. Allinearle tramite ID e verificare la corrispondenza delle gold label.
3. Estrarre casualmente N campioni con reinserimento, dove N è la dimensione del test set.
4. Utilizzare gli stessi indici estratti per entrambi i modelli.
5. Ricalcolare la Macro-F1 dei due modelli.
6. Calcolare la differenza tra le due Macro-F1.
7. Ripetere il procedimento 2.000 volte con seed fisso (es. 42).
Utilizzare `numpy` e `sklearn.metrics.f1_score`, specificando entrambe le classi binarie.
Per confrontare configurazioni Transformer, calcolare la Macro-F1 per ciascuno dei tre seed a ogni ricampionamento e farne la media.
- **STATO**: COMPLETATO tramite `src/paired_bootstrap.py`.
- **OUTPUT**: `results/tables/paired_bootstrap_summary.csv`, `results/tables/paired_bootstrap_samples.csv` (tutte le differenze replicate, per B3) e `results/tables/paired_bootstrap_summary.tex`.
- **CONFRONTI**: sei confronti prioritari, su Tweets e News, separati per HS e Stereotype; predizioni allineate per ID e gold label verificati.
- **SIGNIFICATO / MOTIVO**: ricampionare gli stessi ID per entrambi i modelli stima quanto la differenza di Macro-F1 dipenda dalla composizione del test set, mantenendo appaiato il confronto.
- **ASPETTATIVA / IPOTESI**: ci si aspettava distribuzioni riproducibili delle differenze; non era stata registrata un'ipotesi direzionale a priori per i sei confronti.
- **RISULTATO**: 24 distribuzioni (6 confronti × 2 split × 2 task), 2.000 repliche ciascuna, seed 42. La media bootstrap differisce dalla differenza osservata al massimo di circa `0.00144`.
- **VALUTAZIONE**: il risultato quantifica la variabilità campionaria, ma B2 da solo non stabilisce se una differenza sia statisticamente distinguibile da zero; questa valutazione è stata fatta in B3.

### [x] B3 — Calcolare gli intervalli di confidenza al 95%
Utilizzare le 2.000 differenze del bootstrap. Calcolare percentile 2.5 e 97.5 della distribuzione. Riportare gli intervalli come individuali non corretti per confronti multipli.
- **STATO**: COMPLETATO tramite `src/compute_bootstrap_ci.py`.
- **OUTPUT**: `results/tables/paired_bootstrap_ci.csv` e `results/tables/paired_bootstrap_ci.tex`.
- **PERCHÉ ABBIAMO FATTO QUESTO**: B2 ha prodotto 2.000 stime della differenza `Macro-F1(A) − Macro-F1(B)` per confronto. B3 le riassume con un intervallo: serve a capire quanto la differenza osservata sia sensibile al campione di test.
- **COME SI LEGGE L'INTERVALLO**: zero rappresenta parità di Macro-F1 tra A e B. Se l'intervallo è tutto positivo, i dati indicano un punteggio maggiore per A; se è tutto negativo, maggiore per B. Se contiene zero, il campionamento non permette di stabilire con chiarezza quale dei due abbia Macro-F1 maggiore. Questo non significa che i modelli non commettano errori.
- **COSA CI ASPETTAVAMO**: ottenere per ciascun confronto un intervallo plausibile attorno alla differenza, e controllare se comprendesse zero. L'ipotesi nulla valutata è `Macro-F1(A) − Macro-F1(B) = 0`; non era stata formulata prima un'ipotesi direzionale complessiva su quale modello dovesse vincere.
- **COSA È USCITO**: 24 intervalli individuali al 95% (6 confronti × 2 split × 2 task), dai percentili 2,5 e 97,5 delle repliche B2. In 13 intervalli zero è escluso; negli altri 11 zero è incluso. Esempio: HS/Twitter, UmBERTo ST vs Qwen 14B, differenza `+0.0666`, intervallo `[+0.0401, +0.0929]` (interamente positivo). HS/Twitter, UmBERTo ST vs MTL, differenza `−0.0028`, intervallo `[−0.0124, +0.0067]` (contiene zero).
- **COSA CONCLUDIAMO**: alcuni confronti mostrano una differenza nominale di Macro-F1, mentre per altri i dati non distinguono chiaramente i modelli. Non si può dire che una differenza sia confermata per tutti i casi né che una tesi globale sia dimostrata: gli intervalli sono individuali e non corretti per confronti multipli. B5 correggerà i p-value di McNemar, non questi intervalli.

### [x] B4 — Applicare il test di McNemar
Verificare se due classificatori presentino differenti probabilità di correttezza. Tabella 2x2 discordanti ($b, c$). Versione esatta/correzione Edwards. Per i Transformer utilizzare seed 42 fisso come riferimento. Separato per HS/ST, Tweets/News.
- **STATO**: COMPLETATO tramite `src/compute_mcnemar.py`.
- **OUTPUT**: `results/tables/mcnemar_results.csv` e `results/tables/mcnemar_results.tex`.
- **PERCHÉ**: il test usa gli stessi esempi per A e B e conta i casi discordanti: `b` = A corretto/B errato; `c` = A errato/B corretto. I casi in cui i modelli sono entrambi corretti o entrambi errati non distinguono i due modelli. La domanda è se le probabilità di correttezza differiscono, non se differisce la Macro-F1.
- **ASPETTATIVA / IPOTESI**: per ogni confronto l'ipotesi nulla è che `b` e `c` siano equiprobabili (nessun vantaggio sistematico di correttezza); l'alternativa è che non lo siano. Non era stata definita una direzione attesa a priori. Si riportano il test binomiale esatto bilaterale come test primario e la correzione di Edwards come confronto.
- **RISULTATO**: 24 confronti (6 coppie × 2 split × 2 task), con seed 42 per ogni Transformer. Il p-value esatto non corretto è < 0,05 in 9 confronti; Edwards individua gli stessi 9. I risultati e i conteggi `b/c` sono nelle tabelle CSV e LaTeX.
- **VALUTAZIONE**: i 9 casi sono evidenza nominale prima della correzione; non bastano per concludere significatività dopo aver considerato i 24 test. B5 applicherà Holm ai 24 p-value esatti primari. I risultati McNemar riguardano la correttezza, quindi non vanno confusi con i 13 intervalli B3 sulla Macro-F1.

### [x] B5 — Applicare Holm-Bonferroni
Applicare correzione Holm-Bonferroni sui p-value di McNemar tramite `statsmodels.stats.multitest.multipletests(method="holm")`. Riportare p-value originale e corretto ($\alpha=0.05$).
- **INPUT PREVISTO**: i 24 p-value esatti bilaterali non corretti di `results/tables/mcnemar_results.csv`; mantenere i p-value Edwards separati come controllo, senza mescolarli ai p-value primari.
- **STATO**: COMPLETATO tramite `src/apply_holm_correction.py`; aggiunta la dipendenza `statsmodels>=0.14.0` in `requirements.txt`.
- **OUTPUT**: `results/tables/holm_correction_results.csv` e `results/tables/holm_correction_results.tex`.
- **PERCHÉ**: fare molti test al livello 0,05 aumenta la probabilità di trovare almeno un risultato apparentemente significativo per caso. Holm corregge i p-value per controllare questo rischio familiare sui 24 confronti, mantenendo ciascun test separato.
- **ASPETTATIVA / IPOTESI**: si attendeva che la correzione rendesse il criterio più severo e potesse ridurre il numero di risultati sotto 0,05. Le ipotesi nulle restano quelle di B4 (probabilità di correttezza uguali per ogni coppia); non era stata definita una tesi direzionale globale.
- **RISULTATO**: conservati nel CSV sia i p-value esatti originali sia quelli corretti con Holm. Dopo la correzione, 3/24 confronti hanno p-value corretto < 0,05: HS/Twitter, UmBERTo ST vs Qwen 14B (`5.96e-05`); HS/News, UmBERTo ST vs MTL (`7.15e-07`); Stereotype/News, Qwen 7B vs Qwen 14B (`2.79e-07`). Le tabelle LaTeX riportano p-value grezzo, corretto e decisione a `alpha=0.05`.
- **VALUTAZIONE**: la correzione riduce da 9 a 3 i risultati sotto 0,05: sei evidenze nominali di B4 non superano Holm. Per i tre confronti elencati si rifiuta l'ipotesi nulla di uguale probabilità di correttezza nella famiglia di test definita; ciò non prova una superiorità generale o causale e non riguarda le differenze di Macro-F1 di B3.

### Sintesi complessiva della Sezione B
- **La domanda a cui risponde la Sezione B**: le differenze nei punteggi sono abbastanza stabili da essere prese sul serio, oppure potrebbero dipendere da un seed o da quali esempi sono finiti nel test? Per rispondere, B1 misura la variabilità tra addestramenti; B2-B3 quella dovuta agli esempi del test; B4-B5 verificano se cambia anche la correttezza, tenendo conto dei molti confronti.
- **B1 — i risultati cambiano tra addestramenti?** La media ± deviazione standard sui tre seed serve a non giudicare un Transformer da una sola esecuzione. Su HS/News, per esempio, UmBERTo MTL fa `0.7357 ± 0.0078` e UmBERTo ST `0.6535 ± 0.0617`: in questo split MTL ha ottenuto Macro-F1 più alta e meno variabile.
- **B2-B3 — la differenza di Macro-F1 dipende dal campione di test?** Il bootstrap ricampiona gli stessi ID per entrambi i modelli, così il confronto resta appaiato. Dei 24 intervalli individuali al 95%, 13 escludono zero e 11 lo comprendono. Per HS/Twitter, UmBERTo ST supera Qwen 14B di `0.0666` Macro-F1 (intervallo `[0.0401, 0.0929]`); per UmBERTo ST vs MTL l'intervallo `[-0.0124, 0.0067]` comprende zero, quindi non chiarisce quale abbia Macro-F1 maggiore. I 13 intervalli sono segnali per quei confronti, ma non sono corretti per il fatto che ne sono stati esaminati 24.
- **B4-B5 — uno dei modelli indovina sistematicamente più esempi?** McNemar non confronta la Macro-F1: confronta, sugli stessi esempi, quante volte un modello è corretto mentre l'altro sbaglia. Prima della correzione, 9 test su 24 hanno p-value < `0.05`. Poiché fare molti test aumenta la possibilità di falsi positivi, B5 applica Holm all'intera famiglia: solo 3 confronti restano sotto `0.05`. La direzione dei conteggi è a favore di UmBERTo ST su HS/Twitter rispetto a Qwen 14B; di UmBERTo MTL su HS/News rispetto a ST; e di Qwen 14B su Stereotype/News rispetto a Qwen 7B.
- **Cosa possiamo concludere**: l'evidenza più prudente è che le prestazioni dipendono dal task e dallo split: non c'è un vincitore universale. Tre differenze nella correttezza resistono alla correzione per confronti multipli; le differenze di Macro-F1 segnalate dai 13 intervalli restano individuali e non corrette, quindi sono meno conclusive. Gli altri test non dimostrano che i modelli siano equivalenti: indicano solo che questa analisi non ha trovato evidenza sufficiente al livello scelto.
- **Limiti**: i confronti statistici coprono le sei coppie prioritarie, non ogni possibile coppia di modelli. McNemar usa il seed 42 come riferimento per i Transformer, mentre B1 e il bootstrap B2-B3 considerano i tre seed. Non era stata fissata una tesi direzionale globale prima dell'analisi. I test confrontano configurazioni e non isolano da soli la causa delle differenze: non autorizzano quindi a dire che una singola scelta (per esempio MTL o la dimensione del modello) abbia causato un miglioramento generale.
- **Rapporto aggregato**: `src/statistical_analysis.py` riunisce i dati B1 e i risultati B2-B5 in `results/tables/statistical_results.csv` e `results/tables/statistical_results.tex`, senza rifare i test né modificare i file sorgente.

#### Confronti statistici prioritari:
- UmBERTo Single-Task vs Multi-Task.
- UmBERTo MTL raw vs preprocessed.
- Qwen 7B vs Qwen 14B, entrambi Zero-shot.
- Minerva Zero-shot vs CoT.
- UmBERTo Single-Task vs Qwen 14B Zero-shot.
- SVM vs Qwen 14B Zero-shot.
**Output complessivo sezione B:** `src/statistical_analysis.py`, `results/tables/statistical_results.csv` e `results/tables/statistical_results.tex`.

---

# C — Analisi scientifica e Research Questions

### [x] C1 — Recuperare paper e risultati ufficiali HaSpeeDe-2
- **SIGNIFICATO / MOTIVO**: individuare il riferimento ufficiale della gara e gli studi successivi pertinenti, così da sapere quali risultati possono essere confrontati con i nostri e quali servono solo come contesto.
- **ASPETTATIVA / IPOTESI**: ci si aspettava di trovare classifiche separate per Hate Speech/Stereotype e Twitter/News, oltre a studi successivi su HaSpeeDe-2 con Transformer o LLM. Non era un test d'ipotesi sui modelli del progetto.
- **RISULTATO**: analizzati i quattro PDF EVALITA 2020 e i tre paper successivi in `docs/`. La classifica ufficiale riporta i massimi Macro-F1 di HS `0.8088` su Twitter e `0.7744` su News, e di Stereotype `0.7719` su Twitter e `0.7203` su News. Magnini et al. (2025) e Ghorbanpour et al. (2025) includono HaSpeeDe-2 per HS con benchmark/prompting; Grotti (2024) usa invece HaSpeeDe 2018 Facebook. Dettagli, citazioni e limiti sono in `docs/sota_evalita2020.md`.
- **VALUTAZIONE**: C1 è completato. Le fonti sono pertinenti, ma non autorizzano una classifica unica: i due studi LLM usano protocolli diversi dall'evaluation ufficiale e il paper di Grotti non è su HaSpeeDe-2. C2 dovrà confrontare i punteggi solo quando task, split, metrica e protocollo sono sufficientemente allineati.
### [x] C2 — Confrontare i risultati con lo stato dell'arte
- **SIGNIFICATO / MOTIVO**: confrontare i nostri risultati migliori con i massimi ufficiali EVALITA 2020 mantenendo separati Hate Speech/Stereotype e Twitter/News, perché questi sono quattro casi non fungibili.
- **ASPETTATIVA / IPOTESI**: ci si aspettava che UmBERTo fosse competitivo o superiore al baseline ufficiale su Twitter, dove il paper TheNorth osserva il vantaggio MTL, e che il dominio News facesse emergere un risultato più debole per il domain shift. Non era stata formulata un'ipotesi statistica sul confronto con i sistemi ufficiali, perché i risultati SOTA provengono da submission esterne non ripetute nello stesso esperimento.
- **RISULTATO**: creato lo script `src/compare_sota.py` e le tabelle `results/tables/sota_comparison.csv`, `.md`, `.tex`. Sul test Twitter, il miglior locale per Hate Speech è UmBERTo MTL con preprocess (`0.8159 ± 0.0069`, su media dei seed) contro `0.8088` di TheNorth_2, quindi `+0.0071`; per Stereotype è UmBERTo MTL (`0.7745 ± 0.0072`) contro `0.7719` di TheNorth_1, quindi `+0.0026`. Sul test News, per Hate Speech il miglior locale è UmBERTo MTL (`0.7357 ± 0.0078`) contro `0.7744` di CHILab_1, quindi `-0.0387`; per Stereotype è lo stesso UmBERTo MTL (`0.7067 ± 0.0194`) contro `0.7203` di CHILab_1, quindi `-0.0136`.
- **VALUTAZIONE**: i risultati locali superano i massimi ufficiali su entrambe le configurazioni Twitter, anche se il miglioramento è vicino alla scala di variabilità multi-seed. Sui test News restano sotto i massimi ufficiali, confermando qualitativamente un problema di trasferimento tra dominio; il confronto non prova superiorità o inferiorità statistica, perché non dispone delle predizioni dei team ufficiali. Il confronto è descrittivo e non usa i punteggi LLM, che verranno trattati separatamente nei passi successivi.
### [x] C3 — Analizzare Model Scaling
- **SIGNIFICATO / MOTIVO**: verificare se il passaggio da Qwen 7B a 14B migliora la rilevazione mantenendo invariata la strategia di prompting. Il confronto separa task e split perché una differenza media potrebbe mascherare regressioni su un dominio.
- **ASPETTATIVA / IPOTESI**: ci si aspettava che il modello più grande fosse almeno in parte superiore, coerentemente con il vantaggio dei modelli da 5–15B osservato nel benchmark successivo, ma senza assumere che il vantaggio fosse identico per Zero-shot, Few-shot e CoT.
- **RISULTATO**: creato `src/compare_qwen_scaling.py` e salvati `results/tables/qwen_scaling.csv`, `.md`, `.tex`. Le 18 differenze 14B meno 7B sono tutte positive. Sul Hate Speech i delta variano da `+0.0116` (Few-shot/Validation) a `+0.0638` (CoT/Validation); sul Stereotype da `+0.0205` (Zero-shot/Validation) a `+0.2132` (Zero-shot/News). Le configurazioni con il vantaggio più marcato sono Few-shot su Twitter (HS `+0.0396`, ST `+0.0780`) e i test News, soprattutto ST in Zero-shot (`+0.2132`) e CoT (`+0.1335`).
- **VALUTAZIONE**: l'ipotesi è supportata nelle configurazioni disponibili: il 14B supera il 7B in tutti i confronti task/split/strategia presenti. Tuttavia si tratta di risposte singole deterministiche di configurazioni locali, non di un campione di seed o run indipendenti; perciò il vantaggio descrittivo non viene presentato come significatività statistica. Il delta molto ampio su Stereotype/News in Zero-shot va interpretato con cautela e potrebbe dipendere dalla debole risposta del 7B più che da un miglioramento uniforme del 14B.
### [x] C4 — Analizzare Language Specialization
- **SIGNIFICATO / MOTIVO**: verificare se modelli italiani specializzati superino i modelli generalisti della stessa classe di dimensione quando il prompting, il task e lo split sono uguali.
- **ASPETTATIVA / IPOTESI**: ci si aspettava che Minerva e Velvet potessero offrire vantaggi sull'italiano, ma il vantaggio non era dato per scontato: una specializzazione linguistica può migliorare una strategia e peggiorarne un'altra.
- **RISULTATO**: creato `src/compare_language_specialization.py` e salvati `results/tables/language_specialization.csv`, `.md`, `.tex`. Il confronto contiene 36 righe: 18 per la coppia 7B (Qwen/Minerva) e 18 per la coppia 14B (Qwen/Velvet), su tre strategie, tre split e due task. Sulla coppia 7B, il modello italiano supera il generalista in 2 confronti su 18 (Minerva: 1 positivo su 9 HS e 1 su 9 ST); sulla coppia 14B, Velvet supera Qwen in 4 confronti su 18 (4 positivi su 9 HS e 0 su 9 ST). Il vantaggio positivo più ampio è Velvet su Qwen 14B per HS/Few-shot/News (`+0.1251`); il svantaggio più ampio è Minerva su Qwen 7B per HS/Zero-shot/Twitter (`-0.3831`).
- **VALUTAZIONE**: l'ipotesi di un vantaggio da specializzazione italiana non è supportata in modo uniforme. Minerva 7B è inferiore nel resto dei confronti 7B e il suo unico vantaggio su Stereotype è limitato a CoT/News (`+0.0590`); Velvet 14B è inferiore o pressoché equivalente nella maggioranza dei confronti, pur mostrando vantaggi isolati su HS a Twitter/Zero-shot, Validation/Few-shot e News/Few-shot/CoT. I risultati suggeriscono che lingua italiana e dimensione del modello non bastano da sole; prestazioni e limiti dipendono da strategia e split.
### [x] C5 — Analizzare Zero-shot vs Few-shot vs CoT
- **SIGNIFICATO / MOTIVO**: confrontare le strategie di prompting per ciascun LLM mantenendo invariati modello, task e split, così da distinguere il contributo degli esempi Few-shot e della catena di ragionamento CoT.
- **ASPETTATIVA / IPOTESI**: ci si aspettava che Few-shot potesse migliorare Zero-shot grazie agli esempi, mentre CoT poteva aiutare soprattutto le decisioni più complesse; non era garantito che portasse un vantaggio su tutti i modelli o task.
- **RISULTATO**: creato `src/compare_llm_prompting.py` e salvate le tabelle in `results/tables/llm_prompting_comparison.csv`, `.md`, `.tex`. La tabella contiene 24 righe, una per modello/split/task, con punteggi Zero-shot, Few-shot e CoT e i tre delta. Few-shot migliora Zero-shot in 13 dei 24 confronti complessivi; CoT migliora Zero-shot in 11. Per modello, Few-shot è positivo in tutti i 6 casi Minerva e in 4/6 Velvet, ma in solo 2/6 Qwen 7B e 1/6 Qwen 14B. CoT è positivo in 6/6 Minerva, 4/6 Velvet, 1/6 Qwen 7B e 0/6 Qwen 14B.
- **VALUTAZIONE**: l'ipotesi è fortemente supportata solo per Minerva 7B: sia Few-shot sia CoT migliorano ogni confronto Zero-shot, con il vantaggio CoT massimo sulla Validation HS (`+0.2615`). Qwen 7B/14B mostrano invece perdite ricorrenti soprattutto sul test News: il peggior Few-shot è Qwen 7B su HS/News (`-0.1753`) e il peggior CoT è Velvet su HS/Twitter (`-0.1026`). Velvet ottiene vantaggi Few-shot/CoT su alcuni split, ma CoT peggiora nettamente due uscite Twitter/HS e Validation/HS. Nessun vantaggio viene presentato come significativo statisticamente perché ogni configurazione LLM è una run singola deterministica.
### [x] C6 — Analizzare Single-Task vs Multi-Task Learning
- **SIGNIFICATO / MOTIVO**: verificare se condividere l'apprendimento tra Task A e Task B migliora o peggiora ciascun Transformer, mantenendo separati i tre split.
- **ASPETTATIVA / IPOTESI**: ci si aspettava che MTL potesse aiutare soprattutto Hate Speech su Twitter, coerentemente con il confronto TheNorth, ma non necessariamente sugli altri task o sul dominio News.
- **RISULTATO**: creato `src/compare_st_mtl.py` e salvati `results/tables/st_vs_mtl.csv`, `.md`, `.tex`. La tabella contiene 18 confronti MTL-ST. UmBERTo è positivo in 5/6 casi e BERT cased in 5/6; BERT uncased è positivo in 1/6. I vantaggi medi più rilevanti sono UmBERTo su News/HS (`+0.0822`) e BERT cased su News/ST (`+0.0551`); il peggior delta è BERT uncased su News/HS (`-0.0211`).
- **VALUTAZIONE**: l'ipotesi è supportata in modo parziale. UmBERTo migliora sia HS sia ST su Twitter (`+0.0028` e `+0.0147`) e riduce fortemente la instabilità HS su News (`std` da `0.0617` a `0.0078`), ma perde sull'ST di Validation (`-0.0121`). BERT cased migliora in cinque casi su sei e è positivo su tutti i test Twitter/News, anche se con differenze più contenute. BERT uncased mostra solo un vantaggio descrittivo su News/ST (`+0.0177`) ed è negativo negli altri cinque casi. I confronti appaiati restano necessari per stabilire se i delta osservati sono affidabili; il segno medio non prova da solo significatività.
### [x] C7 — Analizzare l'impatto del preprocessing
- **SIGNIFICATO / MOTIVO**: verificare se la normalizzazione sociale del testo migliora UmBERTo MTL rispetto alla configurazione raw, mantenendo separati task e split.
- **ASPETTATIVA / IPOTESI**: ci si aspettava un possibile vantaggio sul linguaggio informale Twitter, ma non era certo che la normalizzazione migliorasse anche News o Stereotype.
- **RISULTATO**: creato `src/compare_umberto_preprocessing.py` e salvati `results/tables/umberto_mtl_preprocessing.csv`, `.md`, `.tex`. Il confronto contiene 6 righe raw/preprocessed su Validation, Twitter e News per Hate Speech e Stereotype. Il preprocessing migliora HS su Validation (`+0.0014`) e Twitter (`+0.0028`) e peggiora tutti gli altri casi: ST Validation `-0.0039`, ST Twitter `-0.0059`, HS News `-0.0535`, ST News `-0.0229`.
- **VALUTAZIONE**: l'ipotesi è supportata solo per Hate Speech su Twitter/Validation, con vantaggi molto piccoli. La normalizzazione danneggia chiaramente entrambi i task sul test News e riduce leggermente Stereotype anche su Twitter/Validation. Il peggior effetto è HS News (`-0.0535`) con aumento della Std da `0.0078` a `0.0325`, quindi il preprocessing non migliora la robustezza cross-domain. Il confronto descrittivo non attribuisce causalità alla singola trasformazione e va integrato con i test appaiati esistenti.
### [x] C8 — Analizzare il Domain Shift
- **SIGNIFICATO / MOTIVO**: misurare la robustezza cross-domain con `Delta = News - Twitter`, mantenendo separati transformer supervisionati, modello LLM, strategia e task.
- **ASPETTATIVA / IPOTESI**: ci si aspettava che il passaggio da tweet a titoli News facesse diminuire Macro-F1 per la maggior parte dei modelli; valori vicini a zero indicavano maggiore robustezza.
- **RISULTATO**: creato `src/compute_domain_shift.py` e salvati `results/tables/domain_shift.csv`, `.md`, `.tex`. La tabella contiene i 14 shift Transformer (7 configurazioni × 2 task) e i 24 shift LLM (4 modelli × 3 strategie × 2 task). Tutti i 14 shift Transformer sono negativi; il minimo è UmBERTo ST/Stereotype (`-0.0601`) e il massimo degrado è BERT cased MTL/HS (`-0.2244`). Tra i LLM, 16/24 shift sono negativi: i shift positivi sono tutti dovuti a Minerva 7B (6/6) o casi isolati di Qwen 14B Zero-shot/ST e Velvet 14B CoT/HS.
- **VALUTAZIONE**: l'ipotesi del degrado cross-domain è confermata per tutti i Transformer supervisionati e nella maggior parte dei LLM. UmBERTo MTL è il Transformer più robusto in media tra le due task (`-0.0726`) rispetto a BERT cased MTL (`-0.1774`) e ST (`-0.1985`). Minerva 7B presenta shift positivi in tutte e 6 le configurazioni, ma su punteggi assoluti molto più bassi in molte impostazioni; ciò non equivale necessariamente a maggiore robustezza utile. Il peggiore shift LLM è Qwen 7B Few-shot/HS (`-0.2178`). Non esegue test statistici cross-domain.
### [x] C9 — Analizzare latenza, throughput e affidabilità
- **SIGNIFICATO / MOTIVO**: confrontare costo operativo e affidabilità dei quattro LLM nelle tre strategie e nei tre split.
- **ASPETTATIVA / IPOTESI**: ci si aspettava che i modelli più grandi fossero più lenti, che CoT aumentasse latenza e lunghezza, e che Minerva potesse avere più fallback/retry in base alla qualità delle risposte.
- **RISULTATO**: creato `src/analyze_llm_efficiency.py` e salvate le tabelle `results/tables/llm_efficiency.csv`, `.md`, `.tex` per tutti i 36 report. Qwen 7B/Minerva 7B mantengono circa 51–56 token/s e latenza media bassa (rispettivamente 0.5213 e 0.6479 s/campione nelle 9 run); Qwen 14B/Velvet 14B restano vicino a 13–15 token/s e latenza media superiore (2.2579 e 2.5965 s/campione). CoT aumenta chiaramente la latenza rispetto a Zero-shot/Few-shot. Su 36 run, 31 hanno fallback zero. Minerva CoT è il caso meno affidabile: fallback massimo 1.4252% su Twitter (`18/1263` fallimenti), 44 retry e 62 terminazioni per lunghezza; Velvet CoT ha fallback massimo 0.3959% su Twitter (24 retry, 29 terminazioni per lunghezza).
- **VALUTAZIONE**: l'ipotesi sul costo dei modelli più grandi è supportata: i 14B sono molto più lenti dei 7B. CoT aumenta latenza e produce la maggior parte dei problemi operativi, mentre Qwen 7B/14B registrano zero fallback e retry nelle 18 configurazioni considerate. Minerva 7B è veloce ma il CoT è fragile su Validation/Twitter; Velvet 14B è il più lento in media e presenta retry/fallback soprattutto in CoT Twitter. Il confronto dipende dalle condizioni hardware e Ollama registrate nei report e non è un benchmark indipendente.
### [x] C10 — Confrontare Fine-Tuning vs Prompting
- **SIGNIFICATO / MOTIVO**: confrontare il modello migliore in ciascuna famiglia (SVM, Transformer supervisionato, LLM con prompting) usando la validation per la selezione e i test ufficiali per la verifica.
- **ASPETTATIVA / IPOTESI**: ci si aspettava che fine-tuning e Transformer mantenessero un vantaggio sui prompt generali, mentre gli LLM potevano restare competitivi su configurazioni più semplici o fuori dominio.
- **RISULTATO**: creato `src/compare_finetuning_prompting.py` e salvate `results/tables/fine_tuning_vs_prompting.csv`, `.md`, `.tex`. La selezione usa la validation per Task A e Task B separatamente; i Transformer sono mediati sui seed 42/123/999. Sul Hate Speech, UmBERTo MTL prep domina Twitter (`0.8159`) mentre il Qwen 14B Zero-shot domina sui News (`0.7158`, contro SVM `0.7153` e UmBERTo `0.6822`). Sul Stereotype, UmBERTo ST guida Twitter (`0.7599`) mentre Qwen 14B Zero-shot guida News (`0.7426`, contro SVM `0.7296` e UmBERTo `0.6997`).
- **VALUTAZIONE**: l'ipotesi è supportata parzialmente: il fine-tuning supervisionato è più forte sul dominio Twitter per entrambi i task e soprattutto sui Transformer; il prompting Qwen 14B Zero-shot è migliore sul dominio News e supera la baseline SVM/ST in entrambi i task. La superiorità non è inferita come significatività: i test non sono confrontati statisticamente nella tabella C10 e i punteggi LLM sono run singole.


---

# D — Error Analysis linguistica

### [x] D1 — Individuare errori comuni tra modelli
- **SIGNIFICATO / MOTIVO**: confrontare due rappresentanti della famiglia supervisionata e del prompting — UmBERTo ST seed 42 e Qwen 14B Zero-shot — sulle stesse ID, distinguendo dove condividono il successo o l'errore.
- **ASPETTATIVA / IPOTESI**: ci si aspettava che una parte degli errori fosse condivisa da sistemi diversi, mentre i casi esclusivi potessero mostrare vantaggi complementari tra fine-tuning e prompting.
- **RISULTATO**: creato `src/analyze_common_errors.py` e salvati `results/tables/common_error_categories.csv`, `.md`, `.tex`; i conteggi coprono quattro categorie su entrambi i test ufficiali e task.
- **VALUTAZIONE**: i dati sono nella tabella. Twitter ha il vantaggio esclusivo più ampio del Transformer: 196/1263 su HS (`15.52%`) e 201/1263 su ST (`15.91%`), contro 113/1263 (`8.95%`) e 149/1263 (`11.80%`) per l'LLM. Su News HS l'LLM è esclusivamente corretto in 57 casi (`11.40%`) contro 36 (`7.20%`) del Transformer; su News ST i vantaggi esclusivi sono più vicini (51 Transformer contro 58 LLM). Entrambi sbagliano nello 9.42%/9.98% dei casi Twitter e nel 16.40%/11.00% dei casi News; ciò mostra errori condivisi rilevanti, soprattutto su News HS, ma non ne identifica la causa linguistica.
### [x] D2 — Analizzare sarcasmo e odio implicito
- **SIGNIFICATO / MOTIVO**: distinguere messaggi con possibili segnali di ironia/sarcasmo e hate speech positivo privo di insulti espliciti, per verificare se i due modelli falliscono in modo diverso.
- **ASPETTATIVA / IPOTESI**: ci si aspettava che i contenuti impliciti fossero più difficili da riconoscere, e che il prompting potesse beneficiare del testo completo più del Transformer supervisionato.
- **RISULTATO**: creato `src/analyze_sarcasm_implicit_hate.py` e prodotti `results/tables/implicit_sarcasm_analysis.csv`, `.md`, `.tex` e `implicit_sarcasm_examples.csv`. Due euristiche sono configurate nello script: virgolette/marker lessicali per possibili ironie e assenza di termini dispregiativi configurati su esempi con oro positivo per odio implicito.
- **VALUTAZIONE**: i conteggi descrivono soli pattern riproducibili, non causano la motivazione psicolinguistica né equivalgono a un giudizio umano. Tra i 513 casi Twitter HS senza termini dispregiativi ma oro positivo, il LLM supera il Transformer (470 contro 437 casi corretti), con entrambi errati in 20 casi; sui 483 casi equivalenti di ST il vantaggio è opposto ma ristretto (397 Transformer contro 388 LLM). Su News HS, l'euristica implicita comprende 149 casi: il Transformer ne corregge 33 (22.15%) e il LLM 70 (46.98%), con entrambi errati in 69 casi (46.31%). Questo è il segnale più netto: l'LLM gestisce meglio il hate implicito nel dominio News, pur fallendo quasi metà dei casi. Per i marker euristici di sarcasmo/ironia, Twitter HS/ST favorisce invece il Transformer (244/304 e 251/304 contro 219/304 e 226/304); su News HS/ST i conteggi sono più vicini (138/186 vs 130/186 e 142/186 vs 141/186). Le percentuali e gli esempi verranno letti con cautela e possono essere rivisti in D5.
### [x] D3 — Analizzare stereotipi e generalizzazioni
- **SIGNIFICATO / MOTIVO**: studiare insieme le due etichette binarie HS/ST, perché una predizione errata su una sola parte produce coppie discordanti come `(1,0)` o `(0,1)` e può rivelare generalizzazioni asimmetriche.
- **ASPETTATIVA / IPOTESI**: ci si aspettava che la combinazione `(1,1)` fosse più facile da riconoscere e che `(0,1)`/`(1,0)` fosse fonte di confusione, ma non è stata formulata un'ipotesi sul prevalere di un modello.
- **RISULTATO**: creato `src/analyze_stereotype_combinations.py` e salvati `results/tables/stereotype_label_combinations.csv`, `.md`, `.tex` e `stereotype_predicted_distributions.csv`. Lo script allinea per ID e confronta la coppia completa oro/predizione, oltre a separare le due celle discordanti della coppia.
- **VALUTAZIONE**: i risultati numerici sono nella tabella. Su Twitter entrambe le coppie estreme sono relativamente riconoscibili: `(0,0)` è esatta nell'72.78% per UmBERTo e 53.54% per Qwen, mentre `(1,1)` nell'81.21% e 78.08%; le coppie discordanti sono difficili, con `(0,1)` esatta al 27.78%/16.67% e `(1,0)` al 27.97%/39.16% (UmBERTo/Qwen). Su News il modello è quasi saturato sul `(0,0)` (93.13%/90.72%), ma collassa soprattutto su `(1,1)` (22.45%/33.33%) e mostra molta difficoltà su `(1,0)` per UmBERTo (5.88%, Qwen 32.35%) e su `(0,1)` per entrambi (35.71%/14.29%). Le distribuzioni predicted confermano un bias verso `(0,0)` su News: UmBERTo predice 375/500 `00` e solo 37/500 `11`, Qwen 333/500 `00` e 61/500 `11`, rispetto a 291/500 e 147/500 oro. Questo indica una perdita di sensibilità verso stereotipi/odio compresenti fuori dominio.
### [x] D4 — Analizzare citazioni e ambiguità linguistiche
- **SIGNIFICATO / MOTIVO**: verificare se testo riportato, negazioni e marker di incertezza sono associati a errori o vantaggi tra UmBERTo e Qwen.
- **ASPETTATIVA / IPOTESI**: ci si aspettava che citazioni e negazioni potessero invertire il valore affettivo apparente e rendere la classificazione più ambigua.
- **RISULTATO**: creato `src/analyze_quotes_negations.py` e prodotti `results/tables/quotes_negations_ambiguity.csv`, `.md`, `.tex` e `quotes_negations_ambiguity_examples.csv`.
- **VALUTAZIONE**: i marker sono euristici: virgolette/verbi dichiarativi, negazioni lessicali e termini di incertezza; non è stato fatto un parsing sintattico delle citazioni o della polarità delle negazioni. Gli esempi estratti sono candidati per D5. Sul Twitter UmBERTo supera Qwen nelle citazioni HS/ST (292/365 vs 266/365; 298/365 vs 272/365) e nelle negazioni HS/ST (476/601 vs 443/601; 467/601 vs 450/601). Su News la direzione si ribalta: Qwen supera UmBERTo nelle citazioni HS/ST (167/221 vs 158/221; 172/221 vs 168/221) e nelle negazioni HS/ST (39/54 vs 33/54; 49/54 vs 44/54). Gli esempi con ambiguita lessicale sono soli 39 su Twitter e 2 su News per task, quindi non consentono conclusioni robuste. Nel complesso i casi citati/negati risultano specialmente difficili sul doppio errore News-HS (citing 35/221, negation 12/54), mentre il vantaggio esclusivo di Qwen su News suggerisce che il prompting può distinguere meglio il testo riportato, ma serve D5 per verificare esempi specifici.
### [x] D5 — Selezionare esempi con criteri riproducibili
- **SIGNIFICATO / MOTIVO**: ridurre il numero di esempi a un campione leggibile mantenendo una composizione bilanciata tra successi condivisi, vantaggi esclusivi e doppi errori.
- **ASPETTATIVA / IPOTESI**: ci si aspettava che un campione stratificato rendesse visibili differenze tra modelli senza usare tutti i casi in modo selettivo.
- **RISULTATO**: creato `src/select_error_examples.py` e salvati `results/tables/selected_error_examples.csv`, `.md`, `.tex`. Seed fisso `42`; 10 esempi per categoria; 5 Twitter e 5 News dentro ogni categoria.
- **VALUTAZIONE**: il campione è riproducibile e bilanciato per disegno, non rappresentativo casuale dell'intera popolazione di errori. Verifica automatica: 40 righe totali, 10 in `both_correct`, 10 in `transformer_only_correct`, 10 in `llm_only_correct` e 10 in `both_wrong`; ogni categoria contiene 5 Twitter e 5 News. Questo supporta D6 e la successiva revisione qualitativa, ma i conteggi restano descrittivi.
### [x] D6 — Analizzare le spiegazioni generate dal CoT
- **SIGNIFICATO / MOTIVO**: verificare se le spiegazioni del Qwen 14B CoT sul campione D5 sono lexicalmente coerenti con la predizione HS rilevante.
- **ASPETTATIVA / IPOTESI**: ci si aspettava che molte spiegazioni contenessero marker coerenti con la predizione positiva/negativa, ma non che ogni spiegazione potesse essere classificata in modo affidabile da euristiche lessicali.
- **RISULTATO**: creato `src/analyze_cot_reasoning.py` e salvati `results/tables/cot_reasoning_analysis.csv`, `.md`, `.tex`. La classificazione usa le colonne CoT già presenti nei TSV e confronta la stance HS euristica con `pred_hs`.
- **VALUTAZIONE**: il file conserva il confronto esatto per ciascun ID del campione D5. Sul campione di 40 righe emergono 12 spiegazioni coerenti, 7 incoerenti, 21 ambigue e nessuna mancante secondo i marker lessicali. Il controllo è descrittivo, non una valutazione semantica completa: spiegazioni ambigue o prive di marker rimangono esplicitamente separate da quelle considerate coerenti o incoerenti. È stato creato anche `results/tables/error_analysis.csv`, che unisce campione D5, predizioni, CoT e coerenza.
**Output sezione D:** `results/tables/error_analysis.csv` e discussione qualitativa.

---

# E — Produzione e documentazione dei risultati

### [x] E1 — Creare tabelle comparative definitive
- **SIGNIFICATO / MOTIVO**: consolidare in tabelle definite i risultati supervisionati, prompting, letteratura, significatività ed efficienza, evitando che la relazione combini fonti e split non comparabili.
- **ASPETTATIVA / IPOTESI**: ci si aspettava una sintesi leggibile con i sistemi migliori per famiglia, i tre confronti Holm positivi e i limiti dei confronti cross-dataset.
- **RISULTATO**: creato `src/create_definitive_tables.py` e generati i CSV/Markdown/LaTeX consolidati in `results/tables/definitive_*`. La tabella principale contiene 24 righe: 6 SVM, 12 Transformer (due configurazioni selezionate per task) e 6 Qwen 14B Zero-shot. Sono separati tre confronti Holm significativi, cinque fonti letterarie e quattro riepiloghi di efficienza LLM.
- **VALUTAZIONE**: E1 completato. Le tabelle separano macro-F1, variabilità, letteratura, significatività ed efficienza; i confronti tra protocolli restano qualificati come non perfettamente comparabili.
### [x] E2 — Creare Heatmap delle Macro-F1
- **SIGNIFICATO / MOTIVO**: visualizzare in modo compatto Macro-F1 su Twitter/News e Hate Speech/Stereotype, confrontando famiglie e strategie.
- **ASPETTATIVA / IPOTESI**: ci si aspettava una heatmap che evidenziasse il vantaggio Twitter dei Transformer e il degrado News soprattutto nei modelli supervisionati.
- **RISULTATO**: creato `src/create_macro_f1_heatmap.py`, con matrice CSV e immagini PNG/PDF in `results/figures/`.
- **VALUTAZIONE**: la heatmap è descrittiva e usa medie su tre seed per i Transformer; gli LLM sono run singole, come indicato nelle celle di origine. Verificata una matrice 20×4 senza valori mancanti; il minimo è 0.3367 (Minerva 7B Zero-shot/Twitter HS) e il massimo è 0.8159 (UmBERTo MTL prep/Twitter HS).
### [x] E3 — Creare grafici con intervalli di confidenza
- **SIGNIFICATO / MOTIVO**: visualizzare robustezza e incertezza dei 24 confronti appaiati già calcolati, con intervalli bootstrap al 95% e riferimento allo zero.
- **ASPETTATIVA / IPOTESI**: ci si aspettava che confronti con intervalli lontani da zero corrispondessero ai principali esiti positivi/negativi della sezione B.
- **RISULTATO**: creato `src/create_forest_plot.py` e prodotti PNG/PDF, CSV e LaTeX.
- **VALUTAZIONE**: gli intervalli sono individuali e non corretti per confronti multipli; non sostituiscono Holm-McNemar, ma mostrano la sensibilità al campione. Verifica: 24 righe, nessun valore mancante e 13 intervalli escludono zero. Il delta più negativo è Minerva Zero-shot vs CoT su Twitter HS (`-0.2321`, CI `[-0.2634, -0.2007]`), mentre il più positivo è UmBERTo ST vs Qwen 14B Zero-shot su Twitter HS (`+0.0666`, CI `[+0.0401, +0.0929]`).
### [x] E4 — Creare grafici qualità vs latenza
- **SIGNIFICATO / MOTIVO**: visualizzare il trade-off tra qualità Macro-F1 e costo operativo per modello, strategia e split.
- **ASPETTATIVA / IPOTESI**: ci si aspettava che i 14B migliorassero la qualità a costo maggiore e che CoT facesse emergere la latenza più alta.
- **RISULTATO**: creato `src/create_quality_latency_plot.py` e generati CSV, PNG/PDF e LaTeX.
- **VALUTAZIONE**: il grafico combina qualità e latenza effettiva registrata; non normalizza hardware, quindi serve come confronto operativo locale. Verifica: 72 righe totali, 36 per task, nessun valore mancante. Latenza minima 0.2699 s/campione e massima 5.2086 s/campione; Macro-F1 va da 0.3367 a 0.7710.
### [x] E5 — Creare Confusion Matrix
- **SIGNIFICATO / MOTIVO**: mostrare il tipo di errore — falsi positivi e falsi negativi — per i modelli rappresentativi, oltre alla sola Macro-F1.
- **ASPETTATIVA / IPOTESI**: ci si aspettava che falsi negativi e falsi positivi differissero tra task/split e che la classe positiva fosse difficoltosa in News.
- **RISULTATO**: creato `src/create_confusion_matrices.py` e prodotti CSV/Markdown/LaTeX e quattro gruppi di quattro matrici PNG/PDF.
- **VALUTAZIONE**: le matrici sono allineate per ID e permettono di distinguere FP/FN. Accuracy è riportata come supporto, non come sostituto della Macro-F1. Su Twitter HS, UmBERTo ST riduce i FP rispetto a SVM (151 vs 233) e mantiene FN contenuti (81); Qwen 14B ha più FP (271) ma meno FN (44). Su News HS, UmBERTo MTL ha 100 FN e 4 FP, contro 137 FN/2 FP di UmBERTo ST e 93 FN/25 FP di Qwen; su News ST Qwen ha il minor FN (83) con 23 FP. Complessivamente sulle 16 matrici, i totals sono 534 FP/332 FN per Qwen, 569 FP/362 FN per SVM, 392 FP/351 FN per UmBERTo MTL e 361 FP/398 FN per UmBERTo ST: UmBERTo ST privilegia la precisione negativa su News HS, mentre Qwen tende a ridurre i FN in diversi casi.
### [x] E6 — Documentare i risultati principali
- **SIGNIFICATO / MOTIVO**: sintetizzare i risultati verificati in sezioni Results/Discussion pronte per essere integrate nella relazione.
- **ASPETTATIVA / IPOTESI**: ci si aspettava una bozza che separasse fatti osservati, interpretazioni e limiti senza introdurre conclusioni non supportate.
- **RISULTATO**: creato `docs/results_discussion.md` e `docs/results_discussion.tex`, con risposte su prestazioni, significatività, SOTA, error analysis e limiti.
- **VALUTAZIONE**: E6 completato. La bozza è basata sugli output esistenti e qualifica i confronti non perfettamente appaiati.

### [x] E7 — Preparare la legenda delle tabelle e la bibliografia
- **SIGNIFICATO / MOTIVO**: rendere interpretabili intestazioni, campi CSV, metriche e convenzioni delle tabelle; completare i riferimenti bibliografici richiesti per la relazione.
- **RISULTATO**: creata `docs/table_legend.md` con la legenda delle tabelle e dei campi prodotti; aggiunta `docs/references.bib` e inserite citazioni e bibliografia in `docs/results_discussion.tex`.
- **VALUTAZIONE**: E7 completa. Il deliverable `Riferimenti bibliografici` nella lista finale è completato e verificato tramite compilazione LaTeX.

---

# F — Stesura della relazione

La relazione finale deve superare 10 pagine e seguire l'ordine concordato. Si procede
un capitolo alla volta, verificando fonti, coerenza con i risultati esistenti e
compilazione LaTeX. Non si rifanno esperimenti per la sola stesura.

**Sincronizzazione di stesura**: dopo ogni capitolo aggiornare qui stato, file
LaTeX, fonti consultate, verifiche e prossimo passo; mantenere allineati citazioni,
nomenclatura delle tabelle e interpretazione dei risultati con gli artefatti già
verificati. Le bozze analitiche esistenti sono materiale sorgente, non capitoli
finali da copiare senza revisione.

**Regola di leggibilità esterna (obbligatoria per tutti i capitoli F1--F6)**:
non inserire mai nel testo della relazione o nelle caption LaTeX i codici
interni di processo (`A1..A4`, `B1..B5`, `C1..C10`, `D1..D6`, `E1..E7`, `F1..F6`)
né termini di lavorazione interna (`frammento`, `script`, `report JSON`, ecc.).
Sostituirli sempre con nomi descrittivi comprensibili a un lettore esterno
(es. *analisi multi-seed*, *test di McNemar con correzione di Holm-Bonferroni*,
*campione qualitativo bilanciato di 40 esempi*, *analisi euristica su sarcasmo e
odio implicito*) e usare riferimenti incrociati LaTeX espliciti (`\ref{...}`).

### [ ] F1 — Scrivere l'Introduzione
- **STATO**: IN ATTESA; verrà scritto dopo Risultati e Metodologia.
- **CONTENUTO PREVISTO**: contesto del rilevamento automatico di Hate Speech e stereotipi in italiano; problema affrontato; obiettivo e contributi del progetto; panoramica della relazione.
- **VINCOLO**: introdurre il confronto tra sistemi supervisionati e LLM senza anticipare come universali risultati validi solo per task o dominio specifici.

### [ ] F2 — Scrivere lo Stato dell'arte
- **STATO**: IN ATTESA DI F4; verrà scritto dopo Metodologia.
- **CONTENUTO PREVISTO**: HaSpeeDe-2/EVALITA, approcci supervisionati e Transformer italiani, prompting di LLM, risultati correlati e limiti di confrontabilità.
- **FONTI**: citare `docs/references.bib` e riusare criticamente la ricognizione `docs/sota_evalita2020.md`.

### [ ] F3 — Scrivere la Metodologia
- **STATO**: DA INIZIARE; prossimo passo, dopo il completamento di F4.
- **CONTENUTO PREVISTO**: dataset e split; definizione dei task; modelli, seed e prompting; metriche; protocolli di selezione su validation; analisi statistica ed error analysis.
- **VINCOLO**: distinguere chiaramente run singole LLM e risultati multi-seed Transformer; non selezionare configurazioni dai test.

### [x] F4 — Scrivere i Risultati
- **STATO**: COMPLETATO. Il capitolo sorgente è `docs/results_chapter.tex` e la verifica PDF è `docs/results_chapter.pdf` (24 pagine).
- **CONTENUTO PREVISTO**: aggregazione dei risultati, confronto fine-tuning/prompting, domain shift, analisi statistica e analisi degli errori, con tabelle e figure pertinenti.
- **FONTI DATI**: gli output verificati in `results/tables/`, `results/figures/` e la legenda `docs/table_legend.md`.
- **VINCOLO**: separare risultati osservati, interpretazione e limiti; i confronti cross-famiglia restano descrittivi quando manca un test statistico appropriato.

### [ ] F5 — Scrivere le Conclusioni
- **STATO**: IN ATTESA dei capitoli precedenti; verrà scritto per ultimo, dopo aver sintetizzato i risultati ottenuti.
- **CONTENUTO PREVISTO**: risposte alle domande di ricerca, implicazioni pratiche circoscritte ai dati, limiti e sviluppi futuri.

### [ ] F6 — Assemblare e verificare la relazione completa
- **STATO**: IN ATTESA DI F1-F5.
- **CONTENUTO PREVISTO**: sorgente LaTeX unico, bibliografia e riferimenti incrociati; controllo di compilazione, coerenza, lunghezza superiore a 10 pagine e uniformità di tabelle/caption.
- **PDF**: generare e conservare il PDF finale solo dopo l'assemblaggio; i PDF dei singoli capitoli sono verifiche temporanee.

---

# DELIVERABLE FINALI
- [x] Script di aggregazione dei risultati (`aggregate_results.py`, `all_results.csv`).
- [x] Script di analisi statistica (`src/compute_multiseed_metrics.py` [B1], paired bootstrap, McNemar, Holm-Bonferroni, `src/statistical_analysis.py`).
- [x] Script di generazione dei grafici e heatmap.
- [x] Tabelle CSV/LaTeX definitive.
- [x] Intervalli di confidenza e p-value corretti.
- [x] Confronto con la letteratura scientifica.
- [x] Error analysis linguistica (`error_analysis.csv`).
- [x] Grafici PNG e PDF.
- [x] Riferimenti bibliografici (`docs/references.bib`, citati in `docs/results_discussion.tex`).
- [x] Legenda delle tabelle e dei campi (`docs/table_legend.md`).
- [x] Analisi preparatoria dei risultati in `docs/results_discussion.tex` (da integrare nel capitolo Risultati della relazione; il PDF separato non è un deliverable).
- [ ] Relazione finale LaTeX completa, oltre 10 pagine (F1-F6).

---

# REGOLE METODOLOGICHE
- Non modificare il dataset.
- Non riaddestrare i modelli.
- Non modificare prompt, checkpoint o predizioni.
- Non selezionare configurazioni o seed sulla base delle prestazioni sul test set.
- Non utilizzare esperimenti preliminari nelle analisi definitive.
- Utilizzare Macro-F1 come metrica principale.
- Distinguere rigorosamente Hate Speech (`hs`) e Stereotype (`stereotype`).
- Distinguere significatività statistica e rilevanza pratica.
- Non attribuire causalità a semplici differenze osservate.
- Documentare le limitazioni del protocollo sperimentale.
