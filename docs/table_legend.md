# Legenda delle tabelle e dei campi

Questa guida descrive le tabelle generate in `results/tables/` e i relativi
campi CSV. I frammenti LaTeX sono quelli usati per la relazione; i CSV
mantengono nomi macchina in inglese per consentire analisi e join riproducibili.

## Convenzioni comuni

- **Task**: `Hate Speech` (`hs`) indica la classificazione di hate speech;
  `Stereotype` (`st`, `stereotype`) indica la classificazione di stereotipi.
  Le coppie `HS/ST` scrivono sempre prima l'etichetta Hate Speech e poi
  l'etichetta Stereotype: per esempio `10` significa HS=1, ST=0.
- **Split**: `Validation` serve alla selezione delle configurazioni;
  `Test Twitter` è il test in-domain; `Test News` è il test out-of-domain.
  `Combined` è la media aritmetica dei Macro-F1 dei due task, non un task
  addestrato separatamente.
- **Macro-F1**: media non pesata degli F1 delle classi. Valori più alti sono
  migliori. I risultati Transformer aggregati usano seed 42, 123 e 999; la
  deviazione standard è campionaria (`ddof=1`). Per run singole, la Std non è
  applicabile (`n/a` o trattino).
- **Delta / differenza**: salvo diversa indicazione è il primo valore indicato
  meno il secondo. Un delta positivo favorisce il primo modello/configurazione.
- **N / campioni**: numero di esempi effettivamente inclusi nel confronto o
  nell'euristica, non necessariamente la dimensione dell'intero dataset.
- **Intervallo CI 95%**: limiti percentile del paired bootstrap individuale;
  gli intervalli non sono corretti per confronti multipli. Zero indica nessuna
  differenza osservata tra i due modelli.
- **P-value**: `Exact p` è il p-value bilaterale esatto di McNemar;
  `Edwards p` applica la correzione di continuità. `Holm p` è il valore esatto
  corretto con Holm sulla famiglia di 24 test. `Reject` indica il rifiuto
  dell'ipotesi nulla alla soglia 0,05 dopo la correzione dichiarata.
- **Famiglia / modello / configurazione**: identificano rispettivamente la
  famiglia (SVM, Transformer, LLM), il modello e le sue impostazioni di
  addestramento o prompting. `ST` = Single-Task; `MTL` = Multi-Task; `prep` =
  preprocessing; `ZS` = Zero-shot; `CoT` = Chain-of-Thought.

## Risultati e confronti tra modelli

### [Aggregazione complessiva](../results/tables/all_results.md) — `all_results`

Una riga per famiglia, modello, strategia, split e task.

- `Famiglia` / `family`: SVM, Transformer o LLM.
- `Modello` / `model`: nome leggibile del modello.
- `Strategia` / `mode`: strategia LLM (Zero-shot, Few-shot, CoT); `-` per i
  sistemi non LLM.
- `Split` / `split`: Validation, Test Twitter o Test News.
- `Task` / `task`: Hate Speech, Stereotype o Combined.
- `Macro-F1` / `macro_f1`: punteggio Macro-F1.
- `Std` / `std`: deviazione standard campionaria tra seed, oppure non
  applicabile a una run singola.
- `Seed` / `seeds`: seed inclusi nella statistica; `-` per una run singola.

### [Risultati multi-seed](../results/tables/multiseed_analysis.md) —
`multiseed_analysis`

Tabelle separate per task, con una riga per configurazione e split.

- `Split`: validation o test.
- `Modello / Configurazione`: architettura e variante ST/MTL/preprocessing.
- `Seed 42`, `Seed 123`, `Seed 999`: Macro-F1 del singolo seed.
- `Media ± Std`: media e deviazione standard campionaria dei seed.
- `Best Seed (Score)`: seed con Macro-F1 più alto e il relativo punteggio.

### [Fine-tuning vs prompting](../results/tables/fine_tuning_vs_prompting.md) —
`fine_tuning_vs_prompting`

- `Famiglia`: SVM, Transformer o LLM.
- `Task`, `Split`: task e test set cui si riferisce il punteggio.
- `Sistema migliore da Validation`: sistema selezionato sulla validation
  all'interno della famiglia; il test non determina la selezione.
- `Validation Macro-F1`: punteggio usato per la selezione.
- `Test Macro-F1`: punteggio sullo split indicato.
- `Std test`: variabilità tra seed Transformer; `n/a` per run singole.

### [Confronto con SOTA](../results/tables/sota_comparison.md) —
`sota_comparison`

- `Task`, `Split`: task e dominio del test ufficiale.
- `Miglior configurazione locale` / `our_model`: migliore configurazione
  locale secondo la media sui seed.
- `Media ± Std (3 seed)` / `our_mean`, `our_std`: media e deviazione standard
  locale sui seed 42/123/999.
- `Seed 42`, `Seed 123`, `Seed 999`: punteggi per singolo seed.
- `SOTA ufficiale` / `official_macro_f1`: Macro-F1 massimo della classifica
  ufficiale.
- `Modello SOTA` / `official_team`: team associato al massimo ufficiale.
- `Delta locale - SOTA` / `delta`: media locale meno risultato SOTA; confronto
  descrittivo, non appaiato statisticamente.

### [Single-Task vs Multi-Task](../results/tables/st_vs_mtl.md) — `st_vs_mtl`

- `Modello`, `Split`, `Task`: backbone, dominio e task.
- `ST Media ± Std` / `st_mean`, `st_std`: media e variabilità Single-Task.
- `MTL Media ± Std` / `mtl_mean`, `mtl_std`: media e variabilità Multi-Task.
- `Delta MTL - ST` / `delta_mtl_minus_st`: differenza tra le medie MTL e ST.
- `seed_42_st`, `seed_123_st`, `seed_999_st`: singoli risultati ST.
- `seed_42_mtl`, `seed_123_mtl`, `seed_999_mtl`: singoli risultati MTL.

### [Preprocessing UmBERTo MTL](../results/tables/umberto_mtl_preprocessing.md) —
`umberto_mtl_preprocessing`

- `Split`, `Task`: dominio e task.
- `Raw Media ± Std` / `raw_mean`, `raw_std`: risultati senza preprocessing.
- `Preprocessed Media ± Std` / `prep_mean`, `prep_std`: risultati con
  preprocessing.
- `Delta Preprocessed - Raw` / `delta_preprocessed_minus_raw`: differenza tra
  le medie preprocessing e raw.
- `seed_42_raw`, `seed_123_raw`, `seed_999_raw` e
  `seed_42_preprocessed`, `seed_123_preprocessed`, `seed_999_preprocessed`:
  punteggi dei singoli seed nelle due condizioni.

### [Scaling Qwen](../results/tables/qwen_scaling.md) — `qwen_scaling`

- `Strategia`, `Split`, `Task`: prompting, dominio e task.
- `Qwen 7B` / `qwen_7b`, `Qwen 14B` / `qwen_14b`: Macro-F1 dei due modelli.
- `Delta 14B - 7B` / `delta_14_minus_7`: differenza di punteggio tra le
  dimensioni.

### [Specializzazione linguistica](../results/tables/language_specialization.md) —
`language_specialization`

- `Dimensione` / `size`: classe di grandezza confrontata (7B o 14B).
- `Strategia`, `Split`, `Task`: prompting, dominio e task.
- `Modello generalista` / `general_model`, `Modello italiano` /
  `italian_model`: sistemi appaiati per dimensione.
- `Generale` / `general_score`, `Italiano` / `italian_score`: rispettivi
  Macro-F1.
- `Delta italiano - generale` / `delta_italian_minus_general`: differenza tra
  i punteggi; un valore positivo favorisce il modello italiano.

### [Strategie di prompting](../results/tables/llm_prompting_comparison.md) —
`llm_prompting_comparison`

- `Modello`, `Split`, `Task`: LLM e condizione valutata.
- `Zero-shot` / `zero_shot`, `Few-shot` / `few_shot`, `CoT` / `cot`: Macro-F1
  delle tre strategie.
- `Few-shot - ZS` / `delta_few_minus_zero`: Few-shot meno Zero-shot.
- `CoT - ZS` / `delta_cot_minus_zero`: CoT meno Zero-shot.
- `CoT - Few-shot` / `delta_cot_minus_few`: CoT meno Few-shot.

### [Domain shift](../results/tables/domain_shift.md) — `domain_shift`

- `Famiglia`, `Modello`, `Strategia`, `Task`: sistema e condizione.
- `Twitter` / `twitter_mean`, `News` / `news_mean`: Macro-F1 nei due domini.
- `Delta News - Twitter` / `domain_shift_news_minus_twitter`: News meno
  Twitter; valori negativi indicano calo sul dominio News.
- `seed_std_twitter`, `seed_std_news`: deviazione standard tra seed nei due
  domini; vuota quando non applicabile.

### [Efficienza LLM](../results/tables/llm_efficiency.md) — `llm_efficiency`

- `Modello`, `Strategia`, `Split`: configurazione e dataset.
- `Campioni` / `samples`: esempi valutati.
- `Latenza s/campione` / `latency_sec_per_sample`: latenza media per campione,
  in secondi.
- `Token/s` / `tokens_per_sec`: velocità di generazione registrata da Ollama.
- `Validità` / `valid_rate`: quota di output validi, escludendo i fallback.
- `Fallback` / `fallback_rate`: quota di output completati con fallback.
- `Retry` / `retry_count`: numero totale di tentativi aggiuntivi.
- `Length stop` / `length_terminated_attempts`: tentativi terminati per limite
  di lunghezza.
- `Context warning` / `context_warnings`: avvisi relativi al budget di contesto.
- Campi CSV aggiuntivi: `valid_count` e `failed_count` sono conteggi di output;
  `retried_samples` conta campioni ritentati; `context_unknown` conta tentativi
  per cui il budget di contesto non è determinabile; `model_key` è l'identificatore
  interno del modello.

### [Heatmap Macro-F1](../results/tables/macro_f1_heatmap.csv) —
`macro_f1_heatmap`

- `Model`: sistema.
- `Test Twitter - Hate Speech`, `Test Twitter - Stereotype`,
  `Test News - Hate Speech`, `Test News - Stereotype`: Macro-F1 nelle quattro
  combinazioni task/dominio. Il risultato grafico è in
  `results/figures/macro_f1_heatmap.pdf` e `.png`; non esiste un frammento
  tabellare LaTeX separato per questa heatmap.

### [Qualità e latenza](../results/tables/quality_latency.csv) —
`quality_latency`

Il CSV alimenta il grafico qualità/latency; `quality_latency.tex` include la
figura, non una tabella.

- `model`, `mode`, `split`, `task`: modello, strategia, dominio e task.
- `macro_f1`: qualità predittiva.
- `latency`: latenza media per campione in secondi, rappresentata su asse
  logaritmico.
- `valid_rate`, `fallback_rate`: quota di output validi e quota di fallback.

## Analisi statistica

### [Paired bootstrap](../results/tables/paired_bootstrap_summary.tex) —
`paired_bootstrap_summary` e `paired_bootstrap_samples`

- `split`, `task`, `comparison`: dominio, task e nome del confronto.
- `model_a`, `model_b`: sistemi appaiati; il delta è A meno B.
- `n_samples`: esempi appaiati.
- `iterations`, `seed`: numero di ricampionamenti e seme casuale.
- `model_a_macro_f1`, `model_b_macro_f1`: Macro-F1 osservati dei sistemi.
- `observed_delta_macro_f1`: differenza osservata A-B.
- `bootstrap_mean_delta_macro_f1`: media delle differenze nei campioni bootstrap.
- Nel CSV `paired_bootstrap_samples`, `replicate` identifica il ricampionamento
  e `delta_macro_f1` è il suo delta A-B.

### [Intervalli bootstrap](../results/tables/paired_bootstrap_ci.tex) —
`paired_bootstrap_ci` e `bootstrap_forest_plot`

- `observed_delta_macro_f1` / `Delta (A-B)`: delta Macro-F1 osservato A-B.
- `ci95_lower` / `CI 95% lower`, `ci95_upper` / `CI 95% upper`: limiti
  inferiore e superiore dell'intervallo percentile individuale al 95%.
- `interval_type`: metodo/tipo di intervallo registrato.
- `iterations`, `seed`: numero di ricampionamenti e seed bootstrap.
- `split`, `task`, `comparison`, `model_a`, `model_b`: descrivono il confronto.
- Nel forest plot le righe sono ordinate per confronto; la linea verticale a
  zero rappresenta nessuna differenza.

### [McNemar e correzione di Holm](../results/tables/mcnemar_results.tex) e
[risultati Holm](../results/tables/holm_correction_results.tex)

- `comparison`, `model_a`, `model_b`: sistemi confrontati sulle stesse predizioni.
- `b` / `discordant_a_only_correct`: casi in cui A è corretto e B errato.
- `c` / `discordant_b_only_correct`: casi in cui B è corretto e A errato.
- `n_discordant`: `b + c`; casi in cui i modelli differiscono in correttezza.
- `n_samples`: totale dei campioni appaiati.
- `correctness_delta_a_minus_b`: differenza nel numero di casi corretti A-B.
- `exact_p_value`: p-value bilaterale esatto McNemar, non corretto.
- `edwards_statistic`, `edwards_p_value`: statistica e p-value McNemar con
  correzione di continuità Edwards.
- `holm_adjusted_p_value`, `holm_reject_at_005`, `holm_alpha`,
  `holm_family_size`: p-value corretto, decisione a 0,05, soglia e numero di
  test nella famiglia.
- `seed_reference`: seed usato per le predizioni del confronto.
- `model_a_prediction_file`, `model_b_prediction_file`: sorgenti delle
  predizioni appaiate.
- `split`, `task`: test set e task. Le tabelle Holm applicano la correzione
  alle 24 ipotesi McNemar come unica famiglia.

### [Risultati statistici consolidati](../results/tables/statistical_results.tex)

Comprende sei tabelle: tre per Hate Speech e tre per Stereotype.

1. **Multi-seed**: `Split`, `Configuration`, punteggi seed 42/123/999,
   `Mean ± SD` e `Best seed`.
2. **Confronti bootstrap**: `Comparison`, `F1_A`, `F1_B`, `Delta_obs`,
   `CI lower`, `CI upper`.
3. **McNemar/Holm**: `Comparison`, `b`, `c`, `Exact p`, `Edwards p`,
   `Holm p`, `Reject?`.

I significati sono quelli definiti nelle sezioni multi-seed, paired bootstrap e
McNemar sopra.

### [Tabelle comparative definitive](../results/tables/definitive_comparisons.md)

Il Markdown/LaTeX e i CSV comprendono quattro tabelle:

1. **Risultati principali** (`definitive_main_results.csv`): `family`,
   `configuration`, `split`, `task`, `macro_f1`, `std`.
2. **Confronti statistici** (`definitive_statistical_results.csv`): `split`,
   `task`, `comparison`, `exact_p`, `holm_adjusted_p`, `holm_reject`.
3. **Letteratura** (`definitive_literature_results.csv`): `source` identifica
   la fonte; `type` la categoria della fonte; `task` il compito trattato;
   `protocol` descrive dati/split/metodo; `reference` riporta risultato o
   riferimento; `comparability` chiarisce se il confronto è diretto o solo
   descrittivo.
4. **Efficienza aggregata** (`definitive_efficiency_results.csv`): `model`,
   `mean_latency_s`, `mean_tokens_per_s`, `min_valid_rate`,
   `max_fallback_rate`, `total_retries`, `total_length_stops` sono,
   rispettivamente, modello, latenza media, throughput medio, validità minima,
   fallback massimo, retry complessivi e terminazioni per lunghezza.

## Error analysis

### [Errori comuni](../results/tables/common_error_categories.md) —
`common_error_categories`

- `Split`, `Task`, `Campioni` / `n_samples`: dominio, task e numero di esempi.
- `Entrambi corretti` / `both_correct`: entrambi i modelli corretti.
- `Solo Transformer corretto` / `transformer_only_correct`: Transformer corretto,
  LLM errato.
- `Solo LLM corretto` / `llm_only_correct`: LLM corretto, Transformer errato.
- `Entrambi errati` / `both_wrong`: nessun modello corretto.
- I campi `*_pct` sono le rispettive quote sul totale `n_samples`.

### [Matrici di confusione](../results/tables/confusion_matrices.md) —
`confusion_matrices`

- `Split`, `Task`, `Modello`: contesto e sistema valutato.
- `TN`: veri negativi; `FP`: falsi positivi; `FN`: falsi negativi;
  `TP`: veri positivi.
- `N` / `n_samples`: totale dei casi.
- `Accuracy`: quota totale di predizioni corrette `(TN + TP) / N`.

### [Sarcasmo e hate implicito](../results/tables/implicit_sarcasm_analysis.md) —
`implicit_sarcasm_analysis` e `implicit_sarcasm_examples`

- `Split`, `Task`: dominio e compito.
- `Euristica` / `cue`: pattern lessicale applicato; non è un'etichetta umana.
- `N` / `n`: esempi che corrispondono al pattern.
- `Oro positivo` / `gold_positive`, `Oro negativo` / `gold_negative`: conteggi
  delle etichette positive e negative nell'insieme selezionato.
- `Transformer corretti`, `LLM corretti`: predizioni corrette per ciascun modello.
- `Entrambi errati`, `Solo Transformer`, `Solo LLM`: conteggi di errori condivisi
  e casi corretti in esclusiva.
- Nel CSV degli esempi, `id`, `text`, `gold`, `transformer_pred`, `llm_pred`,
  `transformer_correct`, `llm_correct` riportano rispettivamente ID, testo,
  etichetta gold, predizioni e correttezza per modello.

### [Citazioni, negazioni e ambiguità](../results/tables/quotes_negations_ambiguity.md) —
`quotes_negations_ambiguity` e relativo CSV degli esempi

I campi aggregati hanno le stesse definizioni della tabella precedente. `cue`
identifica `possible_quotation`, `negation` o `ambiguity_marker`. Nel file
`quotes_negations_ambiguity_examples.csv`, `id` e `text` identificano l'esempio;
`gold`, `transformer_pred`, `llm_pred` sono etichetta e predizioni; i campi
`*_correct` indicano se ciascuna predizione coincide con gold.

### [Combinazioni Hate Speech/Stereotype](../results/tables/stereotype_label_combinations.md) —
`stereotype_label_combinations` e `stereotype_predicted_distributions`

- `gold_hs_st`: coppia gold nell'ordine HS/ST (`00`, `01`, `10`, `11`).
- `n_samples`: casi con quella coppia gold.
- `transformer_exact`, `llm_exact`: conteggi e percentuali per cui il modello
  predice correttamente entrambe le etichette.
- `both_correct`, `transformer_only`, `llm_only`, `both_wrong`: conteggi in cui
  entrambi, solo Transformer, solo LLM o nessuno predice correttamente la coppia.
- Nel file delle distribuzioni, `model` è il modello; `00`, `01`, `10`, `11`
  sono conteggi delle coppie predette; `n_samples` è il totale.

### [Esempi qualitativi](../results/tables/selected_error_examples.md) —
`selected_error_examples` e `error_analysis.csv`

- `rank`: ordine riproducibile nel campione.
- `id`, `split_key`, `text`: identificatore, chiave split e testo.
- `category`: `both_correct`, `transformer_only_correct`,
  `llm_only_correct` o `both_wrong`, valutando la coppia HS/ST completa.
- `gold_hs`, `gold_stereotype`: etichette gold.
- `transformer_hs`, `transformer_stereotype`, `llm_hs`, `llm_stereotype`:
  predizioni dei due modelli.
- Nella tabella, le coppie `Gold`, `UmBERTo`, `Qwen` sono sempre nell'ordine
  Hate Speech/Stereotype.
- `error_analysis.csv` aggiunge `cot_pred_hs_st`, `cot_reasoning_hs_stance`,
  `coherence` e `reasoning`: coppia predetta dal CoT, stance HS estratta
  dall'euristica, categoria di coerenza e spiegazione testuale.

### [Coerenza CoT](../results/tables/cot_reasoning_analysis.md) —
`cot_reasoning_analysis`

- Prima tabella: `Coerenza` e `N` sono categoria euristica e numero di esempi.
- Seconda tabella: `Rank`, `Split`, `Categoria` descrivono il campione;
  `Gold (Hate Speech/Stereotype)` e `CoT prediction (Hate Speech/Stereotype)`
  sono coppie nell'ordine HS/ST; `Hate Speech stance` è la stance estratta;
  `Coerenza` è `coherent`, `incoherent`, `ambiguous` o `missing`.
- Nel CSV `id` identifica l'esempio e `reasoning` contiene la spiegazione CoT.
  Le categorie sono euristiche lessicali, non un giudizio semantico umano.

## Riferimenti bibliografici

La bibliografia del documento LaTeX è mantenuta in
[`references.bib`](references.bib) e inclusa in
[`results_discussion.tex`](results_discussion.tex). Le citazioni descrivono le
fonti ufficiali HaSpeeDe-2/EVALITA, il report TheNorth, gli studi successivi
su prompting e la fonte metodologica sul corpus HaSpeeDe 2018.
