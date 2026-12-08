# WORKLOG & STATO DELL'ARTE — NLP HaSpeeDe-2

> **MEMORIA CONDIVISA PER LA COLLABORAZIONE MULTI-ASSISTENTE (GitHub Copilot & Cline)**

---

## 🚨 STATO CORRENTE DEL LAVORO
- **PROSSIMO PASSO DA ESEGUIRE**: `[ ] Da concordare (Sezione B completata; A4 e le fasi C-E sono ancora aperte)`
- **ULTIMO PASSO COMPLETATO**: `[x] Consolidare i risultati della Sezione B`
  - *Script*: `src/statistical_analysis.py`
  - *Output prodotti*: `results/tables/statistical_results.csv` (66 righe) e `results/tables/statistical_results.tex` (6 tabelle).
  - *Contenuto*: risultati B1 descrittivi e confronti B2-B5 riuniti; controllata la corrispondenza dei valori tra CSV e LaTeX.
  - *Integrità*: letti i report e le tabelle esistenti; nessun JSON/TSV originale modificato.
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

### [ ] A4 — Aggregare risultati LLM, Transformer e SVM
Creare uno script Python che legga automaticamente i report JSON definitivi e produca una tabella complessiva dei risultati.
**Output:** `aggregate_results.py` e `all_results.csv`.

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

### [ ] C1 — Recuperare paper e risultati ufficiali HaSpeeDe-2
Recuperare paper introduttivo EVALITA 2020, classifiche ufficiali e studi successivi.
### [ ] C2 — Confrontare i risultati con lo stato dell'arte
Tabella comparativa SOTA EVALITA 2020 vs risultati nostri.
### [ ] C3 — Analizzare Model Scaling
Qwen 7B vs 14B a parità di prompting (Zero-shot, Few-shot, CoT).
### [ ] C4 — Analizzare Language Specialization
Qwen 7B vs Minerva 7B; Qwen 14B vs Velvet 14B.
### [ ] C5 — Analizzare Zero-shot vs Few-shot vs CoT
Confronto strategie di prompting per ciascun LLM.
### [ ] C6 — Analizzare Single-Task vs Multi-Task Learning
ST vs MTL per UmBERTo, BERT cased, BERT uncased (media ± std).
### [ ] C7 — Analizzare l'impatto del preprocessing
UmBERTo MTL raw vs preprocessed (ablation study).
### [ ] C8 — Analizzare il Domain Shift
Delta Macro-F1 = News - Tweets (robustezza cross-domain).
### [ ] C9 — Analizzare latenza, throughput e affidabilità
Latenza, token/s, retry, fallback da report LLM.
### [ ] C10 — Confrontare Fine-Tuning vs Prompting
Confronto centrale: SVM vs Transformer vs LLM migliori da validation.


---

# D — Error Analysis linguistica

### [ ] D1 — Individuare errori comuni tra modelli
Allineare predizioni per ID: condivisi, esclusivi Transformer, esclusivi LLM, entrambi errati.
### [ ] D2 — Analizzare sarcasmo e odio implicito
Discriminazione senza insulti espliciti, ironia, insinuazioni.
### [ ] D3 — Analizzare stereotipi e generalizzazioni
Studio combinazioni label (0,0), (0,1), (1,0), (1,1).
### [ ] D4 — Analizzare citazioni e ambiguità linguistiche
Presenza di parole offensive vs effettivo hate speech, negazioni, contesti.
### [ ] D5 — Selezionare esempi con criteri riproducibili
Campione di 40 testi bilanciati e selezionati con seed fisso.
### [ ] D6 — Analizzare le spiegazioni generate dal CoT
Coerenza spiegazioni LLM con classificazione effettiva.
**Output sezione D:** `error_analysis.csv` e discussione qualitativa.

---

# E — Produzione e documentazione dei risultati

### [ ] E1 — Creare tabelle comparative definitive
Tabelle supervisionati (media ± std), LLM, letterature, statistica, efficienza.
### [ ] E2 — Creare Heatmap delle Macro-F1
Heatmap modelli vs (Tweets HS, Tweets ST, News HS, News ST).
### [ ] E3 — Creare grafici con intervalli di confidenza
Forest plot con intervalli bootstrap e linea sullo zero.
### [ ] E4 — Creare grafici qualità vs latenza
Scatter plot Macro-F1 vs latenza con scala logaritmica.
### [ ] E5 — Creare Confusion Matrix
Confusion matrix per modelli di riferimento sui due task e due test set.
### [ ] E6 — Documentare i risultati principali
Stesura sezioni Results e Discussion della relazione.

---

# DELIVERABLE FINALI
- [ ] Script di aggregazione dei risultati (`aggregate_results.py`, `all_results.csv`).
- [x] Script di analisi statistica (`src/compute_multiseed_metrics.py` [B1], paired bootstrap, McNemar, Holm-Bonferroni, `src/statistical_analysis.py`).
- [ ] Script di generazione dei grafici e heatmap.
- [ ] Tabelle CSV/LaTeX definitive.
- [x] Intervalli di confidenza e p-value corretti.
- [ ] Confronto con la letteratura scientifica.
- [ ] Error analysis linguistica (`error_analysis.csv`).
- [ ] Grafici PNG e PDF.
- [ ] Riferimenti bibliografici.
- [ ] Bozza delle sezioni Results e Discussion.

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
