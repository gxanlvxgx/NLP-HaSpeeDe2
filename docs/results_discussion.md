# Risultati e discussione

## 1. Risultati sperimentali

### 1.1 Prestazioni sui test ufficiali

Le configurazioni supervisionate sono valutate con tre seed (42, 123, 999) e i punteggi Transformer riportati di seguito sono medie Macro-F1 con deviazione standard campionaria. SVM e LLM sono report deterministici o a singola esecuzione locale.

Sul test Twitter, UmBERTo Multi-Task con preprocessing ottiene il miglior risultato su Hate Speech con `0.8159 ± 0.0069`. Sul Stereotype, il miglior Transformer è UmBERTo Multi-Task con `0.7745 ± 0.0072`. Sul test News, UmBERTo Multi-Task è il miglior Transformer su entrambi i task: Hate Speech `0.7357 ± 0.0078` e Stereotype `0.7067 ± 0.0194`.

La baseline SVM raggiunge `0.7365` Macro-F1 per Hate Speech e `0.7062` per Stereotype su Twitter; su News ottiene `0.7153` e `0.7296`. Tra gli LLM, Qwen 14B Zero-shot è la configurazione selezionata sulla validation per entrambi i task. Il suo punteggio su Twitter è `0.7436` per Hate Speech e `0.7410` per Stereotype; su News è `0.7158` e `0.7426`.

La selezione per famiglia mostra due vantaggi Transformer chiari su Twitter:
UmBERTo MTL prep su Hate Speech (`0.8159`) e UmBERTo ST su Stereotype (`0.7599`).
Su News, invece, Qwen 14B Zero-shot è superiore nella selezione per famiglia su
Hate Speech (`0.7158` contro `0.6822`) e Stereotype (`0.7426` contro `0.6997`).

### 1.2 Confronto con EVALITA 2020

Il confronto descrittivo con i massimi ufficiali mantiene separati task e dominio. Su Twitter, il miglior risultato locale supera il massimo EVALITA per Hate Speech (`0.8159` contro `0.8088`, delta `+0.0071`) e per Stereotype (`0.7745` contro `0.7719`, delta `+0.0026`). Su News, i migliori locali restano sotto i riferimenti ufficiali: Hate Speech `0.7357` contro `0.7744` (`-0.0387`) e Stereotype `0.7067` contro `0.7203` (`-0.0136`).

Questi delta non costituiscono una prova statistica di superiorità o inferiorità rispetto ai team EVALITA, perché i sistemi ufficiali non sono stati ripetuti nello stesso protocollo sperimentale con predizioni per-sample disponibili.

### 1.3 Analisi statistica

Il paired bootstrap su 2.000 ricampionamenti include 24 confronti prioritari. Tredici intervalli individuali al 95% escludono zero. Gli intervalli mostrano che:

- UmBERTo ST supera Qwen 14B Zero-shot su Twitter Hate Speech, con delta `+0.0666` e CI `[+0.0401, +0.0929]`.
- UmBERTo MTL supera UmBERTo ST su News Hate Speech, con intervallo esclusivo dello zero.
- Minerva 7B CoT migliora Minerva 7B Zero-shot in modo ampio su diversi split, ma il confronto è accompagnato da problemi di fallback e terminazioni per lunghezza.

Dopo Holm-Bonferroni sulle 24 p-value McNemar, restano significativi tre confronti:

1. UmBERTo ST vs Qwen 14B Zero-shot su Twitter Hate Speech (`p_Holm = 5.963e-05`);
2. UmBERTo ST vs UmBERTo MTL su News Hate Speech (`p_Holm = 7.149e-07`);
3. Qwen 7B Zero-shot vs Qwen 14B Zero-shot su News Stereotype (`p_Holm = 2.794e-07`).

Gli intervalli e i test correggono solo i confronti disponibili: non dimostrano superiorità universale tra famiglie.

### 1.4 Prompting, scaling e specializzazione

In tutte le 18 coppie disponibili, Qwen 14B supera Qwen 7B nella Macro-F1 a parità di strategia. Tuttavia il vantaggio dipende dalla configurazione: è più marcato su Few-shot Twitter Stereotype (`+0.0780`) e News Stereotype in Zero-shot (`+0.2132`).

Il confronto tra modelli italiani e generalisti non mostra un vantaggio uniforme della specializzazione. Minerva 7B supera Qwen 7B in 2/18 configurazioni; Velvet 14B supera Qwen 14B in 4/18. Il vantaggio positivo più ampio è Velvet su HS News Few-shot (`+0.1251`). I risultati suggeriscono che la dimensione del modello e la strategia di prompting influenzino il risultato più della sola specializzazione italiana.

Few-shot migliora Zero-shot in 13/24 confronti; CoT migliora Zero-shot in 11/24. Minerva 7B è l'unico modello per cui Few-shot e CoT migliorano tutti i sei confronti Zero-shot disponibili.

### 1.5 Single-Task, Multi-Task e preprocessing

UmBERTo è positivo in 5/6 confronti MTL-ST, BERT cased in 5/6 e BERT uncased in 1/6. Il vantaggio più ampio è UmBERTo News Hate Speech (`+0.0822`). MTL riduce fortemente la variabilità di UmBERTo su News HS (Std da `0.0617` a `0.0078`).

La normalizzazione testuale applicata a UmBERTo MTL migliora HS Validation (`+0.0014`) e Twitter (`+0.0028`), ma peggiora tutti gli altri quattro casi. Il danno maggiore è su News HS (`-0.0535`) e aumenta la Std da `0.0078` a `0.0325`. Il preprocessing non è quindi una soluzione stabile di cross-domain.

### 1.6 Robustezza fuori dominio

Tutti i 14 shift Transformer News-Twitter sono negativi. UmBERTo MTL ha lo shift medio più contenuto (`-0.0726`) rispetto a BERT cased MTL `-0.1774` e BERT cased ST `-0.1985`. Tra gli LLM, 16/24 shift sono negativi; Minerva 7B presenta shift positivi in tutte le configurazioni, ma su prestazioni assolute spesso basse. Il peggior shift LLM è Qwen 7B Few-shot Hate Speech (`-0.2178`).

### 1.7 Error analysis

Dall'allineamento per ID tra UmBERTo ST seed 42 e Qwen 14B Zero-shot emerge che su Twitter il Transformer è esclusivamente corretto in `196/1263` casi HS e `201/1263` ST, contro `113/1263` e `149/1263` per il prompting. Su News HS, il vantaggio esclusivo passa al LLM (`57/500` contro `36/500`). Entrambi sbagliano in `82/500` News HS e `55/500` News ST.

L'euristica sull'hate implicito mostra che su News HS il LLM correttamente riconosce 70/149 casi contro 33/149 del Transformer. Entrambi sbagliano 69/149 casi. Le euristiche su citazioni, negazioni e ambiguità sono descrittive e non sostituiscono una revisione umana.

L'analisi delle coppie HS/ST mostra forti difficoltà sulle celle discordanti e fuori dominio. Su News, `(1,1)` è esatto solo nel `22.45%` per UmBERTo e nel `33.33%` per Qwen; `(0,0)` è corretto nel `93.13%` e `90.72%`. Le predizioni mostrano quindi un forte bias verso `(0,0)` su News.

Le confusion matrix confermano questo comportamento. Su News HS, UmBERTo MTL ha 100 FN e 4 FP; UmBERTo ST ha 137 FN e 2 FP. Qwen Zero-shot ha 93 FN e 25 FP. Sul test Twitter HS, UmBERTo ST riduce i falsi positivi rispetto a SVM ma Qwen riduce i falsi negativi.

Nel campione qualitativo bilanciato di 40 esempi, 12 delle 40 spiegazioni CoT sono coerenti con la predizione HS secondo l'euristica lessicale, 7 incoerenti, 21 ambigue e nessuna mancante.

## 2. Discussione

### 2.1 Fine-tuning contro prompting

I dati indicano che il fine-tuning supervisionato mantiene un vantaggio sul dominio Twitter, coerente con lo sviluppo su dati social dello stesso tipo. Il risultato più forte è UmBERTo MTL prep su Twitter HS (`0.8159`). Anche sul Stereotype Twitter, UmBERTo ST raggiunge `0.7599` come miglior sistema fine-tuned considerato nella selezione per famiglia.

Sul dominio News il quadro cambia: il prompting Qwen 14B Zero-shot ottiene `0.7158` su HS e `0.7426` su Stereotype, superando i punteggi dei Transformer nel confronto per famiglia. Questo vantaggio non deve essere interpretato come effetto causale del prompting, perché i due approcci hanno architetture, dati di addestramento e protocolli diversi.

La validazione dovrebbe usare una strategia conservativa: il modello migliore va selezionato su validation, ma il risultato finale deve essere verificato su Twitter e News separatamente. Selezionare un solo sistema combinando i due test può amplificare il rischio di overfitting al dominio.

### 2.2 Perché UmBERTo si comporta bene su Twitter

UmBERTo combina due caratteristiche coerenti con i dati: è un encoder italiano pre-addestrato su un ampio corpus e viene fine-tuned sul task specifico. Nel train ufficiale, inoltre, il modello vede testi nello stesso formato generale dei tweet. MTL offre una regolarizzazione utile per alcuni seed/task, soprattutto su News HS e Twitter Stereotype.

La robustezza maggiore su MTL News HS potrebbe derivare dalla condivisione di rappresentazioni tra due task correlati, ma i dati disponibili non consentono di separare con certezza trasferimento positivo, selezione del seed e caratteristiche del campione News.

### 2.3 Perché News resta difficile

News contiene titoli diversi da tweet in lessico, lunghezza e contesto. Tutti i Transformer perdono Macro-F1 tra Twitter e News. Le confusion matrix mostrano che il degrado riguarda soprattutto i casi positivi: UmBERTo ST News HS registra 137 FN su 181 positivi, mentre il suo ST Twitter HS registra 81 FN su 622.

La distribuzione delle coppie HS/ST mostra un forte incremento di `(0,0)` predetti su News. Questo suggerisce che i modelli diventano conservativi fuori dominio e preferiscono la classe negativa quando l'indizio linguistico è meno familiare.

### 2.4 Limiti

Principali limiti:

1. Solo seed 42 è disponibile per alcune analisi per-sample; i risultati Transformer completi sono mediati su 42/123/999 dove possibile.
2. Gli LLM sono run singole con configurazione locale; non sono state misurate ripetizioni indipendenti.
3. Le spiegazioni CoT e le euristiche linguistiche non costituiscono una revisione umana completa.
4. I confronti con la letteratura 2025 non sono appaiati per dataset, prompt, seed e split.
5. Gli intervalli bootstrap sono individuali e non correggono la famiglia di confronti multipli; Holm riguarda McNemar separatamente.
6. Le matrici usano 500 esempi News e 1263 Twitter, quindi gli intervalli e l'incertezza sono diversamente sensibili alla numerosità.

## 3. Conclusione

I risultati supportano tre conclusioni principali:

1. I Transformer supervisionati sono i migliori sistemi sul dominio Twitter per entrambi i task, con UmBERTo MTL prep migliore su Hate Speech e UmBERTo ST su Stereotype in un confronto per famiglia.
2. Il prompting Qwen 14B Zero-shot è competitivo e in alcuni test News supera i Transformer locali, ma non produce vantaggi uniformi su tutte le strategie, split e task.
3. Il modello migliore dipende dal dominio: il train supervisionato protegge meglio Twitter, mentre il transfer cross-domain resta un problema comune. News HS è il caso più difficile per UmBERTo ST e il preprocessing MTL non migliora questo dominio.

