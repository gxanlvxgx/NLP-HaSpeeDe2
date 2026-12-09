# HaSpeeDe-2: fonti ufficiali e studi successivi

## Scopo e criterio di confronto

Questo documento raccoglie le fonti per confrontare i risultati del progetto con HaSpeeDe-2 e con studi successivi. La pertinenza è distinta in:

- **diretta**: usa HaSpeeDe-2 o riporta la classifica ufficiale;
- **di contesto**: tratta EVALITA o la rilevazione di linguaggio d'odio, ma non offre risultati direttamente confrontabili con il nostro test;
- **non direttamente comparabile**: usa il corpus o il compito, ma cambia dati, suddivisione o protocollo.

## Fonti EVALITA 2020

### Linee guida ufficiali HaSpeeDe-2

Fonte: [2020_haspeede2_task_guidelines.pdf](./evalita2020/2020_haspeede2_task_guidelines.pdf). **Pertinenza: diretta per definizioni e protocollo, non per i risultati.**

La gara definisce Task A come classificazione binaria di Hate Speech e Task B come classificazione binaria di stereotipi; entrambi riguardano messaggi indirizzati a immigrati, musulmani o persone Rom. Il training comprende 6.839 tweet. Per entrambi i task, i test sono composti da 1.263 tweet (dominio interno) e 500 titoli di notizie (dominio diverso). La metrica di classifica è la Macro-F1.

### Risultati ufficiali e descrizione del task

Fonte: [2020_sanguinetti_haspeede2_overview.pdf](./evalita2020/2020_sanguinetti_haspeede2_overview.pdf). **Pertinenza: diretta; è la fonte primaria per le classifiche.**

I migliori risultati ufficiali riportati sono:

- **Task A, Hate Speech**: TheNorth_2 ottiene Macro-F1 `0.8088` su Twitter; CHILab_1 `0.7744` su News.
- **Task B, Stereotype**: TheNorth_1 ottiene `0.7719` su Twitter; CHILab_1 `0.7203` su News.
- Partecipano 14 team al Task A e 6 al Task B; non sono state presentate submission per il Task C sulle utterances nominali.

La differenza tra Twitter e News è importante: News è un test fuori dominio, non un'altra esecuzione sullo stesso tipo di testo.

### Il sistema TheNorth e il confronto Single-Task/Multi-Task

Fonte: [2020_lavergne_thenorth_sota.pdf](./evalita2020/2020_lavergne_thenorth_sota.pdf). **Pertinenza: diretta per architettura e risultati di un partecipante.**

Il team confronta encoder BERT multilingui e italiani e valuta anche il Multi-Task, condividendo parte del modello tra rilevazione di Hate Speech e stereotipi. Nel proprio report, il sistema basato su UmBERTo con Multi-Task raggiunge `0.809` per Hate Speech su Twitter contro `0.790` per UmBERTo Single-Task. Su News i risultati sono `0.660` contro `0.671`; per Stereotype, il Multi-Task è inferiore al Single-Task sia su Twitter (`0.768` contro `0.772`) sia su News (`0.647` contro `0.685`).

Quindi il vantaggio Multi-Task osservato dal team è circoscritto al task Hate Speech su Twitter; non si estende agli altri tre casi. Il valore ufficiale `0.8088` è la submission TheNorth_2, mentre il report del team arrotonda a `0.809` il risultato UmBERTo Multi-Task. Non va descritto come prestazione generica di UmBERTo senza specificare configurazione e task.

### Quadro generale della campagna EVALITA

Fonte: [2020_basile_evalita_overview.pdf](./evalita2020/2020_basile_evalita_overview.pdf). **Pertinenza: di contesto.**

È una panoramica delle 14 competizioni EVALITA 2020. Riporta 51 team complessivi e colloca HaSpeeDe nel track “Affect, Hate, and Stance”; la tabella della campagna attribuisce a HaSpeeDe 14 team e 27 run. Non sostituisce il report ufficiale HaSpeeDe-2 per definizioni, punteggi o analisi dei modelli.

## Studi successivi

### Magnini et al., *A Leaderboard for Benchmarking LLMs on Italian* (CLiC-it 2025)

Fonte: [2025_magnini_evalita_llm_leaderboard.pdf](./post2020/2025_magnini_evalita_llm_leaderboard.pdf). **Pertinenza: diretta per la valutazione zero/few-shot di HaSpeeDe-2, con protocollo diverso dalla gara.**

Evalita-LLM valuta 23 LLM open-source su dieci task italiani, in zero-shot e few-shot. Include Hate Speech di HaSpeeDe-2 e descrive il dataset adattato come combinazione delle fonti Twitter e News. Il paper riporta un miglior punteggio LLM per Hate Speech di `0.7777`, contro il riferimento storico `0.8088`; tra i modelli sotto i 15 miliardi di parametri, indica Qwen2.5-14B come migliore su Hate Speech. Nel complesso del benchmark il few-shot tende a migliorare i risultati e i modelli da circa 5 a 15B beneficiano particolarmente degli esempi; questa tendenza aggregata non implica che ogni modello migliori su ogni task.

Il confronto `0.7777` contro `0.8088` è indicativo, non una replica controllata della classifica: il riferimento `0.8088` è il risultato ufficiale su Twitter, mentre Evalita-LLM usa un dataset adattato che combina Twitter e News e prompt senza fine-tuning specifico. Il paper non attribuisce il riferimento `0.8088` a un UmBERTo Single-Task: la classifica ufficiale lo attribuisce a TheNorth_2 e il report TheNorth descrive la relativa configurazione come UmBERTo Multi-Task.

### Ghorbanpour et al., *Can Prompting LLMs Unlock Hate Speech Detection across Languages?* (WOAH 2025)

Fonte: [2025_ghorbanpour_llm_prompting_hatespeech.pdf](./post2020/2025_ghorbanpour_llm_prompting_hatespeech.pdf). **Pertinenza: diretta per HaSpeeDe-2 Task A e per prompting, ma non usa la classifica ufficiale come protocollo di test.**

Lo studio copre otto lingue e include HaSpeeDe-2 per l'italiano, confrontando LLaMA 3.1, Qwen 2.5, Aya e BloomZ in diverse strategie zero-shot/few-shot con gli encoder XLM-T e mDeBERTa fine-tuned. Per l'italiano sul test “real-world”, il paper riporta Macro-F1 `0.7586` per il miglior zero-shot, `0.7900` per il miglior few-shot, `0.7971` per mDeBERTa fine-tuned e `0.7882` per XLM-T fine-tuned. Sul test funzionale HateCheck per l'italiano, il miglior few-shot arriva a `0.8708`, mentre mDeBERTa e XLM-T ottengono rispettivamente `0.5407` e `0.5205`.

La conclusione va circoscritta: nel test real-world gli encoder fine-tuned sono competitivi o migliori del prompting; nei casi funzionali controllati il prompting può generalizzare meglio. Gli autori estraggono campioni di test propri dai dataset (fino a 2.000 esempi) e non riusano semplicemente i due test ufficiali Twitter/News. Perciò i punteggi italiani non vanno confrontati come se fossero una nuova classifica EVALITA.

### Grotti, *Italian Linguistic Features for Toxic Language Detection in Social Media* (IJCoL 2024)

Fonte: [2024_grotti_italian_linguistic_features.pdf](./post2020/2024_grotti_italian_linguistic_features.pdf). **Pertinenza: di contesto metodologico, non è uno studio su HaSpeeDe-2.**

Il paper studia il corpus HaSpeeDe **2018 di Facebook**, non i test HaSpeeDe-2 del 2020: usa 4.000 commenti, con etichette originarie a tre livelli ricondotte a tossico/non tossico. Confronta BERT-ita (`bert-base-italian-xxl-uncased`, modello DBMDZ), PoliBERT, UmBERTo e SVM. Sul proprio split, riporta Macro-F1 `0.85` per BERT-ita, `0.84` per PoliBERT e `0.79` per UmBERTo. Le feature linguistiche analizzate correlano in parte con la tossicità, ma la loro aggiunta non migliora il modello; l'insieme completo delle feature porta il Macro-F1 da `0.849` a `0.840`.

È utile per le ipotesi sulle caratteristiche linguistiche e per i modelli italiani, ma non può fornire un punteggio SOTA da confrontare direttamente con i nostri risultati HaSpeeDe-2: cambiano edizione, piattaforma (Facebook invece di Twitter/News), etichette e split.

## Sintesi per il confronto con il progetto

1. Il riferimento storico corretto per la classifica è il report ufficiale 2020, mantenendo separati Task A/Task B e Twitter/News.
2. TheNorth è un antecedente diretto per il nostro confronto ST/MTL: il vantaggio MTL riguarda HS/Twitter, non News o Stereotype.
3. I due studi LLM successivi supportano un confronto qualitativo tra prompting e sistemi supervisionati, ma i loro split e/o la composizione dei test differiscono dal test ufficiale; i punteggi non sono direttamente intercambiabili.
4. Grotti 2024 è rilevante per modelli e feature linguistiche, ma usa HaSpeeDe 2018 Facebook: non è evidenza su HaSpeeDe-2.
5. In vista di C2, ogni confronto quantitativo dovrà indicare task, split, metrica, modello/configurazione e protocollo. Le differenze di dataset e protocollo vanno esplicitate invece di trattare tutti i punteggi come una singola classifica.
