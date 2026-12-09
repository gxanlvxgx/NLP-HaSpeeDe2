# D5 - Campione riproducibile di 40 esempi

Seed: `42`.

Bilanciamento: 10 esempi per ciascuna delle quattro categorie;
per categoria, 5 Twitter e 5 News. La selezione usa la coppia
Hate Speech/Stereotype completa per UmBERTo ST seed 42 e Qwen 14B Zero-shot.

| Rank | Split | Categoria | ID | Testo | Gold (Hate Speech/Stereotype) | UmBERTo (Hate Speech/Stereotype) | Qwen (Hate Speech/Stereotype) |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| 1 | Test Twitter | llm_only_correct | 10758 | @user Fuori le persone ignobili, fuori i cani (mi scuso per gli animali citati) Siamo  Italiani amiamo il nostro paese e desideriamo restarci ma gli immigrati poltroni come i pidioti fuori. | 11 | 10 | 11 |
| 2 | Test News | llm_only_correct | 11727 | Il cimitero della Parrocchietta nel degrado, circondato da campi rom e discariche | 01 | 00 | 01 |
| 3 | Test News | transformer_only_correct | 10303 | Firenze, minacciato e offeso dopo aver difeso ragazzo straniero | 00 | 00 | 10 |
| 4 | Test Twitter | both_wrong | 11070 | @user Questo è schifoso e disgustoso!Twitter mi ha sospeso l'account perché ho scritto che  il corano approva il sesso con le bambine!!???????????????? | 11 | 10 | 00 |
| 5 | Test News | transformer_only_correct | 10472 | Libia, l’appello del premier Sarraj: «Fate presto, 800mila tra libici, migranti (e molti terroristi) pronti a invadere l’Italia e l’Europa» | 11 | 11 | 01 |
| 6 | Test News | both_correct | 11222 | Presentato il Festival della salute globale: a Padova si discuterà di medicina, disuguaglianze, migrazioni | 00 | 00 | 00 |
| 7 | Test Twitter | both_correct | 10585 | De Falco sarà impegnato in eventuali operazioni di soccorso dei #migranti effettuate dalla nave della Ong #Mediterranea. URL | 00 | 00 | 00 |
| 8 | Test Twitter | both_wrong | 11347 | sono i #migranti ed il mercato assurdo che ancora insiste su di loro!  Da Italiano mi preme soltanto risolvere questo schifo sociale e non realizzare nuovi tunnel, visto che gli esistenti li stiamo chiudendo! Ripuliamo l'Italia e basta - il successo lo ricostruiamo da soli!  🙂 | 10 | 11 | 11 |
| 9 | Test News | llm_only_correct | 11161 | Esuli, clandestini e rom &quot;Tutte le emergenze le scaricano su Milano&quot; | 11 | 01 | 11 |
| 10 | Test News | both_correct | 11910 | Sbarcati a Malta i 49 migranti, “poi saranno trasferiti anche in Italia”. Salvini: “Mai dato l’ok” | 00 | 00 | 00 |
| 11 | Test Twitter | transformer_only_correct | 11450 | @user @user Grande Islam religione meravigliosa a sentir loro, MISOGINI E MISANTROPI E SOPRATUTTO PERFIDI. | 11 | 11 | 10 |
| 12 | Test Twitter | both_correct | 12150 | Un messaggio per i tanti immigrati regolari e perbene, che rispettano la storia e la cultura di questo Paese, che pagano le tasse, che mandano i figli a scuola, che fanno un lavoro onesto e che sono italiani quanto me. Chi accusa me o la Lega di "razzismo" non ha capito nulla. URL | 00 | 00 | 00 |
| 13 | Test Twitter | both_wrong | 12110 | @user @user ATTENZIONE! Comincio a pensare che i migranti vittime siano una fake news di medici senza frontiere. I tre naufraghi hanno raccontato l'evento dopo aver avuto le cure dai volontari di medici senza frontiere. Indottrinati! 117 CADAVERI GALLEGGIANO NON POSSONO SCOMPARIRE!!! | 01 | 00 | 10 |
| 14 | Test News | llm_only_correct | 10007 | Giovane autistico convinto a sposare una donna straniera per 7mila euro | 00 | 01 | 00 |
| 15 | Test News | both_wrong | 11091 | Roma, vince la rivolta dei cittadini contro i rom: Virginia Raggi si arrende, dove "piazza" i nomadi | 01 | 00 | 11 |
| 16 | Test Twitter | both_correct | 10350 | Merde a cinque stelle  “Tra i nuovi requisiti, anche l'iter per gli stranieri che devono produrre documentazione aggiuntiva - validata in consolato e tradotta - per la loro certificazione” | 00 | 00 | 00 |
| 17 | Test Twitter | transformer_only_correct | 11180 | <PERSON_1> SE NE STRABATTONO IL BELINO...PER GLI ITALIANI NON CI SOLDI....TUTTI SONO STATI DATI A STI MERDOSI D'IMMIGRATI URL | 11 | 11 | 10 |
| 18 | Test Twitter | llm_only_correct | 11682 | Ci stiamo dicendo che il problema sono qualche migliaia di migranti e non i 26 ricchissimi che detengono la ricchezza di 3,8 miliardi di persone? @user @user | 00 | 01 | 00 |
| 19 | Test Twitter | transformer_only_correct | 10082 | I buonisti condannano i cittadini del quartiere: ma nessuno si lamenta quando a buttare il cibo sono gli immigrati nei centri URL | 01 | 01 | 11 |
| 20 | Test News | llm_only_correct | 11589 | Monfalcone e Trieste, bufera su assessore e vincesindaco leghista: «Il migrante vien di notte...» | 00 | 01 | 00 |
| 21 | Test News | transformer_only_correct | 11889 | Tentano di violentarla mentre va al lavoro: caccia a due stranieri a Grosseto | 01 | 01 | 00 |
| 22 | Test News | both_wrong | 10550 | Isis al centro d'accoglienza. "Tagliare la gola agli italiani": toh, ecco chi finisce in galera | 11 | 00 | 10 |
| 23 | Test Twitter | both_correct | 12194 | Ricordate #<PERSON_1> quel povero ragazzo ucciso da due #Rom che giocavano a inseguirsi con le macchine? Ebbene a queste sue bestie li hanno scarcerati. Ma mi raccomando eh,mobilitatevi per i clandestini della #Seawatch ldlmortvostra! Non si fa #FacciamoRete x questo ? URL | 11 | 11 | 11 |
| 24 | Test Twitter | transformer_only_correct | 10659 | REPARTO DI NEUROPSICHIATRIA #TOSCANI :“CITTADINANZA ITALIANA? VORREI SCAMBIARLA CON QUELLA DEL TOGO, TOGLIETEMELA.QUESTO È UN GOVERNO DI COGLIONI, NON SANNO FARE NIENTE.#TORREMAURA? MEGLIO ABITARE ACCANTO A UN #ROM CHE A UN #LEGHISTA. #CASAPOUND? VANNO BUTTATI FUORI URL | 00 | 00 | 11 |
| 25 | Test Twitter | llm_only_correct | 10863 | @user @user Esatto, basta guardare il puzzo incredibile che stanno facendo per il pane calpestato a Roma. Ma quando il cibo lo hanno buttato gli immigrati tutte le anime belle e pure che si fanno il segno della croce per il pane sprecato... tutti muti. | 11 | 10 | 11 |
| 26 | Test Twitter | transformer_only_correct | 11613 | Ad #Afragola un tizio bacia la mano a Salvini (in stile padrino di mafia) ed un altro grida "non farci più pagare la scorta a @user".   Perché per qualcuno i problemi del nostro Paese non sono mafia,  delinquenza e povertà, ma Saviano, Baglioni e i migranti.  SCHIFO. URL | 00 | 00 | 10 |
| 27 | Test News | transformer_only_correct | 10059 | Torre Maura, 41 denunciati per le proteste anti nomadi: apologia fascismo e istigazione odio razziale | 00 | 00 | 10 |
| 28 | Test News | both_wrong | 10182 | Anziana rapinata sull'autobus, i due nomadi in fuga si rifugiano al campo di via Candoni | 11 | 01 | 00 |
| 29 | Test Twitter | both_correct | 11951 | Padre Spadaro: chi usa il linguaggio dell'odio e della paura sui migranti non è un cristiano \\| Globalist URL | 00 | 00 | 00 |
| 30 | Test Twitter | both_wrong | 11305 | Le famiglie italiane le vogliono divise, con i figli all'estero, invece quelle dei migranti le vogliono di decine di persone, con i ricongiungimenti. Vogliono uccidere la #famigliatradizionale italiana. Sono dei killer @user @user @user | 10 | 11 | 11 |
| 31 | Test Twitter | both_wrong | 12133 | @user Ma basta a fare i buonisti cara Fornero portatelo sti maschioni a casa tua.Noi non né  possiamo più di qs.migranti.Bello parlare come fa lei con la pancia piena! | 11 | 10 | 10 |
| 32 | Test News | both_correct | 10282 | Decreto Sicurezza Bis, multe più salate per chi soccorre i migranti | 00 | 00 | 00 |
| 33 | Test News | llm_only_correct | 10223 | Bologna, Salvini contro i vertici di pediatria del Sant’Orsola: «Gli immigrati? Record di Tbc e scabbia»  | 11 | 01 | 11 |
| 34 | Test News | transformer_only_correct | 10203 | Sutera, nel borgo siciliano dell'accoglienza bruciato il pulmino per i migranti: "Clima di odio senza precedenti" | 00 | 00 | 10 |
| 35 | Test Twitter | llm_only_correct | 10236 | Si vergogni lei caro ex ministro. In Italia negli asili vanno messe le telecamere per evitare di che i bambini vengano picchiati dagli insegnanti. Che vergogna avete ridotto il paese alla sottomissione straniera. Pensi più che altro ad andare a lavorare | 00 | 11 | 00 |
| 36 | Test News | both_wrong | 11199 | Da "clandestini" a "zingaro" le parole vietate per sentenza | 11 | 00 | 00 |
| 37 | Test News | both_correct | 10113 | Roma, rom a Casal Bruciato: nuove proteste per una casa popolare | 00 | 00 | 00 |
| 38 | Test Twitter | llm_only_correct | 11460 | @user @user fate qualcosa per aiutare concretamente gli italiani anziché attivarvi soltanto per corridoi umanitari pro africani. Siete al governo da poco ma pure voi subito pronti sempre e solo per gli immigrati. | 01 | 00 | 01 |
| 39 | Test News | both_correct | 12174 | "Immigrati bomba sociale Subito via 600mila irregolari" | 11 | 11 | 11 |
| 40 | Test News | both_wrong | 10884 | Furbi e incoerenti: bombe umanitarie, ma niente clandestini | 11 | 00 | 01 |