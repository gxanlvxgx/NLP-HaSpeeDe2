# Confronto con lo stato dell'arte ufficiale HaSpeeDe-2

| Task | Split | Miglior configurazione locale | Media ± Std (3 seed) | SOTA ufficiale | Modello SOTA | Delta locale - SOTA |
| :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| Hate Speech | Test Twitter | UmBERTo (MTL prep) | 0.8159 ± 0.0069 | 0.8088 | TheNorth_2 | +0.0071 |
| Hate Speech | Test News | UmBERTo (MTL) | 0.7357 ± 0.0078 | 0.7744 | CHILab_1 | -0.0387 |
| Stereotype | Test Twitter | UmBERTo (MTL) | 0.7745 ± 0.0072 | 0.7719 | TheNorth_1 | +0.0026 |
| Stereotype | Test News | UmBERTo (MTL) | 0.7067 ± 0.0194 | 0.7203 | CHILab_1 | -0.0136 |

Nota: i valori locali sono medie Macro-F1 su seed 42, 123 e 999 sul test ufficiale Twitter/News. Il confronto è descrittivo: i punteggi ufficiali provengono da submission diverse e non sono stati sottoposti nello stesso esperimento a test statistico.
