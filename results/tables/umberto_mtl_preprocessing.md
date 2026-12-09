# C7 - UmBERTo MTL: raw vs preprocessing

| Split | Task | Raw Media ± Std | Preprocessed Media ± Std | Delta Preprocessed - Raw |
| :--- | :--- | :---: | :---: | :---: |
| Validation | Hate Speech | 0.8019 ± 0.0027 | 0.8033 ± 0.0011 | +0.0014 |
| Validation | Stereotype | 0.7454 ± 0.0091 | 0.7415 ± 0.0061 | -0.0039 |
| Test Twitter | Hate Speech | 0.8131 ± 0.0041 | 0.8159 ± 0.0069 | +0.0028 |
| Test Twitter | Stereotype | 0.7745 ± 0.0072 | 0.7687 ± 0.0109 | -0.0059 |
| Test News | Hate Speech | 0.7357 ± 0.0078 | 0.6822 ± 0.0325 | -0.0535 |
| Test News | Stereotype | 0.7067 ± 0.0194 | 0.6838 ± 0.0389 | -0.0229 |

Nota: il preprocessing applicato normalizza URL, mention, hashtag, ripetizioni letterali/punteggiatura e spaziatura. Ogni risultato è media su seed 42, 123 e 999.
