# C6 - Single-Task vs Multi-Task Learning

| Modello | Split | Task | ST Media ± Std | MTL Media ± Std | Delta MTL - ST |
| :--- | :--- | :--- | :---: | :---: | :---: |
| UmBERTo | Validation | Hate Speech | 0.8010 ± 0.0042 | 0.8019 ± 0.0027 | +0.0009 |
| UmBERTo | Validation | Stereotype | 0.7575 ± 0.0064 | 0.7454 ± 0.0091 | -0.0121 |
| UmBERTo | Test Twitter | Hate Speech | 0.8103 ± 0.0052 | 0.8131 ± 0.0041 | +0.0028 |
| UmBERTo | Test Twitter | Stereotype | 0.7599 ± 0.0260 | 0.7745 ± 0.0072 | +0.0147 |
| UmBERTo | Test News | Hate Speech | 0.6535 ± 0.0617 | 0.7357 ± 0.0078 | +0.0822 |
| UmBERTo | Test News | Stereotype | 0.6997 ± 0.0257 | 0.7067 ± 0.0194 | +0.0069 |
| BERT cased | Validation | Hate Speech | 0.7892 ± 0.0040 | 0.7850 ± 0.0031 | -0.0042 |
| BERT cased | Validation | Stereotype | 0.7357 ± 0.0067 | 0.7402 ± 0.0066 | +0.0046 |
| BERT cased | Test Twitter | Hate Speech | 0.7907 ± 0.0055 | 0.8063 ± 0.0017 | +0.0156 |
| BERT cased | Test Twitter | Stereotype | 0.7589 ± 0.0162 | 0.7661 ± 0.0039 | +0.0072 |
| BERT cased | Test News | Hate Speech | 0.5721 ± 0.0411 | 0.5818 ± 0.0439 | +0.0097 |
| BERT cased | Test News | Stereotype | 0.5805 ± 0.0064 | 0.6356 ± 0.0137 | +0.0551 |
| BERT uncased | Validation | Hate Speech | 0.7956 ± 0.0071 | 0.7869 ± 0.0059 | -0.0086 |
| BERT uncased | Validation | Stereotype | 0.7453 ± 0.0036 | 0.7343 ± 0.0027 | -0.0110 |
| BERT uncased | Test Twitter | Hate Speech | 0.7962 ± 0.0066 | 0.7955 ± 0.0136 | -0.0008 |
| BERT uncased | Test Twitter | Stereotype | 0.7729 ± 0.0294 | 0.7593 ± 0.0365 | -0.0136 |
| BERT uncased | Test News | Hate Speech | 0.6674 ± 0.0431 | 0.6463 ± 0.0228 | -0.0211 |
| BERT uncased | Test News | Stereotype | 0.6710 ± 0.0309 | 0.6888 ± 0.0500 | +0.0177 |

Nota: ogni valore è la media su seed 42, 123 e 999; Std usa ddof=1.
