# Analisi Multi-Seed Transformer - HaSpeeDe-2

### Task A: Hate Speech (Macro-F1)

| Split | Modello / Configurazione | Seed 42 | Seed 123 | Seed 999 | Media ± Std | Best Seed (Score) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Validation | UmBERTo (Single-Task) | 0.7963 | 0.8044 | 0.8023 | 0.8010 ± 0.0042 | Seed 123 (0.8044) |
| Validation | BERT cased (Single-Task) | 0.7905 | 0.7847 | 0.7924 | 0.7892 ± 0.0040 | Seed 999 (0.7924) |
| Validation | BERT uncased (Single-Task) | 0.7985 | 0.7874 | 0.8007 | 0.7956 ± 0.0071 | Seed 999 (0.8007) |
| Validation | UmBERTo (Multi-Task) | 0.8049 | 0.7997 | 0.8011 | 0.8019 ± 0.0027 | Seed 42 (0.8049) |
| Validation | BERT cased (Multi-Task) | 0.7816 | 0.7875 | 0.7859 | 0.7850 ± 0.0031 | Seed 123 (0.7875) |
| Validation | BERT uncased (Multi-Task) | 0.7924 | 0.7807 | 0.7876 | 0.7869 ± 0.0059 | Seed 42 (0.7924) |
| Validation | UmBERTo (Multi-Task + prep) | 0.8044 | 0.8023 | 0.8032 | **0.8033 ± 0.0011** | Seed 42 (0.8044) |
| Test Twitter (In-Domain) | UmBERTo (Single-Task) | 0.8160 | 0.8058 | 0.8090 | 0.8103 ± 0.0052 | Seed 42 (0.8160) |
| Test Twitter (In-Domain) | BERT cased (Single-Task) | 0.7951 | 0.7845 | 0.7925 | 0.7907 ± 0.0055 | Seed 42 (0.7951) |
| Test Twitter (In-Domain) | BERT uncased (Single-Task) | 0.7941 | 0.8036 | 0.7910 | 0.7962 ± 0.0066 | Seed 123 (0.8036) |
| Test Twitter (In-Domain) | UmBERTo (Multi-Task) | 0.8124 | 0.8175 | 0.8094 | 0.8131 ± 0.0041 | Seed 123 (0.8175) |
| Test Twitter (In-Domain) | BERT cased (Multi-Task) | 0.8076 | 0.8068 | 0.8044 | 0.8063 ± 0.0017 | Seed 42 (0.8076) |
| Test Twitter (In-Domain) | BERT uncased (Multi-Task) | 0.8013 | 0.8052 | 0.7799 | 0.7955 ± 0.0136 | Seed 123 (0.8052) |
| Test Twitter (In-Domain) | UmBERTo (Multi-Task + prep) | 0.8234 | 0.8146 | 0.8098 | **0.8159 ± 0.0069** | Seed 42 (0.8234) |
| Test News (Cross-Domain) | UmBERTo (Single-Task) | 0.6039 | 0.6340 | 0.7226 | 0.6535 ± 0.0617 | Seed 999 (0.7226) |
| Test News (Cross-Domain) | BERT cased (Single-Task) | 0.5312 | 0.5718 | 0.6134 | 0.5721 ± 0.0411 | Seed 999 (0.6134) |
| Test News (Cross-Domain) | BERT uncased (Single-Task) | 0.7137 | 0.6284 | 0.6602 | 0.6674 ± 0.0431 | Seed 42 (0.7137) |
| Test News (Cross-Domain) | UmBERTo (Multi-Task) | 0.7337 | 0.7291 | 0.7444 | **0.7357 ± 0.0078** | Seed 999 (0.7444) |
| Test News (Cross-Domain) | BERT cased (Multi-Task) | 0.6088 | 0.5312 | 0.6055 | 0.5818 ± 0.0439 | Seed 42 (0.6088) |
| Test News (Cross-Domain) | BERT uncased (Multi-Task) | 0.6416 | 0.6262 | 0.6711 | 0.6463 ± 0.0228 | Seed 999 (0.6711) |
| Test News (Cross-Domain) | UmBERTo (Multi-Task + prep) | 0.6454 | 0.6941 | 0.7071 | 0.6822 ± 0.0325 | Seed 999 (0.7071) |

---

### Task B: Stereotipo (Macro-F1)

| Split | Modello / Configurazione | Seed 42 | Seed 123 | Seed 999 | Media ± Std | Best Seed (Score) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Validation | UmBERTo (Single-Task) | 0.7591 | 0.7505 | 0.7630 | **0.7575 ± 0.0064** | Seed 999 (0.7630) |
| Validation | BERT cased (Single-Task) | 0.7433 | 0.7323 | 0.7313 | 0.7357 ± 0.0067 | Seed 42 (0.7433) |
| Validation | BERT uncased (Single-Task) | 0.7436 | 0.7494 | 0.7430 | 0.7453 ± 0.0036 | Seed 123 (0.7494) |
| Validation | UmBERTo (Multi-Task) | 0.7348 | 0.7506 | 0.7508 | 0.7454 ± 0.0091 | Seed 999 (0.7508) |
| Validation | BERT cased (Multi-Task) | 0.7479 | 0.7366 | 0.7362 | 0.7402 ± 0.0066 | Seed 42 (0.7479) |
| Validation | BERT uncased (Multi-Task) | 0.7369 | 0.7316 | 0.7346 | 0.7343 ± 0.0027 | Seed 42 (0.7369) |
| Validation | UmBERTo (Multi-Task + prep) | 0.7345 | 0.7445 | 0.7455 | 0.7415 ± 0.0061 | Seed 999 (0.7455) |
| Test Twitter (In-Domain) | UmBERTo (Single-Task) | 0.7821 | 0.7313 | 0.7662 | 0.7599 ± 0.0260 | Seed 42 (0.7821) |
| Test Twitter (In-Domain) | BERT cased (Single-Task) | 0.7650 | 0.7405 | 0.7712 | 0.7589 ± 0.0162 | Seed 999 (0.7712) |
| Test Twitter (In-Domain) | BERT uncased (Single-Task) | 0.7983 | 0.7407 | 0.7797 | 0.7729 ± 0.0294 | Seed 42 (0.7983) |
| Test Twitter (In-Domain) | UmBERTo (Multi-Task) | 0.7791 | 0.7783 | 0.7662 | **0.7745 ± 0.0072** | Seed 42 (0.7791) |
| Test Twitter (In-Domain) | BERT cased (Multi-Task) | 0.7625 | 0.7702 | 0.7656 | 0.7661 ± 0.0039 | Seed 123 (0.7702) |
| Test Twitter (In-Domain) | BERT uncased (Multi-Task) | 0.7817 | 0.7789 | 0.7171 | 0.7593 ± 0.0365 | Seed 42 (0.7817) |
| Test Twitter (In-Domain) | UmBERTo (Multi-Task + prep) | 0.7809 | 0.7651 | 0.7600 | 0.7687 ± 0.0109 | Seed 42 (0.7809) |
| Test News (Cross-Domain) | UmBERTo (Single-Task) | 0.7262 | 0.6747 | 0.6984 | 0.6997 ± 0.0257 | Seed 42 (0.7262) |
| Test News (Cross-Domain) | BERT cased (Single-Task) | 0.5874 | 0.5796 | 0.5746 | 0.5805 ± 0.0064 | Seed 42 (0.5874) |
| Test News (Cross-Domain) | BERT uncased (Single-Task) | 0.6765 | 0.6988 | 0.6378 | 0.6710 ± 0.0309 | Seed 123 (0.6988) |
| Test News (Cross-Domain) | UmBERTo (Multi-Task) | 0.6869 | 0.7074 | 0.7257 | **0.7067 ± 0.0194** | Seed 999 (0.7257) |
| Test News (Cross-Domain) | BERT cased (Multi-Task) | 0.6497 | 0.6223 | 0.6347 | 0.6356 ± 0.0137 | Seed 42 (0.6497) |
| Test News (Cross-Domain) | BERT uncased (Multi-Task) | 0.6474 | 0.6747 | 0.7443 | 0.6888 ± 0.0500 | Seed 999 (0.7443) |
| Test News (Cross-Domain) | UmBERTo (Multi-Task + prep) | 0.6605 | 0.6621 | 0.7287 | 0.6838 ± 0.0389 | Seed 999 (0.7287) |
