# Tabelle comparative definitive

## Risultati principali

| Famiglia | Configurazione | Split | Task | Macro-F1 | Std |
| :--- | :--- | :--- | :--- | :---: | :---: |
| SVM | TF-IDF + LinearSVC | Validation | Hate Speech | 0.7625 | n/a |
| SVM | TF-IDF + LinearSVC | Validation | Stereotype | 0.7221 | n/a |
| SVM | TF-IDF + LinearSVC | Test Twitter | Hate Speech | 0.7365 | n/a |
| SVM | TF-IDF + LinearSVC | Test Twitter | Stereotype | 0.7062 | n/a |
| SVM | TF-IDF + LinearSVC | Test News | Hate Speech | 0.7153 | n/a |
| SVM | TF-IDF + LinearSVC | Test News | Stereotype | 0.7296 | n/a |
| Transformer | UmBERTo (MTL prep) | Validation | Hate Speech | 0.8033 | 0.0011 |
| Transformer | UmBERTo (MTL prep) | Validation | Stereotype | 0.7415 | 0.0061 |
| Transformer | UmBERTo (MTL prep) | Test Twitter | Hate Speech | 0.8159 | 0.0069 |
| Transformer | UmBERTo (MTL prep) | Test Twitter | Stereotype | 0.7687 | 0.0109 |
| Transformer | UmBERTo (MTL prep) | Test News | Hate Speech | 0.6822 | 0.0325 |
| Transformer | UmBERTo (MTL prep) | Test News | Stereotype | 0.6838 | 0.0389 |
| Transformer | UmBERTo (ST) | Validation | Hate Speech | 0.8010 | 0.0042 |
| Transformer | UmBERTo (ST) | Validation | Stereotype | 0.7575 | 0.0064 |
| Transformer | UmBERTo (ST) | Test Twitter | Hate Speech | 0.8103 | 0.0052 |
| Transformer | UmBERTo (ST) | Test Twitter | Stereotype | 0.7599 | 0.0260 |
| Transformer | UmBERTo (ST) | Test News | Hate Speech | 0.6535 | 0.0617 |
| Transformer | UmBERTo (ST) | Test News | Stereotype | 0.6997 | 0.0257 |
| LLM | Qwen 14B (Zero-shot) | Validation | Hate Speech | 0.7635 | n/a |
| LLM | Qwen 14B (Zero-shot) | Validation | Stereotype | 0.7156 | n/a |
| LLM | Qwen 14B (Zero-shot) | Test Twitter | Hate Speech | 0.7436 | n/a |
| LLM | Qwen 14B (Zero-shot) | Test Twitter | Stereotype | 0.7410 | n/a |
| LLM | Qwen 14B (Zero-shot) | Test News | Hate Speech | 0.7158 | n/a |
| LLM | Qwen 14B (Zero-shot) | Test News | Stereotype | 0.7426 | n/a |

## Risultati Holm-Bonferroni significativi

| Split | Task | Confronto | p esatto | p Holm |
| :--- | :--- | :--- | :---: | :---: |
| Test Twitter | Hate Speech | UmBERTo Single-Task vs Qwen 14B Zero-shot | 2.710e-06 | 5.963e-05 |
| Test News | Hate Speech | UmBERTo Single-Task vs UmBERTo Multi-Task | 3.108e-08 | 7.149e-07 |
| Test News | Stereotype | Qwen 7B Zero-shot vs Qwen 14B Zero-shot | 1.164e-08 | 2.794e-07 |

## Letteratura e confrontabilità

| Fonte | Tipo | Task | Protocollo | Riferimento | Comparabilità |
| :--- | :--- | :--- | :--- | :--- | :--- |
| EVALITA 2020 HaSpeeDe-2 | Official benchmark | Hate Speech | Twitter / News | TheNorth_2 0.8088 / CHILab_1 0.7744 | Direct for task/split, supervised SOTA |
| EVALITA 2020 HaSpeeDe-2 | Official benchmark | Stereotype | Twitter / News | TheNorth_1 0.7719 / CHILab_1 0.7203 | Direct for task/split, supervised SOTA |
| Magnini et al. 2025 | Post-2020 LLM | Hate Speech | Adapted combined dataset, ZS/FS | LLM 0.7777 vs supervised 0.8088 | Qualitative only; protocol/dataset differ |
| Ghorbanpour et al. 2025 | Post-2020 LLM | Hate Speech | Real-world subset and functional tests | Prompting 0.7900; encoder 0.7971 | Qualitative only; custom test extraction |
| Grotti 2024 | Post-2020 context | Toxicity | HaSpeeDe 2018 Facebook | BERT-ita 0.849 | Indirect; different edition/platform |

## Efficienza aggregata LLM

| Modello | Latenza media s/campione | Token/s medi | Validità minima | Fallback massimo | Retry totali | Length stop totali |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Minerva 7B | 0.6479 | 54.62 | 98.57% | 1.43% | 85 | 122 |
| Qwen 14B | 2.2579 | 13.77 | 100.00% | 0.00% | 0 | 0 |
| Qwen 7B | 0.5213 | 54.29 | 100.00% | 0.00% | 0 | 0 |
| Velvet 14B | 2.5965 | 14.93 | 99.60% | 0.40% | 32 | 39 |
