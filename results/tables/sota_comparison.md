# Confronto storico con EVALITA 2020

| Task | Split | Famiglia | Configurazione | Macro-F1 | Riferimento 2020 | Team | Delta |
|---|---|---|---|---:|---:|---|---:|
| Hate Speech | Test Twitter | SVM | TF-IDF + LinearSVC | 0.7365 | 0.8088 | TheNorth_2 | -0.0723 |
| Hate Speech | Test Twitter | Transformer | UmBERTo (MTL prep) | 0.8159 ± 0.0069 | 0.8088 | TheNorth_2 | +0.0071 |
| Hate Speech | Test Twitter | LLM | Qwen 14B (Few-shot) | 0.7710 | 0.8088 | TheNorth_2 | -0.0378 |
| Hate Speech | Test News | SVM | TF-IDF + LinearSVC | 0.7153 | 0.7744 | CHILab_1 | -0.0591 |
| Hate Speech | Test News | Transformer | UmBERTo (MTL) | 0.7357 ± 0.0078 | 0.7744 | CHILab_1 | -0.0387 |
| Hate Speech | Test News | LLM | Qwen 14B (Zero-shot) | 0.7158 | 0.7744 | CHILab_1 | -0.0586 |
| Stereotype | Test Twitter | SVM | TF-IDF + LinearSVC | 0.7062 | 0.7719 | TheNorth_1 | -0.0657 |
| Stereotype | Test Twitter | Transformer | UmBERTo (MTL) | 0.7745 ± 0.0072 | 0.7719 | TheNorth_1 | +0.0026 |
| Stereotype | Test Twitter | LLM | Qwen 14B (Zero-shot) | 0.7410 | 0.7719 | TheNorth_1 | -0.0309 |
| Stereotype | Test News | SVM | TF-IDF + LinearSVC | 0.7296 | 0.7203 | CHILab_1 | +0.0093 |
| Stereotype | Test News | Transformer | UmBERTo (MTL) | 0.7067 ± 0.0194 | 0.7203 | CHILab_1 | -0.0136 |
| Stereotype | Test News | LLM | Qwen 14B (Zero-shot) | 0.7426 | 0.7203 | CHILab_1 | +0.0223 |

Massimi osservati sul test per famiglia: confronto descrittivo a posteriori, non selezione sulla validation. Transformer: media e deviazione standard campionaria sui tre seed; SVM e LLM: una run, deviazione standard non disponibile. Riferimento storico, non stato dell’arte corrente. Nessun test statistico contro le submission ufficiali; i protocolli di training differiscono.
