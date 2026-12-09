# C10 - Fine-Tuning vs Prompting

| Famiglia | Task | Split | Sistema migliore da Validation | Validation Macro-F1 | Test Macro-F1 | Std test |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| SVM | Hate Speech | Test Twitter | TF-IDF + LinearSVC | 0.7625 | 0.7365 | n/a |
| Transformer | Hate Speech | Test Twitter | UmBERTo MTL prep | 0.8033 | 0.8159 | 0.0069 |
| LLM | Hate Speech | Test Twitter | Qwen 14B (Zero-shot) | 0.7635 | 0.7436 | n/a |
| SVM | Hate Speech | Test News | TF-IDF + LinearSVC | 0.7625 | 0.7153 | n/a |
| Transformer | Hate Speech | Test News | UmBERTo MTL prep | 0.8033 | 0.6822 | 0.0325 |
| LLM | Hate Speech | Test News | Qwen 14B (Zero-shot) | 0.7635 | 0.7158 | n/a |
| SVM | Stereotype | Test Twitter | TF-IDF + LinearSVC | 0.7221 | 0.7062 | n/a |
| Transformer | Stereotype | Test Twitter | UmBERTo ST | 0.7575 | 0.7599 | 0.0260 |
| LLM | Stereotype | Test Twitter | Qwen 14B (Zero-shot) | 0.7156 | 0.7410 | n/a |
| SVM | Stereotype | Test News | TF-IDF + LinearSVC | 0.7221 | 0.7296 | n/a |
| Transformer | Stereotype | Test News | UmBERTo ST | 0.7575 | 0.6997 | 0.0257 |
| LLM | Stereotype | Test News | Qwen 14B (Zero-shot) | 0.7156 | 0.7426 | n/a |

Nota: il sistema miglior viene selezionato indipendentemente per ciascuna famiglia in base alla Macro-F1 combinata o al task specifico sulla validation.
Gli LLM non usano fine-tuning sul task; i Transformer sono mediati su tre seed. `n/a` indica una run singola, per la quale la deviazione standard non è applicabile.
