# D1 - Errori comuni tra UmBERTo ST seed 42 e Qwen 14B Zero-shot

| Split | Task | Campioni | Entrambi corretti | Solo Transformer corretto | Solo LLM corretto | Entrambi errati |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Test Twitter | Hate Speech | 1263 | 835 (66.11%) | 196 (15.52%) | 113 (8.95%) | 119 (9.42%) |
| Test Twitter | Stereotype | 1263 | 787 (62.31%) | 201 (15.91%) | 149 (11.80%) | 126 (9.98%) |
| Test News | Hate Speech | 500 | 325 (65.00%) | 36 (7.20%) | 57 (11.40%) | 82 (16.40%) |
| Test News | Stereotype | 500 | 336 (67.20%) | 51 (10.20%) | 58 (11.60%) | 55 (11.00%) |

Nota: il Transformer usato è UmBERTo ST seed 42; l'LLM è Qwen 14B Zero-shot.
Solo Transformer corretto significa che il Transformer è corretto e l'LLM è errato.
