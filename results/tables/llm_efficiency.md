# C9 - Latenza, throughput e affidabilità LLM

| Modello | Strategia | Split | Campioni | Latenza s/campione | Token/s | Validità | Fallback | Retry | Length stop | Context warning |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen 7B | Zero-shot | Validation | 1357 | 0.2907 | 55.17 | 100.00% | 0.00% | 0 | 0 | 0 |
| Qwen 7B | Zero-shot | Test Twitter | 1263 | 0.2991 | 55.23 | 100.00% | 0.00% | 0 | 0 | 0 |
| Qwen 7B | Zero-shot | Test News | 500 | 0.2866 | 55.40 | 100.00% | 0.00% | 0 | 0 | 0 |
| Qwen 7B | Few-shot | Validation | 1357 | 0.2921 | 55.18 | 100.00% | 0.00% | 0 | 0 | 0 |
| Qwen 7B | Few-shot | Test Twitter | 1263 | 0.2953 | 55.24 | 100.00% | 0.00% | 0 | 0 | 0 |
| Qwen 7B | Few-shot | Test News | 500 | 0.2883 | 55.35 | 100.00% | 0.00% | 0 | 0 | 0 |
| Qwen 7B | CoT | Validation | 1357 | 0.9853 | 51.94 | 100.00% | 0.00% | 0 | 0 | 0 |
| Qwen 7B | CoT | Test Twitter | 1263 | 1.0678 | 52.32 | 100.00% | 0.00% | 0 | 0 | 0 |
| Qwen 7B | CoT | Test News | 500 | 0.8863 | 52.74 | 100.00% | 0.00% | 0 | 0 | 0 |
| Qwen 14B | Zero-shot | Validation | 1357 | 1.3645 | 13.83 | 100.00% | 0.00% | 0 | 0 | 0 |
| Qwen 14B | Zero-shot | Test Twitter | 1263 | 1.3075 | 14.25 | 100.00% | 0.00% | 0 | 0 | 0 |
| Qwen 14B | Zero-shot | Test News | 500 | 1.3947 | 14.24 | 100.00% | 0.00% | 0 | 0 | 0 |
| Qwen 14B | Few-shot | Validation | 1357 | 1.3520 | 13.88 | 100.00% | 0.00% | 0 | 0 | 0 |
| Qwen 14B | Few-shot | Test Twitter | 1263 | 1.3260 | 13.99 | 100.00% | 0.00% | 0 | 0 | 0 |
| Qwen 14B | Few-shot | Test News | 500 | 1.4435 | 14.01 | 100.00% | 0.00% | 0 | 0 | 0 |
| Qwen 14B | CoT | Validation | 1357 | 4.0447 | 13.23 | 100.00% | 0.00% | 0 | 0 | 0 |
| Qwen 14B | CoT | Test Twitter | 1263 | 4.1302 | 13.17 | 100.00% | 0.00% | 0 | 0 | 0 |
| Qwen 14B | CoT | Test News | 500 | 3.9577 | 13.33 | 100.00% | 0.00% | 0 | 0 | 0 |
| Minerva 7B | Zero-shot | Validation | 1357 | 0.2807 | 55.84 | 100.00% | 0.00% | 0 | 0 | 0 |
| Minerva 7B | Zero-shot | Test Twitter | 1263 | 0.2827 | 56.14 | 100.00% | 0.00% | 0 | 0 | 0 |
| Minerva 7B | Zero-shot | Test News | 500 | 0.2731 | 56.23 | 100.00% | 0.00% | 0 | 0 | 0 |
| Minerva 7B | Few-shot | Validation | 1357 | 0.2740 | 55.47 | 100.00% | 0.00% | 0 | 0 | 0 |
| Minerva 7B | Few-shot | Test Twitter | 1263 | 0.2769 | 55.65 | 100.00% | 0.00% | 0 | 0 | 0 |
| Minerva 7B | Few-shot | Test News | 500 | 0.2699 | 55.97 | 100.00% | 0.00% | 0 | 0 | 0 |
| Minerva 7B | CoT | Validation | 1357 | 1.4679 | 51.80 | 98.67% | 1.33% | 38 | 56 | 0 |
| Minerva 7B | CoT | Test Twitter | 1263 | 1.5753 | 52.08 | 98.57% | 1.43% | 44 | 62 | 0 |
| Minerva 7B | CoT | Test News | 500 | 1.1302 | 52.36 | 99.80% | 0.20% | 3 | 4 | 0 |
| Velvet 14B | Zero-shot | Validation | 1357 | 1.3958 | 15.49 | 100.00% | 0.00% | 0 | 0 | 0 |
| Velvet 14B | Zero-shot | Test Twitter | 1263 | 1.3318 | 15.48 | 100.00% | 0.00% | 0 | 0 | 0 |
| Velvet 14B | Zero-shot | Test News | 500 | 1.4584 | 15.49 | 100.00% | 0.00% | 0 | 0 | 0 |
| Velvet 14B | Few-shot | Validation | 1357 | 1.4849 | 15.04 | 100.00% | 0.00% | 0 | 0 | 0 |
| Velvet 14B | Few-shot | Test Twitter | 1263 | 1.4293 | 14.95 | 100.00% | 0.00% | 0 | 0 | 0 |
| Velvet 14B | Few-shot | Test News | 500 | 1.5340 | 15.18 | 100.00% | 0.00% | 0 | 0 | 0 |
| Velvet 14B | CoT | Validation | 1357 | 4.7898 | 14.29 | 99.85% | 0.15% | 8 | 10 | 0 |
| Velvet 14B | CoT | Test Twitter | 1263 | 5.2086 | 14.15 | 99.60% | 0.40% | 24 | 29 | 0 |
| Velvet 14B | CoT | Test News | 500 | 4.7359 | 14.33 | 100.00% | 0.00% | 0 | 0 | 0 |

Nota: la validità esclude le righe completate con fallback. Token/s indica il decode throughput registrato da Ollama; latenza è secondi medi per campione.
