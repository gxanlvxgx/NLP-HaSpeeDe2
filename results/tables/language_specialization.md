# C4 - Language Specialization

| Dimensione | Strategia | Split | Task | Modello generalista | Modello italiano | Generale | Italiano | Delta italiano - generale |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| 7B | Zero-shot | Validation | Hate Speech | Qwen 7B | Minerva 7B | 0.7399 | 0.3732 | -0.3667 |
| 14B | Zero-shot | Validation | Hate Speech | Qwen 14B | Velvet 14B | 0.7635 | 0.7485 | -0.0149 |
| 7B | Zero-shot | Validation | Stereotype | Qwen 7B | Minerva 7B | 0.6951 | 0.3569 | -0.3382 |
| 14B | Zero-shot | Validation | Stereotype | Qwen 14B | Velvet 14B | 0.7156 | 0.5706 | -0.1450 |
| 7B | Zero-shot | Test Twitter | Hate Speech | Qwen 7B | Minerva 7B | 0.7197 | 0.3367 | -0.3831 |
| 14B | Zero-shot | Test Twitter | Hate Speech | Qwen 14B | Velvet 14B | 0.7436 | 0.7583 | +0.0147 |
| 7B | Zero-shot | Test Twitter | Stereotype | Qwen 7B | Minerva 7B | 0.7047 | 0.3546 | -0.3500 |
| 14B | Zero-shot | Test Twitter | Stereotype | Qwen 14B | Velvet 14B | 0.7410 | 0.5924 | -0.1486 |
| 7B | Zero-shot | Test News | Hate Speech | Qwen 7B | Minerva 7B | 0.6890 | 0.3895 | -0.2995 |
| 14B | Zero-shot | Test News | Hate Speech | Qwen 14B | Velvet 14B | 0.7158 | 0.6030 | -0.1127 |
| 7B | Zero-shot | Test News | Stereotype | Qwen 7B | Minerva 7B | 0.5293 | 0.3939 | -0.1354 |
| 14B | Zero-shot | Test News | Stereotype | Qwen 14B | Velvet 14B | 0.7426 | 0.5238 | -0.2188 |
| 7B | Few-shot | Validation | Hate Speech | Qwen 7B | Minerva 7B | 0.7249 | 0.5639 | -0.1610 |
| 14B | Few-shot | Validation | Hate Speech | Qwen 14B | Velvet 14B | 0.7366 | 0.7560 | +0.0194 |
| 7B | Few-shot | Validation | Stereotype | Qwen 7B | Minerva 7B | 0.6209 | 0.4894 | -0.1315 |
| 14B | Few-shot | Validation | Stereotype | Qwen 14B | Velvet 14B | 0.6931 | 0.6476 | -0.0455 |
| 7B | Few-shot | Test Twitter | Hate Speech | Qwen 7B | Minerva 7B | 0.7314 | 0.5553 | -0.1762 |
| 14B | Few-shot | Test Twitter | Hate Speech | Qwen 14B | Velvet 14B | 0.7710 | 0.7327 | -0.0383 |
| 7B | Few-shot | Test Twitter | Stereotype | Qwen 7B | Minerva 7B | 0.6431 | 0.3982 | -0.2449 |
| 14B | Few-shot | Test Twitter | Stereotype | Qwen 14B | Velvet 14B | 0.7211 | 0.6887 | -0.0325 |
| 7B | Few-shot | Test News | Hate Speech | Qwen 7B | Minerva 7B | 0.5137 | 0.5766 | +0.0630 |
| 14B | Few-shot | Test News | Hate Speech | Qwen 14B | Velvet 14B | 0.5659 | 0.6910 | +0.1251 |
| 7B | Few-shot | Test News | Stereotype | Qwen 7B | Minerva 7B | 0.5973 | 0.4583 | -0.1389 |
| 14B | Few-shot | Test News | Stereotype | Qwen 14B | Velvet 14B | 0.6256 | 0.5035 | -0.1221 |
| 7B | CoT | Validation | Hate Speech | Qwen 7B | Minerva 7B | 0.6956 | 0.6347 | -0.0610 |
| 14B | CoT | Validation | Hate Speech | Qwen 14B | Velvet 14B | 0.7594 | 0.6610 | -0.0984 |
| 7B | CoT | Validation | Stereotype | Qwen 7B | Minerva 7B | 0.6419 | 0.5897 | -0.0522 |
| 14B | CoT | Validation | Stereotype | Qwen 14B | Velvet 14B | 0.6847 | 0.6450 | -0.0396 |
| 7B | CoT | Test Twitter | Hate Speech | Qwen 7B | Minerva 7B | 0.7068 | 0.5688 | -0.1380 |
| 14B | CoT | Test Twitter | Hate Speech | Qwen 14B | Velvet 14B | 0.7393 | 0.6557 | -0.0837 |
| 7B | CoT | Test Twitter | Stereotype | Qwen 7B | Minerva 7B | 0.7040 | 0.5772 | -0.1268 |
| 14B | CoT | Test Twitter | Stereotype | Qwen 14B | Velvet 14B | 0.7247 | 0.6666 | -0.0582 |
| 7B | CoT | Test News | Hate Speech | Qwen 7B | Minerva 7B | 0.6010 | 0.5964 | -0.0047 |
| 14B | CoT | Test News | Hate Speech | Qwen 14B | Velvet 14B | 0.6570 | 0.6829 | +0.0260 |
| 7B | CoT | Test News | Stereotype | Qwen 7B | Minerva 7B | 0.5469 | 0.6059 | +0.0590 |
| 14B | CoT | Test News | Stereotype | Qwen 14B | Velvet 14B | 0.6804 | 0.5996 | -0.0807 |

Nota: Macro-F1 per Hate Speech e Stereotype. Generalista e italiano sono confrontati nella stessa dimensione, strategia di prompting e split.
