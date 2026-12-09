# C5 - Zero-shot vs Few-shot vs CoT

| Modello | Split | Task | Zero-shot | Few-shot | CoT | Few-shot - ZS | CoT - ZS | CoT - Few-shot |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Qwen 7B | Validation | Hate Speech | 0.7399 | 0.7249 | 0.6956 | -0.0149 | -0.0442 | -0.0293 |
| Qwen 7B | Validation | Stereotype | 0.6951 | 0.6209 | 0.6419 | -0.0742 | -0.0532 | +0.0210 |
| Qwen 7B | Test Twitter | Hate Speech | 0.7197 | 0.7314 | 0.7068 | +0.0117 | -0.0129 | -0.0246 |
| Qwen 7B | Test Twitter | Stereotype | 0.7047 | 0.6431 | 0.7040 | -0.0616 | -0.0006 | +0.0609 |
| Qwen 7B | Test News | Hate Speech | 0.6890 | 0.5137 | 0.6010 | -0.1753 | -0.0879 | +0.0874 |
| Qwen 7B | Test News | Stereotype | 0.5293 | 0.5973 | 0.5469 | +0.0679 | +0.0175 | -0.0504 |
| Qwen 14B | Validation | Hate Speech | 0.7635 | 0.7366 | 0.7594 | -0.0269 | -0.0040 | +0.0228 |
| Qwen 14B | Validation | Stereotype | 0.7156 | 0.6931 | 0.6847 | -0.0225 | -0.0309 | -0.0084 |
| Qwen 14B | Test Twitter | Hate Speech | 0.7436 | 0.7710 | 0.7393 | +0.0274 | -0.0043 | -0.0317 |
| Qwen 14B | Test Twitter | Stereotype | 0.7410 | 0.7211 | 0.7247 | -0.0199 | -0.0163 | +0.0036 |
| Qwen 14B | Test News | Hate Speech | 0.7158 | 0.5659 | 0.6570 | -0.1498 | -0.0588 | +0.0910 |
| Qwen 14B | Test News | Stereotype | 0.7426 | 0.6256 | 0.6804 | -0.1169 | -0.0622 | +0.0547 |
| Minerva 7B | Validation | Hate Speech | 0.3732 | 0.5639 | 0.6347 | +0.1907 | +0.2615 | +0.0708 |
| Minerva 7B | Validation | Stereotype | 0.3569 | 0.4894 | 0.5897 | +0.1325 | +0.2328 | +0.1003 |
| Minerva 7B | Test Twitter | Hate Speech | 0.3367 | 0.5553 | 0.5688 | +0.2186 | +0.2321 | +0.0135 |
| Minerva 7B | Test Twitter | Stereotype | 0.3546 | 0.3982 | 0.5772 | +0.0436 | +0.2226 | +0.1790 |
| Minerva 7B | Test News | Hate Speech | 0.3895 | 0.5766 | 0.5964 | +0.1871 | +0.2069 | +0.0197 |
| Minerva 7B | Test News | Stereotype | 0.3939 | 0.4583 | 0.6059 | +0.0644 | +0.2119 | +0.1475 |
| Velvet 14B | Validation | Hate Speech | 0.7485 | 0.7560 | 0.6610 | +0.0075 | -0.0875 | -0.0950 |
| Velvet 14B | Validation | Stereotype | 0.5706 | 0.6476 | 0.6450 | +0.0770 | +0.0745 | -0.0026 |
| Velvet 14B | Test Twitter | Hate Speech | 0.7583 | 0.7327 | 0.6557 | -0.0256 | -0.1026 | -0.0770 |
| Velvet 14B | Test Twitter | Stereotype | 0.5924 | 0.6887 | 0.6666 | +0.0962 | +0.0741 | -0.0221 |
| Velvet 14B | Test News | Hate Speech | 0.6030 | 0.6910 | 0.6829 | +0.0880 | +0.0799 | -0.0081 |
| Velvet 14B | Test News | Stereotype | 0.5238 | 0.5035 | 0.5996 | -0.0203 | +0.0758 | +0.0961 |

Nota: tutti i valori sono Macro-F1. ZS = Zero-shot. I delta descrivono variazioni nella stessa run e nello stesso modello/split/task; non sono stati eseguiti test statistici.
