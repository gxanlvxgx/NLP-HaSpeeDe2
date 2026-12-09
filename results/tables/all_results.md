# Aggregazione complessiva dei risultati

Totale righe: 180.

| Famiglia | Modello | Strategia | Split | Task | Macro-F1 | Std | Seed |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :--- |
Nota: Std è la deviazione standard campionaria sui seed; `n/a` indica una run singola. `Combined` è la media dei punteggi di Hate Speech e Stereotype.

| SVM | TF-IDF + LinearSVC | - | Validation | Hate Speech | 0.7625 | n/a | - |
| SVM | TF-IDF + LinearSVC | - | Validation | Stereotype | 0.7221 | n/a | - |
| SVM | TF-IDF + LinearSVC | - | Validation | Combined | 0.7423 | n/a | - |
| SVM | TF-IDF + LinearSVC | - | Test Twitter | Hate Speech | 0.7365 | n/a | - |
| SVM | TF-IDF + LinearSVC | - | Test Twitter | Stereotype | 0.7062 | n/a | - |
| SVM | TF-IDF + LinearSVC | - | Test Twitter | Combined | 0.7213 | n/a | - |
| SVM | TF-IDF + LinearSVC | - | Test News | Hate Speech | 0.7153 | n/a | - |
| SVM | TF-IDF + LinearSVC | - | Test News | Stereotype | 0.7296 | n/a | - |
| SVM | TF-IDF + LinearSVC | - | Test News | Combined | 0.7224 | n/a | - |
| Transformer | UmBERTo (ST) | - | Validation | Hate Speech | 0.8010 | 0.0042 | 42,123,999 |
| Transformer | UmBERTo (ST) | - | Validation | Stereotype | 0.7575 | 0.0064 | 42,123,999 |
| Transformer | UmBERTo (ST) | - | Validation | Combined | 0.7793 | 0.0029 | 42,123,999 |
| Transformer | BERT cased (ST) | - | Validation | Hate Speech | 0.7892 | 0.0040 | 42,123,999 |
| Transformer | BERT cased (ST) | - | Validation | Stereotype | 0.7357 | 0.0067 | 42,123,999 |
| Transformer | BERT cased (ST) | - | Validation | Combined | 0.7624 | 0.0042 | 42,123,999 |
| Transformer | BERT uncased (ST) | - | Validation | Hate Speech | 0.7956 | 0.0071 | 42,123,999 |
| Transformer | BERT uncased (ST) | - | Validation | Stereotype | 0.7453 | 0.0036 | 42,123,999 |
| Transformer | BERT uncased (ST) | - | Validation | Combined | 0.7704 | 0.0018 | 42,123,999 |
| Transformer | UmBERTo (MTL) | - | Validation | Hate Speech | 0.8019 | 0.0027 | 42,123,999 |
| Transformer | UmBERTo (MTL) | - | Validation | Stereotype | 0.7454 | 0.0091 | 42,123,999 |
| Transformer | UmBERTo (MTL) | - | Validation | Combined | 0.7736 | 0.0033 | 42,123,999 |
| Transformer | BERT cased (MTL) | - | Validation | Hate Speech | 0.7850 | 0.0031 | 42,123,999 |
| Transformer | BERT cased (MTL) | - | Validation | Stereotype | 0.7402 | 0.0066 | 42,123,999 |
| Transformer | BERT cased (MTL) | - | Validation | Combined | 0.7626 | 0.0019 | 42,123,999 |
| Transformer | BERT uncased (MTL) | - | Validation | Hate Speech | 0.7869 | 0.0059 | 42,123,999 |
| Transformer | BERT uncased (MTL) | - | Validation | Stereotype | 0.7343 | 0.0027 | 42,123,999 |
| Transformer | BERT uncased (MTL) | - | Validation | Combined | 0.7606 | 0.0043 | 42,123,999 |
| Transformer | UmBERTo (MTL prep) | - | Validation | Hate Speech | 0.8033 | 0.0011 | 42,123,999 |
| Transformer | UmBERTo (MTL prep) | - | Validation | Stereotype | 0.7415 | 0.0061 | 42,123,999 |
| Transformer | UmBERTo (MTL prep) | - | Validation | Combined | 0.7724 | 0.0026 | 42,123,999 |
| Transformer | UmBERTo (ST) | - | Test Twitter | Hate Speech | 0.8103 | 0.0052 | 42,123,999 |
| Transformer | UmBERTo (ST) | - | Test Twitter | Stereotype | 0.7599 | 0.0260 | 42,123,999 |
| Transformer | UmBERTo (ST) | - | Test Twitter | Combined | 0.7851 | 0.0154 | 42,123,999 |
| Transformer | BERT cased (ST) | - | Test Twitter | Hate Speech | 0.7907 | 0.0055 | 42,123,999 |
| Transformer | BERT cased (ST) | - | Test Twitter | Stereotype | 0.7589 | 0.0162 | 42,123,999 |
| Transformer | BERT cased (ST) | - | Test Twitter | Combined | 0.7748 | 0.0107 | 42,123,999 |
| Transformer | BERT uncased (ST) | - | Test Twitter | Hate Speech | 0.7962 | 0.0066 | 42,123,999 |
| Transformer | BERT uncased (ST) | - | Test Twitter | Stereotype | 0.7729 | 0.0294 | 42,123,999 |
| Transformer | BERT uncased (ST) | - | Test Twitter | Combined | 0.7845 | 0.0120 | 42,123,999 |
| Transformer | UmBERTo (MTL) | - | Test Twitter | Hate Speech | 0.8131 | 0.0041 | 42,123,999 |
| Transformer | UmBERTo (MTL) | - | Test Twitter | Stereotype | 0.7745 | 0.0072 | 42,123,999 |
| Transformer | UmBERTo (MTL) | - | Test Twitter | Combined | 0.7938 | 0.0053 | 42,123,999 |
| Transformer | BERT cased (MTL) | - | Test Twitter | Hate Speech | 0.8063 | 0.0017 | 42,123,999 |
| Transformer | BERT cased (MTL) | - | Test Twitter | Stereotype | 0.7661 | 0.0039 | 42,123,999 |
| Transformer | BERT cased (MTL) | - | Test Twitter | Combined | 0.7862 | 0.0020 | 42,123,999 |
| Transformer | BERT uncased (MTL) | - | Test Twitter | Hate Speech | 0.7955 | 0.0136 | 42,123,999 |
| Transformer | BERT uncased (MTL) | - | Test Twitter | Stereotype | 0.7593 | 0.0365 | 42,123,999 |
| Transformer | BERT uncased (MTL) | - | Test Twitter | Combined | 0.7774 | 0.0250 | 42,123,999 |
| Transformer | UmBERTo (MTL prep) | - | Test Twitter | Hate Speech | 0.8159 | 0.0069 | 42,123,999 |
| Transformer | UmBERTo (MTL prep) | - | Test Twitter | Stereotype | 0.7687 | 0.0109 | 42,123,999 |
| Transformer | UmBERTo (MTL prep) | - | Test Twitter | Combined | 0.7923 | 0.0089 | 42,123,999 |
| Transformer | UmBERTo (ST) | - | Test News | Hate Speech | 0.6535 | 0.0617 | 42,123,999 |
| Transformer | UmBERTo (ST) | - | Test News | Stereotype | 0.6997 | 0.0257 | 42,123,999 |
| Transformer | UmBERTo (ST) | - | Test News | Combined | 0.6766 | 0.0298 | 42,123,999 |
| Transformer | BERT cased (ST) | - | Test News | Hate Speech | 0.5721 | 0.0411 | 42,123,999 |
| Transformer | BERT cased (ST) | - | Test News | Stereotype | 0.5805 | 0.0064 | 42,123,999 |
| Transformer | BERT cased (ST) | - | Test News | Combined | 0.5763 | 0.0174 | 42,123,999 |
| Transformer | BERT uncased (ST) | - | Test News | Hate Speech | 0.6674 | 0.0431 | 42,123,999 |
| Transformer | BERT uncased (ST) | - | Test News | Stereotype | 0.6710 | 0.0309 | 42,123,999 |
| Transformer | BERT uncased (ST) | - | Test News | Combined | 0.6692 | 0.0236 | 42,123,999 |
| Transformer | UmBERTo (MTL) | - | Test News | Hate Speech | 0.7357 | 0.0078 | 42,123,999 |
| Transformer | UmBERTo (MTL) | - | Test News | Stereotype | 0.7067 | 0.0194 | 42,123,999 |
| Transformer | UmBERTo (MTL) | - | Test News | Combined | 0.7212 | 0.0126 | 42,123,999 |
| Transformer | BERT cased (MTL) | - | Test News | Hate Speech | 0.5818 | 0.0439 | 42,123,999 |
| Transformer | BERT cased (MTL) | - | Test News | Stereotype | 0.6356 | 0.0137 | 42,123,999 |
| Transformer | BERT cased (MTL) | - | Test News | Combined | 0.6087 | 0.0281 | 42,123,999 |
| Transformer | BERT uncased (MTL) | - | Test News | Hate Speech | 0.6463 | 0.0228 | 42,123,999 |
| Transformer | BERT uncased (MTL) | - | Test News | Stereotype | 0.6888 | 0.0500 | 42,123,999 |
| Transformer | BERT uncased (MTL) | - | Test News | Combined | 0.6675 | 0.0349 | 42,123,999 |
| Transformer | UmBERTo (MTL prep) | - | Test News | Hate Speech | 0.6822 | 0.0325 | 42,123,999 |
| Transformer | UmBERTo (MTL prep) | - | Test News | Stereotype | 0.6838 | 0.0389 | 42,123,999 |
| Transformer | UmBERTo (MTL prep) | - | Test News | Combined | 0.6830 | 0.0328 | 42,123,999 |
| LLM | Qwen 7B | Zero-shot | Validation | Hate Speech | 0.7399 | n/a | - |
| LLM | Qwen 7B | Zero-shot | Validation | Stereotype | 0.6951 | n/a | - |
| LLM | Qwen 7B | Zero-shot | Validation | Combined | 0.7175 | n/a | - |
| LLM | Qwen 7B | Zero-shot | Test Twitter | Hate Speech | 0.7197 | n/a | - |
| LLM | Qwen 7B | Zero-shot | Test Twitter | Stereotype | 0.7047 | n/a | - |
| LLM | Qwen 7B | Zero-shot | Test Twitter | Combined | 0.7122 | n/a | - |
| LLM | Qwen 7B | Zero-shot | Test News | Hate Speech | 0.6890 | n/a | - |
| LLM | Qwen 7B | Zero-shot | Test News | Stereotype | 0.5293 | n/a | - |
| LLM | Qwen 7B | Zero-shot | Test News | Combined | 0.6092 | n/a | - |
| LLM | Qwen 7B | Few-shot | Validation | Hate Speech | 0.7249 | n/a | - |
| LLM | Qwen 7B | Few-shot | Validation | Stereotype | 0.6209 | n/a | - |
| LLM | Qwen 7B | Few-shot | Validation | Combined | 0.6729 | n/a | - |
| LLM | Qwen 7B | Few-shot | Test Twitter | Hate Speech | 0.7314 | n/a | - |
| LLM | Qwen 7B | Few-shot | Test Twitter | Stereotype | 0.6431 | n/a | - |
| LLM | Qwen 7B | Few-shot | Test Twitter | Combined | 0.6873 | n/a | - |
| LLM | Qwen 7B | Few-shot | Test News | Hate Speech | 0.5137 | n/a | - |
| LLM | Qwen 7B | Few-shot | Test News | Stereotype | 0.5973 | n/a | - |
| LLM | Qwen 7B | Few-shot | Test News | Combined | 0.5555 | n/a | - |
| LLM | Qwen 7B | CoT | Validation | Hate Speech | 0.6956 | n/a | - |
| LLM | Qwen 7B | CoT | Validation | Stereotype | 0.6419 | n/a | - |
| LLM | Qwen 7B | CoT | Validation | Combined | 0.6688 | n/a | - |
| LLM | Qwen 7B | CoT | Test Twitter | Hate Speech | 0.7068 | n/a | - |
| LLM | Qwen 7B | CoT | Test Twitter | Stereotype | 0.7040 | n/a | - |
| LLM | Qwen 7B | CoT | Test Twitter | Combined | 0.7054 | n/a | - |
| LLM | Qwen 7B | CoT | Test News | Hate Speech | 0.6010 | n/a | - |
| LLM | Qwen 7B | CoT | Test News | Stereotype | 0.5469 | n/a | - |
| LLM | Qwen 7B | CoT | Test News | Combined | 0.5740 | n/a | - |
| LLM | Qwen 14B | Zero-shot | Validation | Hate Speech | 0.7635 | n/a | - |
| LLM | Qwen 14B | Zero-shot | Validation | Stereotype | 0.7156 | n/a | - |
| LLM | Qwen 14B | Zero-shot | Validation | Combined | 0.7395 | n/a | - |
| LLM | Qwen 14B | Zero-shot | Test Twitter | Hate Speech | 0.7436 | n/a | - |
| LLM | Qwen 14B | Zero-shot | Test Twitter | Stereotype | 0.7410 | n/a | - |
| LLM | Qwen 14B | Zero-shot | Test Twitter | Combined | 0.7423 | n/a | - |
| LLM | Qwen 14B | Zero-shot | Test News | Hate Speech | 0.7158 | n/a | - |
| LLM | Qwen 14B | Zero-shot | Test News | Stereotype | 0.7426 | n/a | - |
| LLM | Qwen 14B | Zero-shot | Test News | Combined | 0.7292 | n/a | - |
| LLM | Qwen 14B | Few-shot | Validation | Hate Speech | 0.7366 | n/a | - |
| LLM | Qwen 14B | Few-shot | Validation | Stereotype | 0.6931 | n/a | - |
| LLM | Qwen 14B | Few-shot | Validation | Combined | 0.7148 | n/a | - |
| LLM | Qwen 14B | Few-shot | Test Twitter | Hate Speech | 0.7710 | n/a | - |
| LLM | Qwen 14B | Few-shot | Test Twitter | Stereotype | 0.7211 | n/a | - |
| LLM | Qwen 14B | Few-shot | Test Twitter | Combined | 0.7461 | n/a | - |
| LLM | Qwen 14B | Few-shot | Test News | Hate Speech | 0.5659 | n/a | - |
| LLM | Qwen 14B | Few-shot | Test News | Stereotype | 0.6256 | n/a | - |
| LLM | Qwen 14B | Few-shot | Test News | Combined | 0.5958 | n/a | - |
| LLM | Qwen 14B | CoT | Validation | Hate Speech | 0.7594 | n/a | - |
| LLM | Qwen 14B | CoT | Validation | Stereotype | 0.6847 | n/a | - |
| LLM | Qwen 14B | CoT | Validation | Combined | 0.7220 | n/a | - |
| LLM | Qwen 14B | CoT | Test Twitter | Hate Speech | 0.7393 | n/a | - |
| LLM | Qwen 14B | CoT | Test Twitter | Stereotype | 0.7247 | n/a | - |
| LLM | Qwen 14B | CoT | Test Twitter | Combined | 0.7320 | n/a | - |
| LLM | Qwen 14B | CoT | Test News | Hate Speech | 0.6570 | n/a | - |
| LLM | Qwen 14B | CoT | Test News | Stereotype | 0.6804 | n/a | - |
| LLM | Qwen 14B | CoT | Test News | Combined | 0.6687 | n/a | - |
| LLM | Minerva 7B | Zero-shot | Validation | Hate Speech | 0.3732 | n/a | - |
| LLM | Minerva 7B | Zero-shot | Validation | Stereotype | 0.3569 | n/a | - |
| LLM | Minerva 7B | Zero-shot | Validation | Combined | 0.3650 | n/a | - |
| LLM | Minerva 7B | Zero-shot | Test Twitter | Hate Speech | 0.3367 | n/a | - |
| LLM | Minerva 7B | Zero-shot | Test Twitter | Stereotype | 0.3546 | n/a | - |
| LLM | Minerva 7B | Zero-shot | Test Twitter | Combined | 0.3456 | n/a | - |
| LLM | Minerva 7B | Zero-shot | Test News | Hate Speech | 0.3895 | n/a | - |
| LLM | Minerva 7B | Zero-shot | Test News | Stereotype | 0.3939 | n/a | - |
| LLM | Minerva 7B | Zero-shot | Test News | Combined | 0.3917 | n/a | - |
| LLM | Minerva 7B | Few-shot | Validation | Hate Speech | 0.5639 | n/a | - |
| LLM | Minerva 7B | Few-shot | Validation | Stereotype | 0.4894 | n/a | - |
| LLM | Minerva 7B | Few-shot | Validation | Combined | 0.5266 | n/a | - |
| LLM | Minerva 7B | Few-shot | Test Twitter | Hate Speech | 0.5553 | n/a | - |
| LLM | Minerva 7B | Few-shot | Test Twitter | Stereotype | 0.3982 | n/a | - |
| LLM | Minerva 7B | Few-shot | Test Twitter | Combined | 0.4767 | n/a | - |
| LLM | Minerva 7B | Few-shot | Test News | Hate Speech | 0.5766 | n/a | - |
| LLM | Minerva 7B | Few-shot | Test News | Stereotype | 0.4583 | n/a | - |
| LLM | Minerva 7B | Few-shot | Test News | Combined | 0.5175 | n/a | - |
| LLM | Minerva 7B | CoT | Validation | Hate Speech | 0.6347 | n/a | - |
| LLM | Minerva 7B | CoT | Validation | Stereotype | 0.5897 | n/a | - |
| LLM | Minerva 7B | CoT | Validation | Combined | 0.6122 | n/a | - |
| LLM | Minerva 7B | CoT | Test Twitter | Hate Speech | 0.5688 | n/a | - |
| LLM | Minerva 7B | CoT | Test Twitter | Stereotype | 0.5772 | n/a | - |
| LLM | Minerva 7B | CoT | Test Twitter | Combined | 0.5730 | n/a | - |
| LLM | Minerva 7B | CoT | Test News | Hate Speech | 0.5964 | n/a | - |
| LLM | Minerva 7B | CoT | Test News | Stereotype | 0.6059 | n/a | - |
| LLM | Minerva 7B | CoT | Test News | Combined | 0.6011 | n/a | - |
| LLM | Velvet 14B | Zero-shot | Validation | Hate Speech | 0.7485 | n/a | - |
| LLM | Velvet 14B | Zero-shot | Validation | Stereotype | 0.5706 | n/a | - |
| LLM | Velvet 14B | Zero-shot | Validation | Combined | 0.6595 | n/a | - |
| LLM | Velvet 14B | Zero-shot | Test Twitter | Hate Speech | 0.7583 | n/a | - |
| LLM | Velvet 14B | Zero-shot | Test Twitter | Stereotype | 0.5924 | n/a | - |
| LLM | Velvet 14B | Zero-shot | Test Twitter | Combined | 0.6754 | n/a | - |
| LLM | Velvet 14B | Zero-shot | Test News | Hate Speech | 0.6030 | n/a | - |
| LLM | Velvet 14B | Zero-shot | Test News | Stereotype | 0.5238 | n/a | - |
| LLM | Velvet 14B | Zero-shot | Test News | Combined | 0.5634 | n/a | - |
| LLM | Velvet 14B | Few-shot | Validation | Hate Speech | 0.7560 | n/a | - |
| LLM | Velvet 14B | Few-shot | Validation | Stereotype | 0.6476 | n/a | - |
| LLM | Velvet 14B | Few-shot | Validation | Combined | 0.7018 | n/a | - |
| LLM | Velvet 14B | Few-shot | Test Twitter | Hate Speech | 0.7327 | n/a | - |
| LLM | Velvet 14B | Few-shot | Test Twitter | Stereotype | 0.6887 | n/a | - |
| LLM | Velvet 14B | Few-shot | Test Twitter | Combined | 0.7107 | n/a | - |
| LLM | Velvet 14B | Few-shot | Test News | Hate Speech | 0.6910 | n/a | - |
| LLM | Velvet 14B | Few-shot | Test News | Stereotype | 0.5035 | n/a | - |
| LLM | Velvet 14B | Few-shot | Test News | Combined | 0.5973 | n/a | - |
| LLM | Velvet 14B | CoT | Validation | Hate Speech | 0.6610 | n/a | - |
| LLM | Velvet 14B | CoT | Validation | Stereotype | 0.6450 | n/a | - |
| LLM | Velvet 14B | CoT | Validation | Combined | 0.6530 | n/a | - |
| LLM | Velvet 14B | CoT | Test Twitter | Hate Speech | 0.6557 | n/a | - |
| LLM | Velvet 14B | CoT | Test Twitter | Stereotype | 0.6666 | n/a | - |
| LLM | Velvet 14B | CoT | Test Twitter | Combined | 0.6611 | n/a | - |
| LLM | Velvet 14B | CoT | Test News | Hate Speech | 0.6829 | n/a | - |
| LLM | Velvet 14B | CoT | Test News | Stereotype | 0.5996 | n/a | - |
| LLM | Velvet 14B | CoT | Test News | Combined | 0.6413 | n/a | - |