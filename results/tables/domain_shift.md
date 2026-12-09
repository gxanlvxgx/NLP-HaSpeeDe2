# C8 - Domain Shift: News - Twitter

| Famiglia | Modello | Strategia | Task | Twitter | News | Delta News - Twitter |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| Transformer | UmBERTo ST | - | Hate Speech | 0.8103 | 0.6535 | -0.1568 |
| Transformer | UmBERTo ST | - | Stereotype | 0.7599 | 0.6997 | -0.0601 |
| Transformer | UmBERTo MTL | - | Hate Speech | 0.8131 | 0.7357 | -0.0774 |
| Transformer | UmBERTo MTL | - | Stereotype | 0.7745 | 0.7067 | -0.0679 |
| Transformer | UmBERTo MTL prep | - | Hate Speech | 0.8159 | 0.6822 | -0.1337 |
| Transformer | UmBERTo MTL prep | - | Stereotype | 0.7687 | 0.6838 | -0.0849 |
| Transformer | BERT cased ST | - | Hate Speech | 0.7907 | 0.5721 | -0.2186 |
| Transformer | BERT cased ST | - | Stereotype | 0.7589 | 0.5805 | -0.1784 |
| Transformer | BERT cased MTL | - | Hate Speech | 0.8063 | 0.5818 | -0.2244 |
| Transformer | BERT cased MTL | - | Stereotype | 0.7661 | 0.6356 | -0.1305 |
| Transformer | BERT uncased ST | - | Hate Speech | 0.7962 | 0.6674 | -0.1288 |
| Transformer | BERT uncased ST | - | Stereotype | 0.7729 | 0.6710 | -0.1018 |
| Transformer | BERT uncased MTL | - | Hate Speech | 0.7955 | 0.6463 | -0.1492 |
| Transformer | BERT uncased MTL | - | Stereotype | 0.7593 | 0.6888 | -0.0705 |
| LLM | Qwen 7B | Zero-shot | Hate Speech | 0.7197 | 0.6890 | -0.0308 |
| LLM | Qwen 7B | Zero-shot | Stereotype | 0.7047 | 0.5293 | -0.1753 |
| LLM | Qwen 7B | Few-shot | Hate Speech | 0.7314 | 0.5137 | -0.2178 |
| LLM | Qwen 7B | Few-shot | Stereotype | 0.6431 | 0.5973 | -0.0458 |
| LLM | Qwen 7B | CoT | Hate Speech | 0.7068 | 0.6010 | -0.1058 |
| LLM | Qwen 7B | CoT | Stereotype | 0.7040 | 0.5469 | -0.1571 |
| LLM | Qwen 14B | Zero-shot | Hate Speech | 0.7436 | 0.7158 | -0.0279 |
| LLM | Qwen 14B | Zero-shot | Stereotype | 0.7410 | 0.7426 | +0.0016 |
| LLM | Qwen 14B | Few-shot | Hate Speech | 0.7710 | 0.5659 | -0.2051 |
| LLM | Qwen 14B | Few-shot | Stereotype | 0.7211 | 0.6256 | -0.0955 |
| LLM | Qwen 14B | CoT | Hate Speech | 0.7393 | 0.6570 | -0.0824 |
| LLM | Qwen 14B | CoT | Stereotype | 0.7247 | 0.6804 | -0.0444 |
| LLM | Minerva 7B | Zero-shot | Hate Speech | 0.3367 | 0.3895 | +0.0528 |
| LLM | Minerva 7B | Zero-shot | Stereotype | 0.3546 | 0.3939 | +0.0393 |
| LLM | Minerva 7B | Few-shot | Hate Speech | 0.5553 | 0.5766 | +0.0214 |
| LLM | Minerva 7B | Few-shot | Stereotype | 0.3982 | 0.4583 | +0.0602 |
| LLM | Minerva 7B | CoT | Hate Speech | 0.5688 | 0.5964 | +0.0276 |
| LLM | Minerva 7B | CoT | Stereotype | 0.5772 | 0.6059 | +0.0287 |
| LLM | Velvet 14B | Zero-shot | Hate Speech | 0.7583 | 0.6030 | -0.1553 |
| LLM | Velvet 14B | Zero-shot | Stereotype | 0.5924 | 0.5238 | -0.0686 |
| LLM | Velvet 14B | Few-shot | Hate Speech | 0.7327 | 0.6910 | -0.0417 |
| LLM | Velvet 14B | Few-shot | Stereotype | 0.6887 | 0.5035 | -0.1852 |
| LLM | Velvet 14B | CoT | Hate Speech | 0.6557 | 0.6829 | +0.0273 |
| LLM | Velvet 14B | CoT | Stereotype | 0.6666 | 0.5996 | -0.0669 |

Nota: il domain shift è definito come Macro-F1 News meno Macro-F1 Twitter.
Per i Transformer i valori sono medie su seed 42, 123 e 999.
