# C3 - Scaling Qwen 7B vs 14B

| Strategia | Split | Task | Qwen 7B | Qwen 14B | Delta 14B - 7B |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Zero-shot | Validation | Hate Speech | 0.7399 | 0.7635 | +0.0236 |
| Zero-shot | Validation | Stereotype | 0.6951 | 0.7156 | +0.0205 |
| Zero-shot | Test Twitter | Hate Speech | 0.7197 | 0.7436 | +0.0239 |
| Zero-shot | Test Twitter | Stereotype | 0.7047 | 0.7410 | +0.0364 |
| Zero-shot | Test News | Hate Speech | 0.6890 | 0.7158 | +0.0268 |
| Zero-shot | Test News | Stereotype | 0.5293 | 0.7426 | +0.2132 |
| Few-shot | Validation | Hate Speech | 0.7249 | 0.7366 | +0.0116 |
| Few-shot | Validation | Stereotype | 0.6209 | 0.6931 | +0.0722 |
| Few-shot | Test Twitter | Hate Speech | 0.7314 | 0.7710 | +0.0396 |
| Few-shot | Test Twitter | Stereotype | 0.6431 | 0.7211 | +0.0780 |
| Few-shot | Test News | Hate Speech | 0.5137 | 0.5659 | +0.0523 |
| Few-shot | Test News | Stereotype | 0.5973 | 0.6256 | +0.0284 |
| CoT | Validation | Hate Speech | 0.6956 | 0.7594 | +0.0638 |
| CoT | Validation | Stereotype | 0.6419 | 0.6847 | +0.0428 |
| CoT | Test Twitter | Hate Speech | 0.7068 | 0.7393 | +0.0325 |
| CoT | Test Twitter | Stereotype | 0.7040 | 0.7247 | +0.0207 |
| CoT | Test News | Hate Speech | 0.6010 | 0.6570 | +0.0559 |
| CoT | Test News | Stereotype | 0.5469 | 0.6804 | +0.1335 |

Nota: le colonne riportano Macro-F1. Il confronto mantiene uguale la strategia di prompting e usa la configurazione locale disponibile per ciascun modello.
