# E5 - Confusion Matrix

| Split | Task | Modello | TN | FP | FN | TP | N | Accuracy |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Test Twitter | Hate Speech | SVM | 408 | 233 | 97 | 525 | 1263 | 0.7387 |
| Test Twitter | Hate Speech | UmBERTo ST seed 42 | 490 | 151 | 81 | 541 | 1263 | 0.8163 |
| Test Twitter | Hate Speech | UmBERTo MTL seed 42 | 475 | 166 | 70 | 552 | 1263 | 0.8131 |
| Test Twitter | Hate Speech | Qwen 14B Zero-shot | 370 | 271 | 44 | 578 | 1263 | 0.7506 |
| Test Twitter | Stereotype | SVM | 413 | 281 | 89 | 480 | 1263 | 0.7070 |
| Test Twitter | Stereotype | UmBERTo ST seed 42 | 513 | 181 | 94 | 475 | 1263 | 0.7823 |
| Test Twitter | Stereotype | UmBERTo MTL seed 42 | 495 | 199 | 80 | 489 | 1263 | 0.7791 |
| Test Twitter | Stereotype | Qwen 14B Zero-shot | 479 | 215 | 112 | 457 | 1263 | 0.7411 |
| Test News | Hate Speech | SVM | 297 | 22 | 95 | 86 | 500 | 0.7660 |
| Test News | Hate Speech | UmBERTo ST seed 42 | 317 | 2 | 137 | 44 | 500 | 0.7220 |
| Test News | Hate Speech | UmBERTo MTL seed 42 | 315 | 4 | 100 | 81 | 500 | 0.7920 |
| Test News | Hate Speech | Qwen 14B Zero-shot | 294 | 25 | 93 | 88 | 500 | 0.7640 |
| Test News | Stereotype | SVM | 292 | 33 | 81 | 94 | 500 | 0.7720 |
| Test News | Stereotype | UmBERTo ST seed 42 | 298 | 27 | 86 | 89 | 500 | 0.7740 |
| Test News | Stereotype | UmBERTo MTL seed 42 | 302 | 23 | 101 | 74 | 500 | 0.7520 |
| Test News | Stereotype | Qwen 14B Zero-shot | 302 | 23 | 83 | 92 | 500 | 0.7880 |

Nota: TN = vero negativo, FP = falso positivo, FN = falso negativo, 
TP = vero positivo. 0 = non Hate Speech/non Stereotype; 
1 = classe positiva.
