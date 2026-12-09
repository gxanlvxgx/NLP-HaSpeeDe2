# D3 - Combinazioni delle etichette Hate Speech/Stereotype

| Split | Gold (Hate Speech/Stereotype) | N | UmBERTo esatto | Qwen esatto | Entrambi esatti | Solo UmBERTo | Solo Qwen | Entrambi errati |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Test Twitter | 00 | 551 | 401 (72.78%) | 295 (53.54%) | 246 | 155 | 49 | 101 |
| Test Twitter | 01 | 90 | 25 (27.78%) | 15 (16.67%) | 5 | 20 | 10 | 55 |
| Test Twitter | 10 | 143 | 40 (27.97%) | 56 (39.16%) | 21 | 19 | 35 | 68 |
| Test Twitter | 11 | 479 | 389 (81.21%) | 374 (78.08%) | 317 | 72 | 57 | 33 |
| Test News | 00 | 291 | 271 (93.13%) | 264 (90.72%) | 249 | 22 | 15 | 5 |
| Test News | 01 | 28 | 10 (35.71%) | 4 (14.29%) | 2 | 8 | 2 | 16 |
| Test News | 10 | 34 | 2 (5.88%) | 11 (32.35%) | 2 | 0 | 9 | 23 |
| Test News | 11 | 147 | 33 (22.45%) | 49 (33.33%) | 20 | 13 | 29 | 85 |

Distribuzione delle predizioni, nell'ordine Hate Speech/Stereotype (00 = 0/0; 01 = 0/1; 10 = 1/0; 11 = 1/1):

| Split | Modello | 00 | 01 | 10 | 11 | N |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Test Twitter | UmBERTo ST seed 42 | 474 | 97 | 133 | 559 | 1263 |
| Test Twitter | Qwen 14B Zero-shot | 323 | 91 | 268 | 581 | 1263 |
| Test News | UmBERTo ST seed 42 | 375 | 79 | 9 | 37 | 500 |
| Test News | Qwen 14B Zero-shot | 333 | 54 | 52 | 61 | 500 |