# D4 - Citazioni, negazioni e ambiguita linguistica

| Split | Task | Euristica | N | Oro positivo | Oro negativo | UmBERTo corretti | Qwen corretti | Entrambi errati | Solo UmBERTo | Solo Qwen |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Test Twitter | Hate Speech | possible_quotation | 365 | 146 | 219 | 292 | 266 | 37 | 62 | 36 |
| Test Twitter | Hate Speech | negation | 601 | 309 | 292 | 476 | 443 | 66 | 92 | 59 |
| Test Twitter | Hate Speech | ambiguity_marker | 39 | 17 | 22 | 32 | 29 | 2 | 8 | 5 |
| Test Twitter | Stereotype | possible_quotation | 365 | 152 | 213 | 298 | 272 | 31 | 62 | 36 |
| Test Twitter | Stereotype | negation | 601 | 284 | 317 | 467 | 450 | 54 | 97 | 80 |
| Test Twitter | Stereotype | ambiguity_marker | 39 | 17 | 22 | 26 | 26 | 7 | 6 | 6 |
| Test News | Hate Speech | possible_quotation | 221 | 85 | 136 | 158 | 167 | 35 | 19 | 28 |
| Test News | Hate Speech | negation | 54 | 23 | 31 | 33 | 39 | 12 | 3 | 9 |
| Test News | Hate Speech | ambiguity_marker | 2 | 1 | 1 | 1 | 2 | 0 | 0 | 1 |
| Test News | Stereotype | possible_quotation | 221 | 75 | 146 | 168 | 172 | 27 | 22 | 26 |
| Test News | Stereotype | negation | 54 | 17 | 37 | 44 | 49 | 2 | 3 | 8 |
| Test News | Stereotype | ambiguity_marker | 2 | 1 | 1 | 1 | 2 | 0 | 0 | 1 |

Nota: le euristiche sono riproducibili ma non sostituiscono una vera 
annotazione di citazione/negazione/ambiguita. Le virgolette cercano testo 
citato o riportato; i pattern negazione/ambiguita sono lessicali.
