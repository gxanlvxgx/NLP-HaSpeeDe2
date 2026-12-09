# D2 - Sarcasmo/ironia e odio implicito

| Split | Task | Euristica | N | Oro positivo | Oro negativo | Transformer corretti | LLM corretti | Entrambi errati | Solo Transformer | Solo LLM |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Test Twitter | Hate Speech | heuristic_sarcasm_or_irony | 304 | 128 | 176 | 244 | 219 | 31 | 54 | 29 |
| Test Twitter | Hate Speech | implicit_without_offensive_term | 513 | 513 | 0 | 437 | 470 | 20 | 23 | 56 |
| Test Twitter | Stereotype | heuristic_sarcasm_or_irony | 304 | 133 | 171 | 251 | 226 | 25 | 53 | 28 |
| Test Twitter | Stereotype | implicit_without_offensive_term | 483 | 483 | 0 | 397 | 388 | 25 | 70 | 61 |
| Test News | Hate Speech | heuristic_sarcasm_or_irony | 186 | 77 | 109 | 130 | 138 | 32 | 16 | 24 |
| Test News | Hate Speech | implicit_without_offensive_term | 149 | 149 | 0 | 33 | 70 | 69 | 10 | 47 |
| Test News | Stereotype | heuristic_sarcasm_or_irony | 186 | 69 | 117 | 142 | 141 | 26 | 19 | 18 |
| Test News | Stereotype | implicit_without_offensive_term | 149 | 149 | 0 | 75 | 82 | 42 | 25 | 32 |

Le euristiche non sono annotazioni umane: “sarcasmo/ironia” usa virgolette o poche frasi/marker lessicali; “implicito” indica oro positivo senza termini dispregiativi nella lista configurata nello script.
