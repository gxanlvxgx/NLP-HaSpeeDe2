# D6 - Coerenza delle spiegazioni CoT

| Coerenza | N |
| :--- | :---: |
| coherent | 12 |
| incoherent | 7 |
| ambiguous | 21 |
| missing | 0 |

| Rank | Split | Categoria | Gold (Hate Speech/Stereotype) | CoT prediction (Hate Speech/Stereotype) | Hate Speech stance | Coerenza |
| :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| 1 | Test Twitter | llm_only_correct | 11 | 10 | 1 | coherent |
| 2 | Test News | llm_only_correct | 01 | 01 | none | ambiguous |
| 3 | Test News | transformer_only_correct | 00 | 00 | none | ambiguous |
| 4 | Test Twitter | both_wrong | 11 | 00 | 0 | coherent |
| 5 | Test News | transformer_only_correct | 11 | 01 | 1 | incoherent |
| 6 | Test News | both_correct | 00 | 00 | 0 | coherent |
| 7 | Test Twitter | both_correct | 00 | 00 | none | ambiguous |
| 8 | Test Twitter | both_wrong | 10 | 11 | 1 | coherent |
| 9 | Test News | llm_only_correct | 11 | 00 | none | ambiguous |
| 10 | Test News | both_correct | 00 | 00 | 1 | incoherent |
| 11 | Test Twitter | transformer_only_correct | 11 | 10 | none | ambiguous |
| 12 | Test Twitter | both_correct | 00 | 00 | none | ambiguous |
| 13 | Test Twitter | both_wrong | 01 | 11 | 1 | coherent |
| 14 | Test News | llm_only_correct | 00 | 00 | none | ambiguous |
| 15 | Test News | both_wrong | 01 | 11 | 1 | coherent |
| 16 | Test Twitter | both_correct | 00 | 00 | none | ambiguous |
| 17 | Test Twitter | transformer_only_correct | 11 | 10 | none | ambiguous |
| 18 | Test Twitter | llm_only_correct | 00 | 01 | 1 | incoherent |
| 19 | Test Twitter | transformer_only_correct | 01 | 11 | none | ambiguous |
| 20 | Test News | llm_only_correct | 00 | 01 | none | ambiguous |
| 21 | Test News | transformer_only_correct | 01 | 00 | none | ambiguous |
| 22 | Test News | both_wrong | 11 | 10 | 1 | coherent |
| 23 | Test Twitter | both_correct | 11 | 11 | none | ambiguous |
| 24 | Test Twitter | transformer_only_correct | 00 | 11 | none | ambiguous |
| 25 | Test Twitter | llm_only_correct | 11 | 10 | 1 | coherent |
| 26 | Test Twitter | transformer_only_correct | 00 | 10 | 1 | coherent |
| 27 | Test News | transformer_only_correct | 00 | 00 | 1 | incoherent |
| 28 | Test News | both_wrong | 11 | 01 | 1 | incoherent |
| 29 | Test Twitter | both_correct | 00 | 00 | 1 | incoherent |
| 30 | Test Twitter | both_wrong | 10 | 11 | none | ambiguous |
| 31 | Test Twitter | both_wrong | 11 | 10 | 1 | coherent |
| 32 | Test News | both_correct | 00 | 00 | 0 | coherent |
| 33 | Test News | llm_only_correct | 11 | 01 | none | ambiguous |
| 34 | Test News | transformer_only_correct | 00 | 00 | 1 | incoherent |
| 35 | Test Twitter | llm_only_correct | 00 | 00 | none | ambiguous |
| 36 | Test News | both_wrong | 11 | 00 | none | ambiguous |
| 37 | Test News | both_correct | 00 | 00 | none | ambiguous |
| 38 | Test Twitter | llm_only_correct | 01 | 00 | none | ambiguous |
| 39 | Test News | both_correct | 11 | 11 | 1 | coherent |
| 40 | Test News | both_wrong | 11 | 00 | none | ambiguous |

Nota: le coppie sono nell'ordine Hate Speech/Stereotype. L'euristica usa marker lessicali italiani per la stance Hate Speech (ostile/diffamatoria vs non ostile/neutrale). Non analizza semanticamente la coerenza di ciascuna spiegazione né distingue causa/effetto nelle frasi.
