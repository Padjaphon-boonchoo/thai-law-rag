# Retrieval evaluation

55 questions in everyday Thai over 428 sections of 8 Acts. Recall@k: share of questions with a correct section in the top k. MRR@10: mean of 1/rank of the first correct section.

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR@10 | ms / query |
|---|---:|---:|---:|---:|---:|
| BM25 (PyThaiNLP newmm) | 0.45 | 0.62 | 0.67 | 0.54 | 1 |
| Dense: embeddinggemma-300m | 0.73 | 0.93 | 0.98 | 0.84 | 120 |
| Hybrid (RRF): BM25 + embeddinggemma-300m | 0.56 | 0.76 | 0.80 | 0.68 | 116 |
| Dense: paraphrase-multilingual-MiniLM-L12-v2 | 0.51 | 0.65 | 0.75 | 0.61 | 7 |
| Hybrid (RRF): BM25 + paraphrase-multilingual-MiniLM-L12-v2 | 0.47 | 0.69 | 0.78 | 0.61 | 7 |
| Dense: potion-multilingual-128M | 0.29 | 0.45 | 0.60 | 0.41 | 0 |
| Hybrid (RRF): BM25 + potion-multilingual-128M | 0.38 | 0.58 | 0.69 | 0.52 | 1 |
| Dense: multilingual-e5-large | 0.84 | 0.98 | 1.00 | 0.91 | 162 |
| Hybrid (RRF): BM25 + multilingual-e5-large | 0.58 | 0.76 | 0.84 | 0.70 | 167 |

## Questions the best retriever (Dense: multilingual-e5-large) misses in the top 5

- none
