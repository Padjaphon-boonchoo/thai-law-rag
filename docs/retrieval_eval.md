# Retrieval evaluation

55 questions in everyday Thai over 428 sections of 8 Acts. Recall@k: share of questions with a correct section in the top k. MRR@10: mean of 1/rank of the first correct section.

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR@10 | ms / query |
|---|---:|---:|---:|---:|---:|
| BM25 (PyThaiNLP newmm) | 0.45 | 0.62 | 0.67 | 0.54 | 0 |
| Dense: embeddinggemma-300m | 0.73 | 0.93 | 0.98 | 0.84 | 23 |
| Hybrid (RRF): BM25 + embeddinggemma-300m | 0.56 | 0.76 | 0.80 | 0.68 | 23 |
| Dense: paraphrase-multilingual-MiniLM-L12-v2 | 0.51 | 0.65 | 0.75 | 0.61 | 4 |
| Hybrid (RRF): BM25 + paraphrase-multilingual-MiniLM-L12-v2 | 0.47 | 0.69 | 0.78 | 0.61 | 5 |
| Dense: potion-multilingual-128M | 0.29 | 0.45 | 0.60 | 0.41 | 0 |
| Hybrid (RRF): BM25 + potion-multilingual-128M | 0.38 | 0.58 | 0.69 | 0.52 | 0 |

## Questions the best retriever (Dense: embeddinggemma-300m) misses in the top 5

- แอดมินเพจปล่อยให้คนมาโพสต์เนื้อหาผิดกฎหมาย ต้องรับผิดด้วยไหม
