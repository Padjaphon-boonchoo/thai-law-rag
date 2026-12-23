# Retrieval evaluation

55 questions in everyday Thai over 428 sections of 8 Acts. Recall@k: share of questions with a correct section in the top k. MRR@10: mean of 1/rank of the first correct section. Timings (CPU only) measured on Darwin arm64. Per-question ranks: [retrieval_eval_per_question.csv](retrieval_eval_per_question.csv).

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR@10 | ms / query |
|---|---:|---:|---:|---:|---:|
| BM25 (PyThaiNLP newmm) | 0.45 | 0.62 | 0.67 | 0.54 | 0 |
| Dense: embeddinggemma-300m | 0.73 | 0.93 | 0.98 | 0.84 | 46 |
| Hybrid (RRF): BM25 + embeddinggemma-300m | 0.56 | 0.76 | 0.80 | 0.68 | 46 |

## Questions the best retriever (Dense: embeddinggemma-300m) misses in the top 5

- แอดมินเพจปล่อยให้คนมาโพสต์เนื้อหาผิดกฎหมาย ต้องรับผิดด้วยไหม
