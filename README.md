# ถามกฎหมายใกล้ตัว: Thai Law RAG

Ask questions about Thai laws in everyday Thai and get back the exact sections (มาตรา) that answer them, plus, with an optional Gemini API key, a plain-language answer that cites each section.

**Live demo: [thai-law-rag.streamlit.app](https://thai-law-rag.streamlit.app)** (the first visit after a while can take a minute or two while the app wakes up and loads the model)

[![App screenshot: the question "หอพักเก็บค่าเช่าล่วงหน้าได้มากสุดกี่เดือน" returns the Dormitory Act, section 10, first](docs/app.png)](https://thai-law-rag.streamlit.app)

[![CI](https://github.com/Padjaphon-boonchoo/thai-law-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Padjaphon-boonchoo/thai-law-rag/actions/workflows/ci.yml)

> Third project in my portfolio, after [thailand-pm25-dashboard](https://github.com/Padjaphon-boonchoo/thailand-pm25-dashboard) (analysis + dashboard) and [pm25-forecast](https://github.com/Padjaphon-boonchoo/pm25-forecast) (ML model + API). This one is retrieval-augmented generation over Thai legal text.

## Why this project

Thai laws are public, but they are long, written in formal legal Thai, and spread across many Acts and amendments. People ask questions like *"can my dorm keep my deposit?"* or *"is posting fake news illegal?"*, while the law speaks of *"ผู้ประกอบกิจการหอพัก"* and *"ข้อมูลคอมพิวเตอร์อันเป็นเท็จ"*. This app bridges that gap: it finds the relevant sections and explains them, always pointing back to the source text.

## Two modes

| | No API key | With a Gemini API key |
|---|---|---|
| What you get | The most relevant sections, with full text | A short answer in Thai, citing sections like `[PDPA มาตรา 24]`, plus the sections it used |
| Cost | Free, runs fully offline after setup | Free tier of the Gemini API is enough for a demo |

The key is optional on purpose: anyone can try the search for free, and the answer mode can be switched on for a demo by pasting a key in the sidebar or adding it to Streamlit secrets.

## Corpus

8 Acts, **428 chunks** (one per section, plus preamble and reasons), downloaded from [Thai Wikisource](https://th.wikisource.org). Thai statutes are not copyrighted (Copyright Act B.E. 2537, section 7).

| Act | Sections |
|---|---:|
| พ.ร.บ.คุ้มครองข้อมูลส่วนบุคคล พ.ศ. 2562 (PDPA) | 96 |
| พ.ร.บ.ว่าด้วยการกระทำความผิดเกี่ยวกับคอมพิวเตอร์ พ.ศ. 2550 | 30 |
| ฉบับที่ 2 พ.ศ. 2560 (amendment) | 21 |
| พ.ร.บ.หอพัก พ.ศ. 2558 | 104 |
| พ.ร.บ.ป้องกันการทารุณกรรมและการจัดสวัสดิภาพสัตว์ พ.ศ. 2557 | 36 |
| พ.ร.บ.ควบคุมเครื่องดื่มแอลกอฮอล์ พ.ศ. 2551 | 45 |
| ฉบับที่ 2 พ.ศ. 2568 (amendment) | 44 |
| พ.ร.บ.ความเท่าเทียมระหว่างเพศ พ.ศ. 2558 | 36 |

## How it works

```
question ─► EmbeddingGemma (ONNX) ─► cosine similarity over 961 passages ─► top-k sections ─► Gemini (optional) ─► answer + citations
             (BM25 and a BM25 + embedding hybrid are also available and compared below)
```

1. **Chunking by section.** A มาตรา is what lawyers cite and what an answer should point to, so it is the unit of retrieval. The parser ([corpus.py](src/thai_law_rag/corpus.py)) tracks chapters (หมวด / ส่วน), converts Thai digits, and drops signatures and page footers.
2. **Amendments.** An amending Act quotes the new text of the sections it changes (`ให้ใช้ความต่อไปนี้แทน "มาตรา 14 ..."`). A naive parser treats those quotes as new sections. In amending Acts, only the next number in sequence starts a new section, so quoted text stays with the amending section. The prompt tells the model to prefer the newer text.
3. **Keyword search (BM25).** Thai has no spaces between words, so text is tokenized with PyThaiNLP `newmm`. Stopwords are removed, but negations such as `ไม่`, `ห้าม` and `เว้นแต่` are kept because they flip the meaning of a legal question.
4. **Semantic search (default).** Long sections are split into ~400-character passages, embedded with [EmbeddingGemma](https://huggingface.co/google/embeddinggemma-300m) through [fastembed](https://github.com/qdrant/fastembed) (ONNX, no PyTorch), and a section scores as its best passage. Passage embeddings are precomputed and committed, so the app only embeds the question.
5. **Hybrid.** Reciprocal Rank Fusion (k=60) of the BM25 and embedding rankings, available in the sidebar.
6. **Answer.** The top sections go to Gemini with instructions to answer only from them, cite every claim, and say so when the sections don't answer the question.

## Retrieval evaluation

How do you choose a retriever without guessing? I wrote **55 questions in everyday Thai** (the way people actually ask, not in legal wording) and listed, for each one, every section that answers it ([data/eval_questions.jsonl](data/eval_questions.jsonl)). Each retriever ranks all 428 sections; a question is a hit at *k* if a correct section is in the top *k*.

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR@10 | ms / query |
|---|---:|---:|---:|---:|---:|
| BM25 (PyThaiNLP `newmm`) | 0.45 | 0.62 | 0.67 | 0.54 | 1 |
| Dense: potion-multilingual-128M | 0.29 | 0.45 | 0.60 | 0.41 | <1 |
| Dense: paraphrase-multilingual-MiniLM-L12-v2 | 0.51 | 0.65 | 0.75 | 0.61 | 7 |
| Hybrid: BM25 + MiniLM | 0.47 | 0.69 | 0.78 | 0.61 | 7 |
| Hybrid: BM25 + EmbeddingGemma | 0.56 | 0.76 | 0.80 | 0.68 | 116 |
| Hybrid: BM25 + e5-large | 0.58 | 0.76 | 0.84 | 0.70 | 167 |
| **Dense: EmbeddingGemma-300m (used in the app)** | **0.73** | **0.93** | **0.98** | **0.84** | 120 |
| Dense: multilingual-e5-large | 0.84 | 0.98 | 1.00 | 0.91 | 162 |

Timings are from a GitHub Actions runner (CPU only); on an Apple-silicon laptop EmbeddingGemma takes about 20 ms per question.

Full report: [docs/retrieval_eval.md](docs/retrieval_eval.md). Large models are slow to embed on a laptop CPU, so the full comparison runs on GitHub Actions: [eval.yml](.github/workflows/eval.yml), started by hand from the Actions tab. Locally: `uv run law-eval --models <model> ...`.

What I learned:

- **Model choice matters more than anything else.** Recall@5 goes from 0.60 to 1.00 just by changing the embedding model, with the same chunks and the same questions.
- **The most accurate model is not the one deployed.** `multilingual-e5-large` is the best on every metric and finds a correct section in the top 5 for all 55 questions. But it is a 2.2 GB model with about 560M parameters, too heavy for the free Streamlit Community Cloud tier, and slower per question. EmbeddingGemma is close behind (54 of 55 in the top 5, MRR 0.84 vs 0.91) and runs in about 1 GB of RAM, so the app uses it. The retriever takes the model name as a parameter, so switching on bigger hardware is a one-line change in [config.py](src/thai_law_rag/config.py).
- **Hybrid search is not automatically better.** Fusing BM25 helps a weak embedding model (MiniLM: 0.75 to 0.78) but hurts a strong one (EmbeddingGemma: 0.98 to 0.80). BM25 needs the question to share words with the law, and everyday Thai rarely does: *"เจ้าของหอ"* vs *"ผู้ประกอบกิจการหอพัก"*. With equal weight in the fusion, its wrong guesses push correct sections down. So the app defaults to dense search and keeps hybrid and BM25 as options.
- **EmbeddingGemma's one miss** is *"แอดมินเพจปล่อยให้คนมาโพสต์เนื้อหาผิดกฎหมาย ต้องรับผิดด้วยไหม"*: the answer is the "service provider" (ผู้ให้บริการ) section, and nothing in the question says that a page admin counts as one.

## Run locally

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run streamlit run app.py
```

Optional, for the answer mode: get a free key at [Google AI Studio](https://aistudio.google.com/apikey), then either paste it in the sidebar or

```bash
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # and put your key in it
```

Rebuild the data from scratch:

```bash
uv run law-fetch --refresh   # download and parse the Acts -> data/sections.jsonl
uv run law-index             # precompute embeddings -> data/index/
uv run law-eval              # retrieval metrics -> docs/retrieval_eval.md
uv run pytest
```

## Project structure

```
app.py                     Streamlit chat UI
src/thai_law_rag/
  config.py                list of Acts, paths, default models
  corpus.py                download from Wikisource, split into sections
  retrieve.py              BM25, dense and hybrid retrievers
  generate.py              prompt and Gemini streaming
  evaluate.py              Recall@k / MRR on the question set
data/
  sections.jsonl           parsed corpus
  eval_questions.jsonl     55 questions with their correct sections
  index/                   precomputed embeddings
tests/                     parser and retrieval tests (no network, no model download)
```

## Limitations

- **Not legal advice.** The corpus is 8 Acts. It has no ministerial regulations (กฎกระทรวง), announcements or court decisions, which often hold the details (for example, many PDPA sections say "ตามที่คณะกรรมการประกาศกำหนด" and leave the specifics to later announcements).
- Amendments are separate documents. The model is told to prefer the newer text, but the original sections are not rewritten into a consolidated version.
- The question set is small (55) and written by one person, so the metrics have wide error bars and the numbers mostly serve to compare retrievers with each other.
- Wikisource text is proofread by volunteers; the official source is the Royal Gazette (ราชกิจจานุเบกษา).
