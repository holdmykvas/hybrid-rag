# Hybrid RAG Engine: Question Answering over the US Constitution

A local, fully offline Retrieval-Augmented Generation (RAG) system that answers questions about the US Constitution, built with **LlamaIndex, PostgreSQL + pgvector, Ollama and FastAPI**, and developed **evaluation-first**: every design decision was measured on a hand-checked test set.

**Headline results** (34 answerable test questions + 6 unanswerable):

| | Result |
|---|---|
| Retrieval hit rate @3 | **0.41 → 0.85** (baseline → final pipeline) |
| Answer correctness | **29/34** (manual review), 30/34 (LLM judge) |
| Unanswerable questions correctly refused | **6/6** |
| Answers grounded in retrieved sources | **28/31** (manual review) |

---

## Architecture

```
                 ┌──────────────┐
  constitution   │  ingest.py   │  PDF → 256-token chunks → bge-base embeddings
      .pdf  ───► │              │ ───────────────────────────────┐
                 └──────────────┘                                ▼
                                                   ┌──────────────────────────┐
                                                   │ PostgreSQL + pgvector    │
                                                   │  • vector index (dense)  │
                                                   │  • full-text index       │
                                                   └──────────────────────────┘
                                                                 │
 question ─► query rewrite ─► dense top-10 ─┐                    │
            ("21st Amendment"               ├─► reciprocal ─► reranker ─► top 3 ─► LLM ─► answer
             → "ARTICLE XXI")  keyword top-10┘    rank fusion   (cross-encoder)      (llama3.1,
                                                                                 grounded prompt)
                                     FastAPI  POST /ask  → answer + sources
```

| Component | Choice |
|---|---|
| Framework | LlamaIndex |
| Vector store | PostgreSQL 17 + pgvector (Docker), with Postgres full-text search for the keyword side |
| Embeddings | `BAAI/bge-base-en-v1.5` (768-dim, local) |
| Reranker | `BAAI/bge-reranker-base` (cross-encoder, local) |
| LLM | `llama3.1` 8B via Ollama, temperature 0 |
| API | FastAPI |
| Chunking | `SentenceSplitter`, 256 tokens, 30 overlap |

The retrieval pipeline is defined once in `rag_setup.py` and used by both the API and the evaluation scripts, so **the system that is evaluated is the system that is served**.

---

## Project structure

```
├── rag_setup.py        # models, prompt, vector stores, shared retrieval pipeline
├── ingest.py           # load PDF, chunk, embed, store in Postgres
├── query_rewrite.py    # maps "21st Amendment" / "article 7" to the corpus's "ARTICLE XXI" style
├── app.py              # FastAPI: POST /ask, GET /health
├── evaluate.py         # retrieval evaluation (hit rate per category)
├── compare.py          # which questions were fixed / broken between two runs
├── check_position.py   # diagnostic: where in a chunk the evidence sits
├── answer_eval.py      # runs the full pipeline on all 40 questions, saves answers + sources
├── judge.py            # LLM-as-judge: correctness and faithfulness
├── eval/
│   ├── test.json       # 40-question test set
│   └── results/        # saved results of every experiment
├── docker-compose.yml
└── requirements.txt
```

---

## How to run

**Requirements:** Python 3.12+, Docker Desktop, [Ollama](https://ollama.com).

```bash
# 1. Start Postgres with pgvector (mapped to port 5433)
docker compose up -d

# 2. Download the LLM
ollama pull llama3.1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Put constitution.pdf in data/ and ingest it (run once)
python ingest.py

# 5. Start the API
uvicorn app:app --reload
```

Then open `http://127.0.0.1:8000/docs` and try `POST /ask`:

```json
{ "question": "What is said in article 7?" }
```

The response contains the answer and the three source chunks it was based on.

> Note: check the settings at the top of `ingest.py` and `evaluate.py` (table name, chunk size, retrieval mode) before running them.

---

## Evaluation

### Test set

40 hand-written questions (`eval/test.json`) in five categories:

| Category | Count | What it tests |
|---|---|---|
| factual | 12 | plain facts, using some of the text's own words |
| identifier | 8 | questions naming an article or amendment by number |
| paraphrase | 8 | same kind of facts, phrased **without** the text's wording |
| multi_part | 6 | answers that need two places in the text |
| unanswerable | 6 | the Constitution doesn't say (e.g. number of Supreme Court justices) |

Each answerable question has a reference answer and a short **evidence phrase** copied from the PDF. Retrieval counts as a **hit** if the evidence phrase appears in one of the top 3 retrieved chunks. Every evidence phrase was verified against the extracted PDF text (whitespace-normalised, since the PDF breaks lines mid-sentence).

### Retrieval results (hit@3, 34 answerable questions)

| Step | Chunks | Hits | Rate |
|---|---|---|---|
| Dense search (baseline) | ~1024 tokens (35 chunks) | 14/34 | 0.41 |
| + hybrid search (dense + keyword, RRF) | ~1024 | 19/34 | 0.56 |
| + reranker over a pool of 10 | ~1024 | 20/34 | 0.59 |
| Dense search | **256 tokens** (141 chunks) | 23/34 | 0.68 |
| Hybrid search | 256 | 25/34 | 0.74 |
| Hybrid pool of 10 + reranker | 256 | 27/34 | 0.79 |
| **+ query rewriting (final)** | 256 | **29/34** | **0.85** |

Final pipeline per category: factual 11/12, identifier 7/8, paraphrase 6/8, multi_part 5/6.

### Answer results (full pipeline, LLM included)

| Metric | LLM judge | Manual review |
|---|---|---|
| Unanswerable questions refused ("I don't know") | — | **6/6** |
| Answerable questions refused | — | 3/34 (all three were retrieval misses) |
| Correct answers | 30/34 | **29/34** |
| Answers supported by retrieved sources | 25/31 | **28/31** |

Average latency: ~11 s per question on a local GPU (Ollama).

---

## What I learned

**1. Chunk size was the biggest single improvement.**
Going from ~1024-token chunks to 256-token chunks raised dense retrieval from 14/34 to 23/34, more than hybrid search or the reranker did on large chunks. A large chunk mixes many clauses, so its embedding is an average that isn't close to any single question.

**2. The reranker "didn't work", until I found out why.**
On large chunks the reranker gained only 1 question, even though the correct chunk was among the 10 candidates for 29 of 34 questions. Checking *where* the evidence sat inside the chunks showed the cause:

| Question | Evidence starts at character | Chunk length |
|---|---|---|
| q02 | 3,676 | 3,888 |
| q05 | 2,226 | 2,876 |
| q31 | 2,084 | 3,751 |

The cross-encoder only reads 2,000 characters, so the evidence was cut off before the model saw it. With 256-token chunks the reranker closed most of the gap to the candidate-pool ceiling (25 → 27, ceiling 30).

**3. Hybrid search was a pure gain.**
Compared with dense-only search, hybrid search fixed 5 questions and broke none. Keyword search wins on exact wording ("impeachment", "four Years"); dense search wins on paraphrases.

**4. Some failures are about the corpus, not the method.**
Users write "21st Amendment"; the PDF writes "ARTICLE [XXI.]". No retrieval method can match those. A 20-line query rewriter (numbers → Roman numerals, appended to the query) raised identifier retrieval from 5/8 to 7/8, again with 0 questions broken.

**5. The system fails safely.**
In all 3 cases where retrieval missed, the model answered "I don't know" instead of using its own knowledge, and it refused all 6 unanswerable questions.

**6. An LLM judge needs to be judged too.**
I used llama3.1 8B as an automatic judge and then reviewed its verdicts by hand. It caught the two real hallucinations, but also flagged 4 answers that quote the sources word for word, and missed one answer that contradicts its source. The manual review is therefore the reference; the judge is a fast first pass.

---

## Limitations

- **Small test set.** 34 answerable questions: a difference of one question is ~3 percentage points, so small differences are noise.
- **One document.** The PDF also contains ratification notes and proposed (never ratified) amendments, which add noise to retrieval.
- **Keyword search is Postgres full-text search** (`ts_rank`), not BM25.
- **"Article I"** stays hard: there is no number to rewrite, and Postgres treats "I" as an English stopword.
- **Remaining answer errors:** the model sometimes cites the wrong article/section label, once merged two dates from one sentence (q34), and once misread an eligibility clause (q22). Chunk metadata (e.g. `page_label`) is sent to the LLM and occasionally appears in answers.
- **Judge model:** the same 8B model generates and judges; a stronger, independent judge model would be more reliable.

---

*Author: Nikita Pohrebniak*