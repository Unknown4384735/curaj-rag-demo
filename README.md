# Hybrid RAG PDF Search Engine (6.0MBD71)

I built this project for my Programming in Python (6.0MBD71) coursework to see how retrieval works inside a RAG (Retrieval-Augmented Generation) pipeline.

Rather than calling an external LLM API to generate paragraphs, this app focuses on the retrieval side-taking uploaded PDFs, breaking them into chunks, and ranking the most relevant section locally using basic Python structures.

## How the Search Pipeline Works

When you upload one or more text-based PDFs (such as university ordinances and syllabus files), `streamlit_app.py` extracts the text with `pypdf` and splits each page into 140-word chunks using a 100-word step (giving a 40-word overlap so sentences do not get cut off cleanly).

Each query then runs through three stages side by side:

1. **Vector Search (Meaning):** Encodes the chunks and question with `all-MiniLM-L6-v2` (normalized vectors) and compares them using a plain Python `for` loop in `cosine_sim`. This works well when the wording is different from the PDF, like matching "class presence" to "attendance".
2. **Hybrid Search (Vector + BM25 + RRF):** Pure vector search often struggles with exact strings like course codes. To fix that, `tokenize` cleans the text while keeping dots (`.`) intact for codes like `6.0MBD71`, and `BM25Okapi` scores exact keyword matches. Both ranked lists are combined in a dictionary using Reciprocal Rank Fusion: `1 / (60 + rank)` (with 1-based rank positions).
3. **Cross-Encoder Reranker:** Takes the top 10 results from Hybrid Search and re-scores each `(query, chunk)` pair together using `cross-encoder/ms-marco-MiniLM-L-6-v2`. If the highest score is below `-5.0`, the app warns that no strong match was found.

## Test Queries Used

Tested on the M.Sc. CS (BDA) syllabus and university ordinance PDFs:

- **Meaning-based query:** *"How much class presence is needed so I don't get detained?"*  
  Vector search picks up the meaning and puts the 75% attendance rule at #1.
- **Exact course code query:** *"What topics are covered in 6.0MBD71?"*  
  Basic vector search misses `6.0MBD71` in the top 3. Hybrid Search brings it to #2, and the Cross-Encoder reranker moves it to #1.

*(Note: Cosine similarity, RRF scores, and Cross-Encoder logits sit on different scales, so the columns compare ranking order rather than raw score size.)*

## Python Basics Used

I wrote the core logic with syllabus fundamentals, avoiding NumPy and custom classes:

- **Lists & Tuples:** Storing PDF chunks, stop words, tokens, and `(doc_id, score)` pairs.
- **Dictionaries:** Holding each chunk's title/text and accumulating RRF scores.
- **Loops & Conditions:** Text cleaning, dot-product calculation in `cosine_sim`, keyword filtering, and the `-5.0` score cutoff.
- **Functions:** `tokenize`, `cosine_sim`, `chunk_pdf`, `load_models`, `build_index`, and `show_top3`.

## Libraries Used

- `streamlit` (web interface)
- `pypdf` (PDF text extraction)
- `sentence-transformers` (`all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2`)
- `rank-bm25` (`BM25Okapi`)

## Running Locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
