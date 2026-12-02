Hybrid RAG PDF Search Engine (6.0MBD71)

This is a local PDF search engine built in Python for my Programming in Python (6.0MBD71) course. It focuses on the retrieval part of Retrieval-Augmented Generation (RAG)—finding and ranking the most relevant sections from uploaded PDFs without needing an external LLM API key.

Why I Built This

When testing basic vector search on our university ordinance and M.Sc. syllabus PDFs, I noticed two things:

It handles meaning well. For example, asking "How much class presence is needed so I don't get detained?" brings up the 75% attendance rule at #1 even though the word "attendance" is not in the query.

It struggles with exact course codes. Asking "What topics are covered in 6.0MBD71?" missed the 6.0MBD71 syllabus page in the top 3 results.

To fix this, the app runs a three-stage retrieval pipeline and displays all three stages side by side in Streamlit.

How the Pipeline Works

PDF Chunking (chunk_pdf): Extracts text from uploaded PDFs using pypdf and splits each page into overlapping chunks of 140 words (moving forward by 100 words each step).

Stage 1 — Vector Search: Converts chunks and the user query into normalized embeddings using all-MiniLM-L6-v2. Similarity is calculated using a plain Python for loop (cosine_sim) instead of NumPy.

Stage 2 — Hybrid Search (BM25 + RRF): Runs keyword search with BM25Okapi using a custom tokenize function that strips filler words while keeping dots intact for codes like 6.0MBD71. Vector and BM25 rankings are merged in a Python dictionary using Reciprocal Rank Fusion (1.0 / (60 + rank + 1)).

Stage 3 — Cross-Encoder Reranking: Takes the top 10 hybrid results and re-scores them with cross-encoder/ms-marco-MiniLM-L-6-v2 to pick the best match. If the top score falls below -5.0, the app flags that no strong match was found.

Python Fundamentals Used

The core retrieval logic sticks to basic Python covered in the course (no NumPy, no custom classes):

Lists and tuples for storing chunks, tokens, and (doc_id, score) pairs

Dictionaries for accumulating RRF scores

for loops and if/else conditions for tokenization, dot-product similarity, and score filtering

Functions (tokenize, cosine_sim, chunk_pdf, show_top3) to keep the code modular

Libraries Used

streamlit (web interface)

pypdf (PDF text extraction)

sentence-transformers (all-MiniLM-L6-v2 and ms-marco-MiniLM-L-6-v2)

rank-bm25 (BM25 keyword ranking)

Running Locally

Install the dependencies and launch the Streamlit app:

pip install -r requirements.txt
streamlit run streamlit_app.py
