# RAG Study Assistant 

A RAG (Retrieval-Augmented Generation) chatbot that answers questions about your course PDFs, with grounded answers and source citations (document + page number).

Built to demonstrate practical RAG / LLM engineering skills: PDF ingestion, chunking, embeddings, vector search, prompt engineering, and generation — end to end, with a Streamlit interface.

## Features

-  Upload one or several course PDFs
-  Semantic search across all indexed documents (multi-course knowledge base)
-  Grounded answers generated with Groq (`openai/gpt-oss-20b`)
-  Source citation — every answer points back to the exact document and page
-  Anti-hallucination guardrail — the assistant says when the answer isn't in the course content, instead of making things up
-  Deduplication — re-indexing the same PDF never creates duplicate chunks (content-hash based IDs)
-  Conversation history with expandable source passages, kept separately for each selected document
-  Interactive quizzes with one question at a time, immediate explanations, progress, scores, and retry

## Tech stack

| Layer | Tool |
|---|---|
| PDF extraction | PyMuPDF (`fitz`) |
| Chunking | LangChain (`RecursiveCharacterTextSplitter`) |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Vector store | ChromaDB (persistent, local) |
| LLM generation | Groq API (`openai/gpt-oss-20b`) |
| UI | Streamlit |

## Project structure

```
rag-study-assistant/
├── app.py                      # Streamlit app (entry point)
├── reset_db.py                 # utility script to wipe the vector store
├── data/                       # (optional) local PDFs for notebook testing
├── notebooks/
│   └── exploration.ipynb       # exploration / development notebook
├── src/
│   ├── extraction_and_chunking.py   # extract_and_chunk(file_path)
│   ├── dep_index.py                 # index_chunks(chunks, metadatas, collection, model)
│   ├── retrieve_chunks.py           # retrieve_chunks(question, collection, model, n_results=5)
│   ├── build_promt.py               # build_prompt(question, chunks, metadatas)
│   ├── generate_response.py         # generate_answer(prompt, groq_client)
│   └── generate_quiz.py             # generate_quiz(topic, chunks, metadatas, groq_client)
├── eval/
│   ├── dataset.json                 # 25 golden test cases (15 FR, 5 EN, 5 out-of-scope)
│   ├── metrics.py                   # Hit@k, Recall@k, MRR, NDCG@k, citation & judge helpers
│   └── run_eval.py                  # offline retrieval eval, config sweep & LLM-as-a-judge
├── tests/
│   └── test_eval_metrics.py         # unit tests for evaluation metrics
├── vectorstore/                # ChromaDB persistent storage (gitignored)
├── .env                        # GROQ_API_KEY (gitignored)
├── .gitignore
└── requirements.txt
```

## How the pipeline works

1. **Extraction + chunking** (`extract_and_chunk`) — the PDF is read page by page with PyMuPDF, and each page's text is split into ~500-character chunks. Every chunk keeps track of its source filename and page number.
2. **Deduplication + indexing** (`index_chunks`) — each chunk gets a stable ID from an MD5 hash of its own text. Identical content always produces the same ID, so re-indexing the same document never creates duplicates (`collection.upsert` overwrites instead of adding).
3. **Retrieval** (`retrieve_chunks`) — the question is embedded with the same model as the chunks, and ChromaDB returns the most semantically similar chunks across *all* indexed documents.
4. **Prompt construction** (`build_prompt`) — the retrieved chunks are tagged with their source/page and assembled into a prompt that instructs the LLM to answer only from the given context, and to say so if the answer isn't there.
5. **Generation** (`generate_answer`) — the prompt is sent to Groq, which returns a grounded, cited answer.

## Setup

```bash
git clone https://github.com/Mouad-Karma/rag-study-assistant.git
cd rag-study-assistant

conda create -n rag-assistant python=3.11
conda activate rag-assistant
pip install -r requirements.txt
```

Create a `.env` file at the project root:
```
GROQ_API_KEY=your_groq_api_key_here
```

## Running the app

```bash
streamlit run app.py
```

Then in the browser:
1. Upload a course PDF in the sidebar
2. The PDF is indexed automatically — wait for the confirmation message
3. Ask a question in **Discussion** — answers remain in the conversation with expandable source passages
4. Switch to **Quiz interactif**, enter a topic, and create a quiz. Validate each answer to see its explanation, then review your score or replay the quiz

While a PDF is selected in the uploader, questions focus on that document. Short PDFs are provided in full to support overview questions. Remove the PDF from the uploader to search across all indexed documents; removing it does not delete it from the index.

## Resetting the vector store

If you want to wipe all indexed documents and start fresh (useful after testing, or if the database gets into a confusing mixed state):

```bash
python3 reset_db.py
```

This deletes the `mon_cours` ChromaDB collection. The app will recreate an empty one automatically the next time it starts. Note: this only clears the *index* — your original PDFs on disk are untouched, so you can just re-upload and re-index them.

**Tip:** if you experiment in the notebook, consider using a separate collection name there (e.g. `mon_cours_test`) so notebook experiments never pollute the collection the Streamlit app uses.

## Evaluation

The project includes a reproducible evaluation harness in `eval/` built around a 25-question golden dataset (`eval/dataset.json`) grounded in `data/cloud_course.pdf` (197 pages): 15 French questions, 5 English cross-lingual questions, and 5 out-of-scope questions to test the anti-hallucination guardrail. It uses an ephemeral in-memory ChromaDB instance so it never modifies `vectorstore/`.

### Running the evaluation

```bash
# Offline retrieval evaluation (no API calls, ~20s)
python eval/run_eval.py

# Compare chunking / top-k configurations side by side
python eval/run_eval.py --compare

# Full end-to-end evaluation (retrieval + Groq generation + LLM-as-a-judge + abstention)
python eval/run_eval.py --with-generation

# Run unit tests for evaluation metrics
python -m unittest discover -s tests -v
```

### Baseline retrieval benchmark (`all-MiniLM-L6-v2` on `cloud_course.pdf`)

| Config | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR | NDCG@5 | Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline (`500/50`, `k=5`) | 270 | 55.00% | 70.00% | 75.00% | 0.6183 | 0.6509 | 11.0 |
| larger chunks (`1000/150`, `k=5`) | 191 | 55.00% | 65.00% | 75.00% | 0.6167 | 0.6496 | 11.0 |
| small chunks (`300/50`, `k=5`) | 404 | 60.00% | 75.00% | 80.00% | 0.6708 | 0.7031 | 12.3 |
| baseline `top_k=10` (`500/50`, `k=10`) | 270 | 55.00% | 70.00% | 75.00% | 0.6350 | 0.6509 | 11.3 |

**Key findings from the baseline run:**
- **Language gap**: English queries achieve `100% Hit@5 (MRR 1.00)`, whereas French queries score `66.67% Hit@5 (MRR 0.4911)` because `all-MiniLM-L6-v2` is English-centric.
- **Chunk granularity**: Smaller chunks (`300/50`) improve `Hit@5` from `75% → 80%` and `MRR` from `0.6183 → 0.6708` on slide-style PDFs.
- **Failure modes**: Missed French queries highlight two concrete next improvements — switching to a multilingual embedding model and adding hybrid search (BM25 + dense) with reranking.

## Known limitations

- Retrieval quality depends on chunk boundaries — a chunk that's cut mid-definition can occasionally cause the assistant to miss information that technically exists in the document. Increasing `n_results` in `retrieve_chunks` helps but doesn't fully solve this.
- ChromaDB's local persistent client is well suited to single-user, local use. It isn't designed for concurrent multi-user writes at scale.
- Source citation relies on the LLM reading the `[Source: ..., page ...]` tags in the prompt correctly — it isn't a programmatically guaranteed link, so citations should be treated as generally reliable rather than 100% verified.

## Roadmap

- [x] Retrieval & RAG evaluation harness (`eval/` with Hit@k, Recall@k, MRR, NDCG@k, and LLM-as-a-judge)
- [x] Quiz generation from indexed content
- [ ] Hybrid search (BM25 + dense) + cross-encoder reranking & multilingual embeddings
- [ ] Agentic version with LangGraph (RAG v2)
- [ ] MLflow integration for experiment tracking
- [ ] Optional Docker packaging
