# RAG Study Assistant — Interview Preparation

## 30-second project pitch

> I built a local RAG Study Assistant with Streamlit. Users upload course PDFs, the app extracts and indexes their content in ChromaDB, then retrieves relevant passages to generate grounded answers or multiple-choice quizzes with source and page references. The project demonstrates the full RAG pipeline: ingestion, chunking, embeddings, vector search, prompt engineering, LLM generation, and a user interface.

## Architecture

```text
PDF upload
  → PyMuPDF text extraction
  → 500-character chunks with 50-character overlap
  → SentenceTransformer embeddings
  → ChromaDB (documents + embeddings + source/page metadata)

Question or quiz topic
  → same embedding model
  → semantic retrieval from ChromaDB
  → prompt containing retrieved context
  → Groq LLM
  → grounded answer or quiz
```

## What each file does

| File | Responsibility |
|---|---|
| `app.py` | Streamlit UI; upload/index PDFs, ask questions, generate and grade quizzes. |
| `src/extraction_and_chunking.py` | Extracts PDF text page by page and splits it into chunks. |
| `src/dep_index.py` | Embeds chunks and upserts them into ChromaDB. |
| `src/retrieve_chunks.py` | Retrieves chunks semantically similar to a question or quiz topic. |
| `src/build_promt.py` | Creates the context-grounded prompt for answers. |
| `src/generate_response.py` | Calls Groq to generate an answer. |
| `src/generate_quiz.py` | Generates and validates source-grounded quiz JSON. |
| `reset_db.py` | Deletes the local `mon_cours` ChromaDB collection. |

## Concepts to explain confidently

### RAG

RAG means Retrieval-Augmented Generation. Rather than relying only on an LLM's general knowledge, the application retrieves relevant passages from the uploaded courses and gives them to the model as context before generation. This makes answers more relevant, easier to update, and citable.

### Chunking

PDFs are split into approximately 500-character pieces with a 50-character overlap. A full document may be too large for a prompt and too broad for accurate retrieval. Overlap preserves information that lies near a chunk boundary.

### Embeddings and semantic search

The `all-MiniLM-L6-v2` embedding model turns text into numerical vectors. Text with similar meaning has nearby vectors, allowing the app to retrieve relevant material even if the user does not use the exact words from the PDF.

### Metadata and citations

Every chunk carries `source` and `page` metadata. This metadata travels through retrieval and prompt construction, enabling the UI and generated quiz to show where information came from.

### Deduplication

Each chunk gets an MD5 hash of its text as its ID. ChromaDB's `upsert` avoids duplicate chunks when the same document is indexed again.

### Why the same embedding model is used twice

Documents and queries must be embedded in the same vector space. Using the same model for indexing and retrieval makes vector similarity meaningful.

### Quiz generation

The quiz generator receives retrieved chunks, not the entire database. It instructs the LLM to create questions only from that context and return JSON containing four options, the correct option index, explanation, source, and page. The JSON is validated before the UI displays it.

### Streamlit session state

Streamlit reruns the script when users interact with widgets. `st.session_state` retains the generated quiz and submitted answers across reruns, so the quiz is not lost while a user selects answers.

## Common recruiter questions

### Why RAG instead of fine-tuning?

RAG is easier and cheaper to update: a new course only needs to be indexed, not used to retrain a model. It also makes it possible to attach sources to answers. Fine-tuning is more appropriate when changing a model's general behavior or style, rather than supplying changing knowledge.

### How do you reduce hallucinations?

The system retrieves relevant content and instructs the LLM to answer only from that context. The low temperature (`0.2`) also makes output more consistent. This reduces hallucination but cannot eliminate it completely.

### Why ChromaDB?

ChromaDB is a simple persistent local vector database that stores embeddings, documents, IDs, and metadata together. It is well suited to this local prototype; a multi-user production system would need a more scalable deployment design.

### What happens when the same PDF is uploaded twice?

Identical chunks receive the same content-hash ID. `upsert` updates existing records instead of creating duplicate vectors.

### What are the main limitations today?

- Retrieval can miss relevant information because of chunk boundaries or a low number of retrieved chunks.
- An LLM can still produce an incorrect answer or citation; citations are not independently verified yet.
- ChromaDB is local and not designed here for concurrent multi-user writes.
- The project does not yet have a full automated test suite or formal retrieval evaluation.

### How would you improve it for production?

- Add unit and integration tests, plus retrieval evaluation using a labeled question set.
- Experiment with chunk sizes, overlap, reranking, and metadata filters.
- Validate uploaded PDFs, add upload limits, and handle failures with better observability.
- Add authentication, isolate user data, and deploy the vector store and application for concurrent users.
- Verify citations programmatically against retrieved metadata rather than relying only on model output.

## Demo checklist

1. Start the app with `streamlit run app.py`.
2. Upload and index a course PDF.
3. Ask a question with a clear answer in the PDF.
4. Show the retrieved passages and their source/page information.
5. Switch to **Générer un quiz**, choose a topic, and create a quiz.
6. Submit answers and show the score, explanations, and citations.
7. Explain that the app retrieves semantic context first; it does not send the entire PDF directly to the LLM.

## Be precise and honest

Do not claim that RAG guarantees truth. Say that it grounds generation in retrieved material and makes answers easier to inspect. Also explain that the current app is a local prototype, while the improvements above would be needed for a production-ready multi-user system.
