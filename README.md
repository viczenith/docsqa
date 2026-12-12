# DocsQA

Ask questions about your own documents and get short answers that cite where they came from. If the documents don't cover the question, it says so instead of guessing.

Drag a PDF, Markdown or text file into the page, and it's indexed in seconds and ready to question.

Built with FastAPI, LangChain, ChromaDB and any OpenAI-compatible model.

## How it works

1. **Ingest:** Markdown, text and PDF files are split into overlapping chunks, embedded, and stored in ChromaDB.
2. **Retrieve:** a question pulls the top matching chunks with relevance scores.
3. **Guardrail:** if no chunk is relevant enough, the app refuses straight away without calling the model.
4. **Answer:** the model returns structured output (an answer plus the numbers of the passages it used). Citations that don't match a retrieved passage are dropped, and an answer with no valid citation is treated as a refusal.

## Evaluation

`evals/questions.json` holds labelled questions, including some the documents can't answer. `evals/run_eval.py` reports:

| Metric | What it checks |
| --- | --- |
| Retrieval hit rate | The right document is in the top-k chunks |
| Answer accuracy | Answerable questions contain the expected facts and cite the right document |
| Refusal accuracy | Unanswerable questions get "I couldn't find that in the documents." |

### Results

Run on 12 December 2026 with `gpt-4o-mini` and `all-MiniLM-L6-v2` embeddings, top-k 3, on the sample documents (12 questions: 9 answerable, 3 not covered by the documents):

| Metric | Score |
| --- | --- |
| Retrieval hit rate | 9/9 (100%) |
| Answer accuracy | 9/9 (100%) |
| Refusal accuracy | 3/3 (100%) |

The sample set is small on purpose, so the scores show the pipeline works end to end rather than how it would do on a large corpus. Add your own documents and questions to `evals/questions.json` to test it on harder material.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # add your LLM_API_KEY (Windows: copy .env.example .env)

python -m app.ingest             # index data/docs
uvicorn app.main:app             # open http://localhost:8000
```

Evaluate and test:

```bash
python -m evals.run_eval --retrieval   # retrieval only, no API key needed
python -m evals.run_eval               # full run, needs LLM_API_KEY
pytest                                 # offline tests, no key or model download
```

To use your own documents, upload them in the page, or put them in `data/docs` (or set `DOCS_DIR`) and run the ingest step again.

## API

`POST /ask` with `{"question": "..."}` returns:

```json
{
  "answer": "Full-time staff get 20 working days of paid annual leave per year.",
  "sources": [{"number": 1, "source": "hr-handbook.md", "page": 1, "score": 0.71, "snippet": "..."}],
  "refused": false
}
```

Documents:

| Method | Path | What it does |
| --- | --- | --- |
| `GET` | `/documents` | List indexed documents and their passage counts |
| `POST` | `/documents` | Upload a PDF, `.md` or `.txt` file (up to 10 MB) and index it; re-uploading a name replaces the old version |
| `DELETE` | `/documents/{name}` | Remove a document and its passages |

Uploads are checked for type, size and readable text (scanned PDFs without a text layer are rejected with a clear message), and file names are cleaned so they can't escape the documents folder.

`GET /health` returns the number of indexed chunks.

## Project layout

```
app/
  config.py      settings from environment variables
  embeddings.py  HuggingFace embeddings, plus a hash embedder for offline tests
  ingest.py      load, split and index documents
  rag.py         retrieval, guardrail, structured answers, citation checks
  main.py        FastAPI app
  static/        single-page UI
evals/           labelled questions and the evaluation script
tests/           offline tests (retrieval, guardrails, upload API) with a fake model
data/docs/       sample documents (a fictional company handbook)
```
