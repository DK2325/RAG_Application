# RAG Application

Ask questions about your own documents. Upload a PDF, Word or text file and get answers drawn from it, with the passages they came from. Built on retrieval-augmented generation (RAG) using NVIDIA's hosted models, FAISS for vector search, and Streamlit for the web interface.

## Features

- **PDF, DOCX, TXT and Markdown files**, including tables in Word documents.
- **Answers with sources.** Every answer cites the numbered passages it used, and the app shows them.
- **Document-only mode.** When it's on, questions the document can't answer get "Not mentioned in the document." When it's off, they fall back to the model's general knowledge, clearly labelled as such.
- **Whole-document tasks.** Requests like "Summarize this document" or "List the key points" run over the full document instead of a few passages.
- **Query expansion.** The model rewrites your question into several search queries to find more relevant passages, with its reasoning turned off so this step stays fast. It's skipped for short documents, where every passage is used anyway.
- **Fast repeat questions.** Each uploaded file is embedded once and cached by its SHA-256 hash.
- **Command-line tool** for asking questions against a prebuilt index.

## How it works

```
document ─► extract text ─► split into chunks ─► embed (passage) ─► FAISS index
                                                                        │
question ─► expand into search queries ─► embed (query) ─► search ──────┘
                                                              │
                                    top passages ─► LLM ─► answer with citations
                                                              │
                              not in the document? ─► "Not mentioned" or general knowledge
```

| Step | Default |
|------|---------|
| Chunking | 1,000 characters with 150 overlap (`RecursiveCharacterTextSplitter`) |
| Embeddings | `nvidia/nemotron-3.5-embed-1b`, 2,048 dimensions |
| Search | Cosine similarity (FAISS inner product on normalised vectors), top 5 distinct passages |
| Answers | `nvidia/nemotron-3.5-super-vl-120b-a12b`, low reasoning effort |
| Query expansion | Same model with reasoning off, up to 4 extra queries |

## Setup

Requirements: Python 3.11 or newer, and an NVIDIA API key from [build.nvidia.com](https://build.nvidia.com).

```bash
git clone https://github.com/DK2325/RAG_Application
cd RAG_Application
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Provide your API key as an environment variable:

```bash
export NVIDIA_API_KEY=nvapi-...          # Windows PowerShell: $env:NVIDIA_API_KEY = "nvapi-..."
```

or copy `.env.example` to `.env` and fill it in. `.env` is git-ignored; never commit it.

## Usage

### Web app

```bash
streamlit run app.py
```

Upload a file in the sidebar (or use the sample `data.txt`), type a question, and press **Get answer**. The sidebar has two options:

- **Use only the uploaded document**: on by default once you upload a file.
- **Search with extra related queries**: query expansion, on by default.

### Command line

Build an index once, then ask questions:

```bash
python embed_chunks.py                 # indexes data.txt
python embed_chunks.py report.pdf      # or any PDF, DOCX, TXT or MD file

python rag_ans.py "Which vector databases are mentioned?"
python rag_ans.py --doc-only "What is the capital of France?"
python rag_ans.py                      # prompts for the question
```

`rag_ans.py` options: `--doc-only` (never use general knowledge), `--no-expand` (search with the question only), `--index-dir DIR`, `-v` (detailed logs). The index records which embedding model built it, and `rag_ans.py` refuses to use an index built with a different model.

### Docker

```bash
docker compose up --build        # with NVIDIA_API_KEY set in your shell
```

The app is then on http://127.0.0.1:8501. The container runs as a non-root user, has a health check, and listens on localhost only.

## Deployment on AWS

The production setup runs the container on **AWS EC2** behind **Nginx** as a reverse proxy, with **HTTPS from Let's Encrypt** and an automatic HTTP-to-HTTPS redirect. The NVIDIA API key is stored in **AWS Secrets Manager** and read at startup through an **IAM role** attached to the instance, so no secret is hardcoded in the code, the image or the server. The role's policy allows reading that one secret and nothing else.

```
Browser ──HTTPS──► Nginx (Let's Encrypt) ──► Docker: Streamlit app ──► NVIDIA API
                                                   │
                                        IAM role ──► Secrets Manager
```

See [deploy/README.md](deploy/README.md) for the step-by-step guide. `deploy/setup-ec2.sh` sets up a fresh Ubuntu instance with one command.

## Configuration

All settings are environment variables (or `.env` entries). Only the API key is required.

| Variable | Default | Purpose |
|----------|---------|---------|
| `NVIDIA_API_KEY` | (required, unless `AWS_SECRET_ID` is set) | Your NVIDIA API key |
| `AWS_SECRET_ID` | (empty) | Name or ARN of an AWS Secrets Manager secret holding the key, either as plain text or as `{"NVIDIA_API_KEY": "..."}`. Used only when `NVIDIA_API_KEY` isn't set. |
| `AWS_REGION` | (empty) | Region of that secret, e.g. `ap-south-1` |
| `EMBED_MODEL` | `nvidia/nemotron-3.5-embed-1b` | Embedding model. Rebuild the index after changing it. |
| `LLM_MODEL` | `nvidia/nemotron-3.5-super-vl-120b-a12b` | Chat model |
| `RAG_CHUNK_SIZE` | `1000` | Characters per chunk |
| `RAG_CHUNK_OVERLAP` | `150` | Characters shared between neighbouring chunks |
| `RAG_TOP_K` | `5` | Passages used per answer |
| `LLM_EXPANSION_REASONING` | `none` | Reasoning effort for query expansion: `none`, `low`, `high` |
| `LLM_ANSWER_REASONING` | `low` | Reasoning effort for answers |
| `NVIDIA_TIMEOUT` | `60` | Seconds to wait for each API response |
| `NVIDIA_MAX_RETRIES` | `3` | Retries for rate limits, server errors and dropped connections |
| `NVIDIA_BASE_URL` | `https://integrate.api.nvidia.com/v1` | API endpoint |

If you switch to a chat model that doesn't accept the `reasoning_effort` field, set both reasoning variables to an empty value so the field isn't sent.

## Project structure

```
.
├── app.py               Streamlit web app
├── rag_ans.py           Command-line question answering
├── embed_chunks.py      Builds the index for the command-line tool
├── rag/
│   ├── config.py        Settings from environment variables, with validation
│   ├── client.py        NVIDIA API client: embeddings, chat, retries, readable errors
│   ├── documents.py     PDF, DOCX and text extraction, and chunking
│   ├── index.py         FAISS index: search, save and load
│   └── pipeline.py      Query expansion, retrieval, answering and fallbacks
├── deploy/              AWS EC2 guide, Nginx config, IAM policy, setup script
├── Dockerfile           Container image
├── docker-compose.yml   Runs the container (localhost only, behind Nginx)
├── tests/               Offline tests (no API key needed)
├── data.txt             Sample document
├── .env.example         Template for your settings
├── requirements.txt     Runtime dependencies
└── requirements-dev.txt Test dependencies
```

## Development

```bash
pip install -r requirements-dev.txt
pytest
```

The tests use a fake API client, so they run offline in a few seconds and don't use API credits. They also run on GitHub Actions for every push and pull request.

## Troubleshooting

| Message | What to do |
|---------|-----------|
| `NVIDIA_API_KEY is not set` | Set the environment variable or add it to `.env`. |
| `NVIDIA rejected the API key (401)` | The key is wrong or revoked. Create a new one at build.nvidia.com. |
| `The model ... has been retired (410)` or `... not available (404)` | NVIDIA no longer serves that model to your account. Set `EMBED_MODEL` or `LLM_MODEL` to a current one. |
| `NVIDIA's rate limit was reached (429)` | The client already retried. Wait a minute and try again. |
| `No index found` | Run `python embed_chunks.py` first. |
| `The index was built with ... but EMBED_MODEL is ...` | Rebuild the index with `python embed_chunks.py`. |
| `No text could be extracted` | The file has no text layer (for example, a scanned PDF). Run OCR on it first. |

## Acknowledgments

- Embeddings and language models served by [NVIDIA API Catalog](https://build.nvidia.com)
- Vector search by [FAISS](https://github.com/facebookresearch/faiss)
- Text splitting by [LangChain Text Splitters](https://python.langchain.com/)
- Web interface by [Streamlit](https://streamlit.io/)
