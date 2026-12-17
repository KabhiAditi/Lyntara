# Lyntara: Intelligent Natural Language to SQL Engine

Ask questions about a PostgreSQL database in plain English. Lyntara finds the relevant tables, generates the SQL with a locally served model, and checks your database privileges before running it.

## Features

- **Semantic schema retrieval:** table metadata is embedded with `BAAI/bge-large-en-v1.5` and searched in Qdrant.
- **Follow-up questions:** multi-turn questions are detected and rewritten into standalone ones.
- **Local SQL generation:** a QLoRA fine-tuned Qwen3-1.7B model served through Ollama (Q4_K_M).
- **Role-Based Access Control:** every statement is parsed with `sqlglot` and checked against PostgreSQL privileges. Unparseable SQL is denied.
- **Review before execution:** you see the SQL before you run it.

## How it works

<img width="407" height="781" alt="image" src="https://github.com/user-attachments/assets/1eba596d-2acc-44cb-b283-4b0e6cd2c17d" />


Before querying, the schema is indexed: extract, enrich with the Gemini API, embed, and store in Qdrant.

## Tech stack

| Layer | Technology |
|---|---|
| Backend | Python 3.10+, FastAPI, Uvicorn, psycopg2 |
| Frontend | Vite, Vanilla JavaScript, Server-Sent Events |
| Database | PostgreSQL |
| Vector store | Qdrant |
| Models | Qwen3-1.7B (Ollama), bge-large-en-v1.5 |
| Query classifier | Rule layer + LinearSVC (scikit-learn) |

## Getting started

### Prerequisites

- Python 3.10 or higher
- Node.js 18 or higher
- PostgreSQL
- Docker (for Qdrant)
- [Ollama](https://ollama.com) with the SQL model `lyntara-sql-1.7b:step1150` available locally
- Gemini and Groq API keys

### 1. Clone the repository

```bash
git clone https://github.com/<username>/<repository>.git
cd <repository>
```

### 2. Start Qdrant

```bash
docker run -p 6333:6333 qdrant/qdrant
```

### 3. Configure the environment

Create a `.env` file in the repository root. Do not commit it.

```env
GEMINI_API_KEY=your_gemini_key
GROQ_API_KEY=your_groq_key

ENABLE_CLASSIFIER=1
ENABLE_SQL_GENERATION=1

QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_COLLECTION=table

PGHOST=localhost
PGPORT=5432
PGDATABASE=your_database
PGUSER=your_user
PGPASSWORD=your_password

SCHEMA_MODE=embeddings
SCHEMA_TOP_K=5

OLLAMA_HOST=http://localhost:11434
LLM_MODEL=lyntara-sql-1.7b:step1150
```

Set `SCHEMA_MODE=full` to put every table in the prompt and skip Qdrant.

### 4. Run the backend

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r server/requirements.txt
uvicorn server.main:app --reload --port 8000
```

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r server/requirements.txt
uvicorn server.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs

### 5. Run the frontend

In a second terminal:

```bash
cd frontend-app
npm install
npm run dev
```

Open http://localhost:5173.

## Usage

1. Connect with your PostgreSQL credentials.
2. Run the indexing pipeline. Re-run it when the schema changes.
3. Type a question.
4. Review the generated SQL, then click **Execute**.

## API endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/connect` | POST | Check Qdrant and database credentials |
| `/api/schema` | GET | Get the indexed schema |
| `/api/pipeline/run` | POST | Index the schema |
| `/api/query` | POST | Generate SQL from a question |
| `/api/execute` | POST | Run SQL after the RBAC check |

## Tests

```bash
python -m unittest server/tests/test_rbac_service.py
```

The suite has 16 RBAC scenarios.

## Evaluation

Execution accuracy on 134 questions over the Chinook database, with dense retrieval:

| Model | As generated | With offline dialect repair | Median latency |
|---|---|---|---|
| Qwen3-1.7B (step-1150) | 56.7% | 64.9% | 3.6 s |
| Qwen3.5-9B (ckpt200) | 61.9% | 74.6% | 31.2 s |

Latency was measured on an Apple M2 with 16 GB of memory. The dialect repair was applied to saved predictions and is not yet part of the live execution path.

On a separate 8-question retrieval benchmark, `bge-large-en-v1.5` reached 100% Top-3 recall, against 87.5% for `all-MiniLM-L6-v2`.

## Limitations

- English questions and PostgreSQL only.
- Generated SQL can be wrong, so review it before running.
- The model was fine-tuned on SQLite-based data (Spider), which causes dialect errors such as double-quoted string literals.
- RBAC enforces whatever PostgreSQL grants. Use least-privilege, read-only roles.
- Multi-turn accuracy has not been measured end to end.

## Team
Ayush Mayekar, Aditi Gawari, Rutuja Kamale, Yash Lokare

Guide: Prof. Pankaj Vanwari
Ayush Mayekar, Aditi Gawari, Rutuja Kamale, Yash Lokare

Guide: Prof. Pankaj Vanwari, Department of Computer Engineering, Vidyalankar Institute of Technology, Mumbai (2026-27)
