# Grounded RAG Lab

A Python and FastAPI project for document retrieval and source-grounded question answering.

## Features

- Document ingestion and text chunking
- Local keyword retrieval using BM25
- Answers with supporting source references
- Browser interface for trying the workflow
- Automated tests with GitHub Actions
- Docker support

The default retrieval mode runs locally without a paid model API.

## Run locally

Requires Python 3.11 or newer.

```bash
git clone https://github.com/purvaparekh111/grounded-rag-lab.git
cd grounded-rag-lab
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install and start:

```bash
python -m pip install -e .
python -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000 in your browser.

## Run tests

```bash
python -m unittest discover -s tests -v
```

## Project structure

- `app/` — application and retrieval code
- `app/web/` — browser interface
- `tests/` — automated tests
- `.github/workflows/` — continuous integration

## Author

Purvaa Parekh

[Portfolio](https://purvaa-parekh-portfolio.vercel.app/)
