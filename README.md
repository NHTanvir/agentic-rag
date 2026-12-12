# agentic-rag: agentic RAG in Python with checked citations

[![CI](https://github.com/NHTanvir/agentic-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/NHTanvir/agentic-rag/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**agentic-rag** lets Claude search and read your documents in a loop until it can answer a question. Then it checks every citation against the lines Claude really saw.

## What is agentic RAG?

Normal RAG searches once and answers from whatever came back. If that search missed, the answer is wrong. In agentic RAG the model gets search as a tool: it can try other words, open a file to read more, and follow a lead from one document to the next.

```mermaid
flowchart LR
    Q[Question] --> C[Claude]
    C -->|search, read, list| D[Your documents]
    D --> C
    C --> A[Answer with citations]
    A --> V[Check each citation]
```

## Install

```bash
pip install git+https://github.com/NHTanvir/agentic-rag
```

## Search from the command line

Search runs on your computer with BM25. It needs no API key, embeddings or vector database.

```bash
agentic-rag search docs "refund period"
```

It reads `.md`, `.rst` and `.txt` files. Hidden folders are skipped.

## License

MIT
