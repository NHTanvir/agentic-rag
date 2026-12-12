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

## Ask a question

From a clone of this repository:

```bash
export ANTHROPIC_API_KEY=...
agentic-rag ask examples/docs "I bought a sale item. How long do I have to return it, and who pays?" --trace
```

This question needs two files. `--trace` shows each search and read on the way.

```python
from agentic_rag import Agent, Corpus

agent = Agent(Corpus.from_folder("docs"))
answer = agent.ask("How long do I have to return a sale item?")

print(answer.text)
print(answer.verified)     # True: Claude saw every line it cites
for step in answer.steps:
    print(step.tool, step.input)
```

## What the citation check does

Claude cites lines as `[refunds.md:3-3]`. The check confirms that a search or read really showed Claude those lines, so made-up files and line numbers are caught. It does **not** prove that the lines support the claim. Open the source for anything important.

`agentic-rag ask` exits with `1` when the answer has no citations or a bad one.

## Search from the command line

Search runs on your computer with BM25. It needs no API key, embeddings or vector database.

```bash
agentic-rag search docs "refund period"
```

It reads `.md`, `.rst` and `.txt` files. Hidden folders are skipped.

## Agentic RAG or normal RAG?

| | Normal RAG | Agentic RAG |
|---|---|---|
| Searches per question | one | as many as needed, up to `--max-steps` |
| Questions across several files | often misses a part | can follow from file to file |
| Cost and speed | one model call | several calls, slower |

Use normal RAG for simple lookups at high volume. Use this when questions need more than one search.

## Limits

- Search matches words, not meaning. Claude makes up for this by trying other words.
- All files are kept in memory. That suits thousands of pages, not millions.
- The tests use a stand-in for the Claude API. Answer quality has not been measured.

## Related

[contextual-retrieval-rag](https://github.com/NHTanvir/contextual-retrieval-rag) for hybrid search, [vectorless-rag](https://github.com/NHTanvir/vectorless-rag) for one long document, [rag-evaluation](https://github.com/NHTanvir/rag-evaluation) to score answers.

## License

MIT
