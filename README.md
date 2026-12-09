# Enterprise AI & RAG Foundations: Labs

Companion code for **Enterprise AI & RAG Foundations** by Md Saif Zaman and Md Arif Hossen,
Book 1 of *The Enterprise AI Engineering Series*.
The book: <https://leanpub.com/enterprise-ai-and-rag-foundations>

Every chapter of the book ends with a lab. Together they build **PolicyDesk**, a policy assistant that
answers in Bangla, Banglish, and English and cites its sources.

## Quick start

You need Python 3.9 or later. Nothing else for the core labs: they use only the standard library, run
offline, and need no GPU and no paid API.

```bash
git clone https://github.com/kanzakalab/book01-rag-foundations-labs
cd book01-rag-foundations-labs
make check        # runs every lab's tests, offline, in a few seconds
```

Without `make`: `python3 -m unittest discover -s labs -p "test_*.py" -v`

## Layout

| Folder | What it holds |
|---|---|
| `labs/ch00` … `labs/ch16` | One folder per chapter: the code and its tests |
| `labs/shared` | The fictional Ledgerline policies, golden set, glossary, and sample data the labs use |
| `labs/solutions` | Worked solutions to the exercises (Appendix F) |
| `labs/real` | Optional runs with real tools: Ollama and PostgreSQL with pgvector (Appendix G) |

## Optional: real tools

```bash
docker compose -f labs/real/docker-compose.yml up -d
pip install -r labs/real/requirements.txt
```

See `VERSIONS.md` for the versions the labs were last tested with.

## Errata and feedback

Corrections are listed in `VERSIONS.md`. For reviews, feedback, and questions about the book or the
series: review@kanzaka.com

## License

- Code: MIT, see `LICENSE`.
- The data and documents in `labs/shared/`: CC BY-NC 4.0, see `labs/shared/LICENSE.md`.

Ledgerline, PolicyDesk, and all people, policies, and numbers in the data are fictional. The policies are the
rules of an imaginary company, not tax, legal, or financial advice.
