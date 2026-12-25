# DocuMind — RAG starter with cited answers

DocuMind answers questions from a document set and cites the exact paragraph
each answer came from. If the documents contain no relevant passage, it says
so instead of making an answer up. Retrieval quality is measured with
`recall@k`, so quality is a number, not a vibe.

This is a deliberately small, dependency-free starter slice built to learn
retrieval properly before adding embeddings and an LLM: paragraph chunking,
TF-IDF retrieval, citations (`source#paragraph`), honest refusal, and a
`recall@5` evaluator. No API key or install needed.

## Example

```python
from documind import DocuMind

docs = [("handbook.md",
         "Refunds are issued within 14 days of approval.\n\n"
         "Shipping takes 3 to 5 business days.")]

print(DocuMind(docs).answer("How long do refunds take?"))
# {'answer': 'Refunds are issued within 14 days of approval.',
#  'citations': ['handbook.md#p1']}
```

## How it works

1. **Chunk** — each document is split into paragraphs; every chunk keeps its
   source name and paragraph number (`handbook.md#p1`).
2. **Retrieve** — TF-IDF scoring ranks chunks against the question.
3. **Answer with citation** — the top passage is returned with the IDs of
   the passages it came from, so any answer can be checked against the source.
4. **Refuse honestly** — no matching passage means
   `{"answer": "No relevant passage found.", "citations": []}`.
5. **Evaluate** — `recall_at_k(engine, labelled, k=5)` reports how often the
   expected passage appears in the top-k results for labelled questions.

## Tests

```bash
python -m pytest -q   # 3 tests
```

The tests cover: the citation points to the right passage, `recall@5` on a
small labelled set, and honest refusal on an unrelated question.

## Limitations and next steps

- Retrieval is TF-IDF word matching, not embeddings — synonyms can be missed.
- No PDF upload, API, or UI yet; documents are passed in as text.
- Next: replace TF-IDF with embeddings (keeping the same
  `search`/`answer` contract), add PDF upload with a small FastAPI `/ask`
  endpoint returning answer + citations, grow the labelled set to 20 real
  questions from one document set, and record a short demo.

## Author

Zain Ul Abideen — BS Data Science, UET Lahore.
GitHub: https://github.com/zainulabideenab9-cloud ·
LinkedIn: https://www.linkedin.com/in/zain-ul-abideen-data-scientist/
