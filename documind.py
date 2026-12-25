"""DocuMind starter: dependency-free TF-IDF retrieval with citations + recall@k.
Swap TfidfIndex for embeddings later; the citation/eval contract stays the same."""
import math, re
from collections import Counter, defaultdict

STOP = {"how","long","do","does","the","a","an","is","are","what","when","many","much","take","takes","within","of","to","in","on","for"}
def tokens(text):
    # light stemming so "refund" matches "refunds"
    return [t[:-1] if len(t) > 3 and t.endswith("s") else t
            for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]

class DocuMind:
    def __init__(self, docs):  # docs: list of (source_name, text)
        self.chunks = []
        for name, text in docs:
            for i, para in enumerate([p.strip() for p in text.split("\n\n") if p.strip()]):
                self.chunks.append({"id": f"{name}#p{i+1}", "source": name, "text": para})
        df = Counter()
        self.tf = []
        for c in self.chunks:
            counts = Counter(tokens(c["text"])); self.tf.append(counts)
            df.update(counts.keys())
        n = len(self.chunks)
        self.idf = {t: math.log((n + 1) / (d + 1)) + 1 for t, d in df.items()}

    def search(self, query, k=5):
        q = Counter(tokens(query)); scores = []
        for i, counts in enumerate(self.tf):
            s = sum(q[t] * counts.get(t, 0) * self.idf.get(t, 0) ** 2 for t in q)
            norm = math.sqrt(sum((v * self.idf.get(t, 0)) ** 2 for t, v in counts.items())) or 1
            scores.append((s / norm, i))
        return [{**self.chunks[i], "score": round(s, 4)}
                for s, i in sorted(scores, reverse=True)[:k] if s > 0]

    def answer(self, query, k=3):
        hits = self.search(query, k)
        if not hits: return {"answer": "No relevant passage found.", "citations": []}
        return {"answer": hits[0]["text"],
                "citations": [h["id"] for h in hits]}

def recall_at_k(engine, labelled, k=5):
    """labelled: list of (query, expected_chunk_id). Returns mean recall@k."""
    if not labelled: return 0.0
    return sum(any(h["id"] == exp for h in engine.search(q, k))
               for q, exp in labelled) / len(labelled)
