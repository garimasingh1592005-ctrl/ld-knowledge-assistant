"""Minimal RAG engine: TF-IDF retrieval + personalisation + optional LLM answer."""
import os, re, glob
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity

MIN_SCORE = 0.08  # below this, say "not in knowledge base" instead of guessing


def load_chunks(kb_dir="kb"):
    """Split every markdown file into chunks at '## ' headings."""
    chunks = []
    for path in sorted(glob.glob(os.path.join(kb_dir, "*.md"))):
        text = open(path, encoding="utf-8").read()
        for part in re.split(r"\n(?=## )", text):
            part = part.strip()
            if not part:
                continue
            title, _, body = part.partition("\n")
            chunks.append({"source": os.path.basename(path),
                           "title": title.lstrip("# ").strip(),
                           "text": body.strip()})
    return chunks


def stem_tokens(text):
    """Tiny stemmer so 'measure' matches 'measuring', 'trainings' matches 'training'."""
    out = []
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in ENGLISH_STOP_WORDS:
            continue
        for suf in ("ing", "ed", "es", "s", "e"):
            if w.endswith(suf) and len(w) - len(suf) >= 4:
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


class Retriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.vec = TfidfVectorizer(tokenizer=stem_tokens, token_pattern=None, ngram_range=(1, 2))
        self.matrix = self.vec.fit_transform(
            [c["title"] + " " + c["text"] for c in chunks])

    def search(self, query, profile=None, k=3):
        # Basic personalisation: add the user's skill gaps to the query with
        # lower influence, and lightly boost chunks that match them.
        q = self.vec.transform([query])
        scores = cosine_similarity(q, self.matrix)[0]
        if profile and profile.get("skill_gaps"):
            gap_q = self.vec.transform([" ".join(profile["skill_gaps"])])
            scores = scores + 0.05 * cosine_similarity(gap_q, self.matrix)[0]
        top = scores.argsort()[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in top]


SYSTEM = ("You are an L&D assistant for an industrial company. Answer ONLY from the "
          "provided context. If the context does not contain the answer, say you do "
          "not know. Use simple language suitable for a shopfloor worker. Cite sources "
          "by file name.")


def answer(query, retriever, profile=None):
    hits = [(c, s) for c, s in retriever.search(query, profile) if s >= MIN_SCORE]
    if not hits:
        return {"text": "I could not find this in the knowledge base, so I won't guess. "
                        "Please ask your supervisor or the L&D team.", "sources": []}
    context = "\n\n".join(f"[{c['source']}] {c['title']}\n{c['text']}" for c, _ in hits)
    sources = sorted({c["source"] for c, _ in hits})
    key = os.getenv("ANTHROPIC_API_KEY")
    if key:
        try:
            import anthropic
            who = (f"User role: {profile.get('role')}, experience: {profile.get('level')}, "
                   f"skill gaps: {', '.join(profile.get('skill_gaps', [])) or 'none'}.") if profile else ""
            msg = anthropic.Anthropic(api_key=key).messages.create(
                model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"), max_tokens=500,
                system=SYSTEM,
                messages=[{"role": "user",
                           "content": f"{who}\n\nContext:\n{context}\n\nQuestion: {query}"}])
            return {"text": msg.content[0].text, "sources": sources}
        except Exception as e:  # fall back to retrieval-only answer
            print("LLM call failed, using extractive answer:", e)
    best = hits[0][0]
    return {"text": f"**{best['title']}**\n\n{best['text']}", "sources": sources}


def recommend(retriever, profile, k=3):
    """Personalised recommendations: modules most related to the user's skill gaps."""
    if not profile.get("skill_gaps"):
        return []
    return [c for c, s in retriever.search(" ".join(profile["skill_gaps"]), None, k) if s > 0]


if __name__ == "__main__":
    r = Retriever(load_chunks())
    prof = {"role": "Operator", "level": "Junior", "skill_gaps": ["safety", "equipment"]}
    for q in ["What PPE do I need?", "How do we keep knowledge when seniors retire?",
              "How to measure if training worked?", "What is the cafeteria menu?"]:
        out = answer(q, r, prof)
        print("Q:", q, "\nA:", out["text"][:130].replace("\n", " "), "\nSources:", out["sources"], "\n")
    print("Recommended:", [c["title"] for c in recommend(r, prof)])
