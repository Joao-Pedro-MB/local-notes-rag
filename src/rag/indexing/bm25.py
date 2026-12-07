"""BM25 keyword search over Chunk text, scored by the bm25s library.

Embeddings match meaning; BM25 matches the exact words. It finds the Chunks that contain the
Query's words, favouring words that few Chunks contain.

Tokenization, the same for Chunks and Queries:
  - lowercase the text;
  - a word is a run of letters and digits, or several such runs joined by @ . - _ or / with no
    space between: pass@k, top-k, bge-small-en-v1.5, raw/notes;
  - a joined word yields itself and then each of its parts, so "pass@k" gives pass@k, pass, k.
    The whole word lets exact jargon match exactly; its parts let "top k" still find "top-k".
There is no stemming and no stop-word list, because IDF already makes a word found in most
Chunks count for little.

The scores are bm25s's "lucene" method, the formula of Lucene 8+. It scores a Chunk D by
summing, over each distinct Query term t that D contains,

    idf(t) * f / (f + k1 * (1 - b + b * |D| / avgdl))

where f is how often t occurs in D, |D| is D's length in tokens and avgdl is the average length.
This leaves out the constant factor (k1 + 1) of the textbook Okapi BM25 numerator, which does
not affect the ranking. IDF never goes negative:

    idf(t) = ln(1 + (N - n + 0.5) / (n + 0.5))      N Chunks, n of which contain t

The original Robertson–Spärck Jones IDF drops the "1 +" and turns negative once a term is in
more than half the Chunks, which would penalize a Chunk for containing a Query word.
"""

import re

import bm25s

# Elasticsearch's defaults (rank_bm25 uses k1 = 1.5; the literature suggests 1.2 to 2.0).
K1 = 1.2  # saturation: each repeat of a word adds less, and the total never exceeds the word's IDF
B = 0.75  # length normalization: 0 ignores length, 1 scales fully by length relative to average

PART = re.compile(r"[^\W_]+")  # a run of letters and digits (\w without the underscore)
WORD = re.compile(r"[^\W_]+(?:[@.\-_/][^\W_]+)*")  # parts joined by @ . - _ / with no space


def tokenize(text):
    """Lowercased words, where a joined word also yields its parts: "pass@k" -> pass@k, pass, k."""
    tokens = []
    for word in WORD.findall(text.lower()):
        parts = PART.findall(word)
        if len(parts) > 1:
            tokens.append(word)
        tokens.extend(parts)
    return tokens


class BM25:
    """bm25s's scores for a list of Chunk texts, and the BM25 ranking of a Query against them."""

    def __init__(self, chunk_texts):
        token_lists = [tokenize(text) for text in chunk_texts]
        self.vocabulary = {token for tokens in token_lists for token in tokens}
        self.scorer = bm25s.BM25(method="lucene", k1=K1, b=B)
        # bm25s raises on Chunks without a single word between them; no Query could match those.
        if self.vocabulary:
            self.scorer.index(token_lists, show_progress=False)

    def rank(self, query):
        """(position, score) for every Chunk containing a Query term, best first.

        Each distinct Query term counts once. A stable sort keeps ties in Chunk order.
        """
        # bm25s would count a repeated term twice, and cannot score a list with no known term.
        terms = [term for term in dict.fromkeys(tokenize(query)) if term in self.vocabulary]
        if not terms:
            return []
        scores = self.scorer.get_scores(terms)
        matches = [(position, float(score)) for position, score in enumerate(scores) if score > 0]
        return sorted(matches, key=lambda match: -match[1])
