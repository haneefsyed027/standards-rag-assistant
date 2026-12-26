# 0011. Hybrid search: our own Reciprocal Rank Fusion, compared with LangChain

- **Date:** 2026-12-26
- **Status:** Accepted
- **Requirements:** FR-9, FR-12, NFR-1

## Context
ADR 0001 chose to merge vector and keyword search with Reciprocal Rank Fusion (RRF). ADR 0010
showed that each misses different questions: vector misses Q11, keyword misses Q6 and Q18.

The design named LangChain for retrieval. Merging two lists is only a few lines of Python, so the
question was whether LangChain finds more, or whether our own code is enough.

## Decision
**Keep our own hybrid search as the default**, unless LangChain is clearly better. It is not: it
gives the same rank on all 21 questions, and needs 17 more packages.

1. **Score.** A chunk scores the sum of 1/(60 + rank) over the lists it is in, with rank counted
   from 1. A chunk in only one list gets only that term. Only ranks are used, because cosine
   similarity and BM25 scores are on different scales.
2. **Ties.** Chunks with equal scores stay in the order they are first seen: the vector list from
   top to bottom, then the keyword list. LangChain does the same.
3. **Sizes.** Each method gives its top 20 and hybrid search returns its top 20. The answer step
   will take the top 8.
4. **LangChain stays as a comparison only**, in the optional group `compare`. A plain `uv sync`
   does not install it, and the evaluation then skips it with a note. It searches the same saved
   chunks through our own embedder, with our `split_words` and the same context line, so that only
   its BM25 and its merging are compared.

## Result
[Results file](../../eval/results/retrieval-2026-12-26-2206.json), 21 questions, top 20:

| Method | Hit@5 | MRR | Not in top 5 |
| --- | --- | --- | --- |
| Vector | 20/21 (95%) | 0.863 | Q11 |
| Keyword | 19/21 (90%) | 0.810 | Q6, Q18 |
| **Hybrid (ours, default)** | **21/21 (100%)** | 0.855 | none |
| Hybrid (LangChain) | 21/21 (100%) | 0.855 | none |

Hybrid and vector search differ on five questions:

| Question | Vector rank | Keyword rank | Hybrid rank | |
| --- | --- | --- | --- | --- |
| Q11 | 8 | 3 | 4 | better, now in the top 5 |
| Q12 | 2 | 1 | 1 | better |
| Q15 | 2 | 1 | 1 | better |
| Q6 | 1 | 14 | 5 | worse |
| Q18 | 1 | 10 | 2 | worse |

**Why hybrid gains a hit but loses a little MRR.** RRF rewards chunks that both methods like.

- That helps Q11. It needs two sections, and vector search had the second one only at rank 8.
  Keyword search had it at 3, which lifts it to 4.
- It hurts when one method is right and the other is not. For Q6, vector search puts the right
  section first, but keyword search puts it 14th, because the question says "Super commutation"
  and the standard says "Supercommutation". Four chunks from another section are fairly high in
  both lists, so they pass it. Q18 is the same on a smaller scale: first and 10th loses to a chunk
  that is third and 7th.

Hit rate only asks whether the answer is in the top 5, so Q6 at rank 5 still counts in full. MRR
counts 1/rank, so Q6 falls from 1 to 0.2. That one drop outweighs the gains on Q11, Q12 and Q15.
The model reads the top 8 chunks, so having the right section among them matters more here than
having it first.

## Proposals for the answer step (not built, values unchanged)
The design compares "scores" with a margin *m* (0.10) and a threshold *t*. RRF scores are at most
2/61 (0.033), so neither works on them as they are.

- **Margin *m*:** divide the RRF score by its maximum, 2/61, to get a scale from 0 to 1. Without
  this, *m* = 0.10 would treat all chapters as equal. With it, the best two chapters were within
  0.10 in 6 of the 11 questions whose top 8 had several chapters. *m* stays 0.10, to be tuned in
  week 4.
- **Threshold *t*:** use the best vector similarity, not the RRF score. RRF only knows the order,
  and some chunk is always first, even for a question the standard does not answer. The best chunk
  scored 0.94 to 1.00 on this scale for all 21 questions, and a chunk that is first in one list
  always gets at least 0.5. Whether vector similarity separates the two kinds of question is not
  tested yet: it needs the unanswerable questions (T21).

## Alternatives considered
- **LangChain as the default:** the same ranks, more packages, and no scores returned, which the
  chapter ordering needs. Its `BM25Retriever` is in `langchain-community`, which warns that it is
  no longer actively maintained. It also returns 20 chunks even when no word matches.
- **Vector search only:** simpler and a slightly higher MRR, but it misses Q11.
- **Giving vector search more weight:** might help Q6 and Q18, but 21 questions are too few to tune
  on. Look at it again with the 50-question set (T21).

## Consequences
- Both methods run for every question. No new packages in the app.
- One question is about 5 points of hit rate, so 21/21 against 20/21 is a small difference. Check
  it again with the 50-question set.
- Q6 is only just in the top 5. Making "Super commutation" match "Supercommutation" in keyword
  search is worth trying.
