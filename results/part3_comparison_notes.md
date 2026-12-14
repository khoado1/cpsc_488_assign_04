# Part 3.4 / 3.5 notes: GraphRAG vs conventional RAG

Both systems use the same 16 headlines (N01–N16), the same gpt-oss settings (temperature 0) and the same system prompt. GraphRAG (`graph_rag.py`) retrieves through SPARQL templates on `kg/graph.ttl`. Conventional RAG (`rag_qa.py`) reuses the Part 2 pipeline: MiniLM embeddings, a FAISS index, top 5 with cosine ≥ 0.30.

| # | Question type | GraphRAG | Vector RAG |
|---|---|---|---|
| Q1 | Direct: "Which company develops KTE-X19?" | Kite Pharma [N11, N15] ✔ | Kite, a Gilead subsidiary [N11, N15] ✔ (it also retrieved the irrelevant N05) |
| Q2 | Event / multi-entity: Kite's combination partners for Yescarta, and when | Pfizer 2018-01-18 [N06], Humanigen 2019-05-31 [N13], Kiniksa 2019-12-11 [N14] ✔ complete | Only Humanigen [N13] ✘ incomplete. It retrieved the Yescarta approval headlines N03/N04 (cosine 0.72/0.63) ahead of N06 and N14, which fell out of the top 5 |
| Q3 | Multi-hop: the FDA priority review: product, developer, owner, IIS | KTE-X19, Kite Pharma, Gilead Sciences, IIS −2 [N15] ✔ via the path News→Event→Product←develops←Company→subsidiaryOf→Company, plus Event→MarketImpact | Same answer [N15] ✔, because N15's headline states it all ("Kite's KTE-X19 … Kite Is A Gilead Co.") |

## Findings
- **Relevance:** the graph returns exactly the events that match all the question's entities and the event type (Partnership AND Kite AND Yescarta). Vector search ranks by overall wording, so headlines that mention Yescarta without being partnerships outrank real matches.
- **Accuracy and completeness:** both systems are tied on Q1 and Q3. GraphRAG wins on Q2, a list question where the answer is spread over several articles and top-k cuts some of them off.
- **Multi-hop:** GraphRAG really traverses the relationships. On Q3, vector RAG succeeded only because one headline happened to contain every hop. With a question like "who owns the developer of the product in N06?", the headlines would have to be joined, and N06 never says who makes Yescarta. In the graph, that link comes from N03/N04.
- **Explainability:** every GraphRAG answer comes with explicit triples (e.g. `Kite Pharma --subsidiaryOf--> Gilead Sciences`) plus news IDs. Vector RAG offers only similarity scores and headlines.
- **Limitations of GraphRAG:** it depends on extraction quality. One questionable LLM triple came up in the hand check: N05 "Gilead acquired Cell Design Labs", when the buyer was actually Kite. It also depends on the hand-written templates and keyword entity matching, so a question using a name or alias it doesn't know retrieves nothing. And it takes upfront work to build the ontology and graph. Vector RAG needs no schema and handles any wording, which is enough when a single article holds the answer.
