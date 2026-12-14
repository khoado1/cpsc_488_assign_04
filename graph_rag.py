"""Part 3.3 / 3.4: GraphRAG question answering over the Gilead / Kite Pharma knowledge graph.

Steps (numbers match the assignment):
  (1) take a natural-language question
  (2) find the entities in it by keyword matching against the names in the
      graph (companies, products, regulators) plus event-type keywords
      ("partner" -> Partnership, "priority review" -> RegulatoryReview, ...)
  (3) run predefined SPARQL templates on kg/graph.ttl:
        EVENTS     events that involve all matched entities (news, type, IIS)
        DEVELOPERS who develops a product and who owns that developer
        CHAIN      multi-hop: news -> event -> product <- developer -> parent,
                   and event -> market impact (IIS) -> company
  (4) collect the news articles linked to the retrieved events
  (5) build a context of graph facts + supporting headlines
  (6) send context and question to gpt-oss
  (7) print the answer with the news IDs it cites

Run from the project folder (NRP_KEY must be set unless --no-llm):
    python graph_rag.py                      # the three report questions
    python graph_rag.py "Who develops Yescarta?"
    python graph_rag.py --no-llm             # retrieval only, no API call
Answers are saved to results/graph_rag_answers.json.
"""

import argparse
import json
import os
import re
from pathlib import Path

import requests
from rdflib import Graph, Namespace

import common

ROOT = Path(__file__).resolve().parent
GRAPH_PATH = ROOT / "kg" / "graph.ttl"
OUT_PATH = ROOT / "results" / "graph_rag_answers.json"
FIN = Namespace("http://example.org/fin#")
PREFIX = "PREFIX fin: <http://example.org/fin#>\n"

# The three report questions: direct, event / multi-entity, multi-hop.
QUESTIONS = [
    "Which company develops KTE-X19?",
    "Which companies did Kite Pharma partner with to test combinations with Yescarta, and when?",
    "The FDA granted a priority review for a Kite product. Which product was it, which "
    "company develops it, which company owns that developer, and what market impact "
    "(IIS) was associated with that news?",
]

# Extra spellings people use in questions -> fin:name in the graph.
ALIASES = {
    "gilead": "Gilead Sciences",
    "kite": "Kite Pharma",
    "food and drug administration": "FDA",
    "nci": "National Cancer Institute",
    "sangamo": "Sangamo Therapeutics",
    "juno": "Juno Therapeutics",
    "axi-cel": "Yescarta",
}

# Question keywords -> event class in the ontology.
EVENT_KEYWORDS = {
    "priority review": "RegulatoryReview",
    "waiting period": "RegulatoryReview",
    "approv": "RegulatoryApproval",
    "partner": "Partnership",
    "collaborat": "Partnership",
    "acqui": "Acquisition",
    "purchase": "Acquisition",
    "buy": "Acquisition",
    "trial": "ClinicalTrialResult",
    "study": "ClinicalTrialResult",
    "filing": "Filing",
    "application": "Filing",
}

# Shared with rag_qa.py so both systems get the same instructions.
SYSTEM_PROMPT = """You answer questions about financial news using ONLY the context given.
The context has retrieved information: knowledge-graph facts and/or news
headlines. Each headline has an ID like N05. Cite the IDs that support each part of your
answer in square brackets, e.g. [N03]. If the context does not contain the
answer, say so. Keep the answer to a few sentences."""

# ------------------------------------------------------------ SPARQL templates

EVENTS = """
SELECT ?news ?id ?date ?headline ?event ?type ?iis WHERE {
    ?news fin:reports ?event ; fin:newsId ?id ; fin:publishedDate ?date ;
          fin:headline ?headline .
    ?event a ?cls ; fin:hasMarketImpact ?m .
    ?m fin:iisScore ?iis .
    BIND(STRAFTER(STR(?cls), "#") AS ?type)
    %s
} ORDER BY ?date"""

EVENT_PARTS = """
SELECT ?p ?name WHERE {
    VALUES ?p { fin:involves fin:relatesTo fin:decidedBy }
    <%s> ?p ?x . ?x fin:name ?name .
}"""

DEVELOPERS = """
SELECT ?company ?product ?parent WHERE {
    ?c fin:develops ?prod ; fin:name ?company .
    ?prod fin:name ?product .
    OPTIONAL { ?c fin:subsidiaryOf ?o . ?o fin:name ?parent }
    VALUES ?prod { %s }
}"""

CHAIN = """
SELECT ?product ?developer ?parent ?iis ?impacted WHERE {
    <%s> fin:relatesTo ?prod ; fin:hasMarketImpact ?m .
    ?prod fin:name ?product .
    ?m fin:iisScore ?iis .
    OPTIONAL { ?m fin:impactOn ?ic . ?ic fin:name ?impacted }
    OPTIONAL { ?dev fin:develops ?prod ; fin:name ?developer .
               OPTIONAL { ?dev fin:subsidiaryOf ?o . ?o fin:name ?parent } }
}"""


def run(g: Graph, query: str):
    return list(
        g.query(
            PREFIX + "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n" + query
        )
    )


def short(term) -> str:
    return str(term).split("#")[-1]


# ------------------------------------------------------------ (2) entities


def find_entities(g: Graph, question: str) -> dict:
    """Keyword-match the question against node names, aliases and event keywords."""
    text = " " + re.sub(r"[‐-―]", "-", question.lower()) + " "
    names = {}
    for kind in ("Company", "ProductOrService", "Regulator"):
        for node in g.subjects(FIN.name, None):
            if (node, None, FIN[kind]) in g:
                names[str(g.value(node, FIN.name))] = (node, kind)

    found = {}  # name -> (node, kind)
    candidates = {n.lower(): n for n in names} | {a: n for a, n in ALIASES.items()}
    # Longest first so "Kite Pharma" wins over "Kite".
    for key in sorted(candidates, key=len, reverse=True):
        if re.search(rf"(?<![a-z0-9]){re.escape(key)}(?![a-z0-9])", text):
            name = candidates[key]
            if name in names:
                found[name] = names[name]
    event_types = sorted({c for k, c in EVENT_KEYWORDS.items() if k in text})
    return {"entities": found, "event_types": event_types}


# ------------------------------------------------------------ (3)-(4) retrieval


def retrieve(g: Graph, matched: dict) -> dict:
    entities, types = matched["entities"], matched["event_types"]
    link = {
        "Company": "involves",
        "ProductOrService": "relatesTo",
        "Regulator": "decidedBy",
    }

    def event_query(use_types: bool) -> str:
        filters = [f"?event fin:{link[k]} <{node}> ." for node, k in entities.values()]
        if use_types and types:
            filters.append(
                "VALUES ?cls { " + " ".join(f"fin:{t}" for t in types) + " }"
            )
        return EVENTS % "\n    ".join(filters)

    # EVENTS: all matched entities and event types must hold. If that finds
    # nothing, drop the event-type filter (keywords are the weakest signal).
    events = run(g, event_query(True)) if entities or types else []
    if not events and types and entities:
        events = run(g, event_query(False))

    triples, news = [], {}
    for r in events:
        nid = str(r.id)
        news[nid] = {"id": nid, "date": str(r.date), "headline": str(r.headline)}
        ev = f"Event_{nid}"
        triples.append((f"News_{nid}", "reports", ev))
        triples.append((ev, "type", str(r.type)))
        triples.append((ev, "hasMarketImpact.iisScore", str(r.iis)))
        for p, name in run(g, EVENT_PARTS % r.event):
            triples.append((ev, short(p), str(name)))

    # DEVELOPERS: for every product named in the question.
    products = [n for n, (_, k) in entities.items() if k == "ProductOrService"]
    if products:
        values = " ".join(f"<{entities[p][0]}>" for p in products)
        for r in run(g, DEVELOPERS % values):
            triples.append((str(r.company), "develops", str(r.product)))
            if r.parent:
                triples.append((str(r.company), "subsidiaryOf", str(r.parent)))

    # CHAIN (multi-hop) for a small set of events.
    if 0 < len(events) <= 5:
        for r in events:
            ev = f"Event_{r.id}"
            for c in run(g, CHAIN % r.event):
                triples.append((ev, "relatesTo", str(c.product)))
                if c.developer:
                    triples.append((str(c.developer), "develops", str(c.product)))
                if c.parent:
                    triples.append((str(c.developer), "subsidiaryOf", str(c.parent)))
                if c.impacted:
                    triples.append((f"Impact_{r.id}", "impactOn", str(c.impacted)))

    unique = list(dict.fromkeys(triples))
    return {"triples": unique, "news": list(news.values())}


# ------------------------------------------------------------ (5)-(7) answer


def build_context(retrieved: dict) -> str:
    facts = "\n".join(f"- {s} --{p}--> {o}" for s, p, o in retrieved["triples"])
    news = "\n".join(
        f"[{n['id']}] {n['date']}: {n['headline']}" for n in retrieved["news"]
    )
    return f"Knowledge-graph facts:\n{facts or '(none)'}\n\nSupporting news:\n{news or '(none)'}"


def parse_text(answer: str | None) -> str:
    if not answer or not answer.strip():
        raise common.LLMError("empty answer")
    return answer.strip()


def answer(question: str, context: str, api_key: str, session=None) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{context}\n\nQuestion: {question}"},
    ]
    return common.request_parsed(messages, api_key, parse_text, session)


def cited(text: str) -> list[str]:
    return sorted(set(re.findall(r"\bN\d{2}\b", text)))


def print_result(r: dict) -> None:
    print("=" * 78)
    print(f"Q: {r['question']}")
    print(
        f"Entities: {', '.join(r['entities']) or '(none)'}; event types: "
        f"{', '.join(r['event_types']) or '(none)'}"
    )
    print(f"Graph facts ({len(r['triples'])}):")
    for s, p, o in r["triples"]:
        print(f"  {s} --{p}--> {o}")
    print("Supporting news:")
    for n in r["news"]:
        print(f"  [{n['id']}] {n['date']}: {n['headline']}")
    if r.get("answer"):
        print(f"\nA: {r['answer']}\nCited: {', '.join(r['cited']) or '(none)'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "questions", nargs="*", help="default: the three report questions"
    )
    parser.add_argument("--no-llm", action="store_true", help="retrieval only")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    questions = args.questions or QUESTIONS
    api_key = os.getenv("NRP_KEY", "").strip()
    if not args.no_llm and not api_key:
        raise SystemExit("NRP_KEY is missing. Run: source ~/.nrp_env (or use --no-llm)")

    g = Graph().parse(GRAPH_PATH)
    results = []
    with requests.Session() as session:
        for q in questions:
            matched = find_entities(g, q)
            retrieved = retrieve(g, matched)
            r = {
                "question": q,
                "entities": list(matched["entities"]),
                "event_types": matched["event_types"],
                **retrieved,
            }
            if not args.no_llm:
                r["answer"] = answer(q, build_context(retrieved), api_key, session)
                r["cited"] = cited(r["answer"])
            print_result(r)
            results.append(r)

    if not args.no_llm:
        args.out.parent.mkdir(exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"\nSaved {len(results)} answers -> {args.out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
