"""Part 3, step 3b: build the knowledge graph from the selected headlines.

Inputs
    kg/ontology.ttl          classes and properties (step 2)
    kg/selected_articles.csv news_id, date, headline, IIS, url (step 1)
    kg/picks.csv             event type, companies and products per headline (step 1)
    kg/relations.csv         develops / subsidiaryOf / acquired per headline (step 3a)

For every headline Nxx it adds
    fin:News_Nxx    a FinancialNews   newsId, headline, publishedDate, url,
                                      mentions <each company>, reports fin:Event_Nxx,
                                      hasMarketImpact fin:Impact_Nxx
    fin:Event_Nxx   a <Event subclass> eventDate, eventType, involves <companies>,
                                      relatesTo <products>, decidedBy <regulators>,
                                      hasMarketImpact fin:Impact_Nxx
    fin:Impact_Nxx  a MarketImpact    iisScore, symbol, impactOn <company with that ticker>
plus the company-to-company and company-to-product relations from relations.csv.

Name variants are merged first ("Gilead" = "Gilead Sciences", "Kite" = "Kite
Pharma", "KTE‑X19" with a non-breaking hyphen = "KTE-X19"), so each real-world
entity is one node.

Outputs
    kg/graph.ttl              ontology + instance triples (Turtle)
    kg/validation_sample.csv  the triples of a few random headlines, with blank
                              "correct" and "note" columns to fill in by hand

Run from the project folder (no API key needed):
    python -m kg.build_graph
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from rdflib import RDF, XSD, Graph, Literal, Namespace, URIRef

from kg.create_picks import entity_key

KG_DIR = Path(__file__).resolve().parent
FIN = Namespace("http://example.org/fin#")
SEED = 42

# Event label in picks.csv -> ontology class.
EVENT_CLASSES = {
    "acquisition": "Acquisition",
    "approval": "RegulatoryApproval",
    "regulatory": "RegulatoryReview",
    "filing": "Filing",
    "trial": "ClinicalTrialResult",
    "partnership": "Partnership",
}

# entity_key(name) -> the one name the graph uses. Anything not listed here
# uses the longest spelling seen (so "Kiniksa" + "Kiniksa Pharmaceuticals"
# becomes "Kiniksa Pharmaceuticals").
COMPANY_NAMES = {
    "gilead": "Gilead Sciences",
    "kite": "Kite Pharma",
    "fda": "FDA",
    "u s fda": "FDA",
    "food and drug administration": "FDA",
    "u s food and drug administration": "FDA",
    "nci": "National Cancer Institute",
}
PRODUCT_NAMES = {"kte x19": "KTE-X19"}

# Organizations typed as Regulator instead of Company (by entity_key).
REGULATORS = {"fda", "ema", "european commission", "chmp", "nice", "health canada"}

# Too generic to be a product node ("Kite cell therapy" in N12).
GENERIC_PRODUCTS = {"cell therapy", "cell therapies", "therapy", "drug"}

# Ticker of the IIS score -> company whose stock it measures.
TICKER_COMPANIES = {"GILD": "Gilead Sciences"}

# Unicode dashes (U+2010..U+2015, minus sign) that should be a plain "-".
DASHES = re.compile(r"[‐-―−]")


def clean(name: str) -> str:
    """Plain-ASCII dashes, no trademark signs, single spaces."""
    name = DASHES.sub("-", name).replace("®", "").replace("™", "")
    return " ".join(name.split())


def product_key(name: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", clean(name).lower()).split())


def slug(name: str) -> str:
    """Name -> URI-safe local name: "Kite Pharma" -> Kite_Pharma, "KTE-X19" -> KTE_X19."""
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


class Names:
    """Merge spelling variants of companies and products into one canonical name."""

    def __init__(self, picks: pd.DataFrame, relations: pd.DataFrame):
        companies = [n for names in picks["companies"] for n in names]
        products = [n for names in picks["products"] for n in names]
        for _, rel in relations.iterrows():
            if rel["predicate"] == "develops":
                companies.append(rel["subject"])
                products.append(rel["object"])
            elif rel["predicate"]:
                companies += [rel["subject"], rel["object"]]
        self.company = self._canonical(companies, entity_key, COMPANY_NAMES)
        self.product = self._canonical(products, product_key, PRODUCT_NAMES)

    @staticmethod
    def _canonical(names, key_fn, fixed) -> dict:
        """key -> canonical name: the fixed name if given, else the longest spelling."""
        by_key: dict[str, str] = {}
        for name in map(clean, names):
            key = key_fn(name)
            if key and len(name) > len(by_key.get(key, "")):
                by_key[key] = name
        by_key.update({k: v for k, v in fixed.items() if k in by_key})
        return by_key

    def company_name(self, name: str) -> str:
        return self.company[entity_key(clean(name))]

    def product_name(self, name: str) -> str | None:
        key = product_key(name)
        return None if key in GENERIC_PRODUCTS else self.product[key]

    @staticmethod
    def is_regulator(name: str) -> bool:
        return entity_key(clean(name)) in REGULATORS


class GraphBuilder:
    """Adds triples to the graph and remembers, per headline, which ones it added."""

    def __init__(self, ontology_path: Path):
        self.g = Graph()
        self.g.parse(ontology_path, format="turtle")
        self.g.bind("fin", FIN)
        self.n_ontology = len(self.g)
        self.labels: dict[URIRef, str] = {}  # node -> readable name for the CSV
        self.log: list[dict] = []  # one row per content triple, for the hand check

    def node(self, kind: str, name: str) -> URIRef:
        """Company / Regulator / ProductOrService node with a fin:name."""
        uri = FIN[slug(name)]
        if (uri, RDF.type, FIN[kind]) not in self.g:
            self.g.add((uri, RDF.type, FIN[kind]))
            self.g.add((uri, FIN.name, Literal(name)))
        self.labels[uri] = name
        return uri

    def add(self, news_id: str, s, p: str, o, source: str | None = None) -> None:
        """Add (s fin:p o); if source is given, also log it for the hand check."""
        self.g.add((s, FIN[p] if p != "type" else RDF.type, o))
        if source:
            self.log.append(
                {
                    "news_id": news_id,
                    "subject": self.labels.get(s, s.split("#")[-1]),
                    "predicate": p,
                    "object": self.labels.get(o, str(o).split("#")[-1]),
                    "source": source,
                }
            )


def add_article(b: GraphBuilder, names: Names, article: pd.Series) -> None:
    nid = article["news_id"]
    news, event, impact = FIN[f"News_{nid}"], FIN[f"Event_{nid}"], FIN[f"Impact_{nid}"]
    b.labels.update(
        {news: f"News_{nid}", event: f"Event_{nid}", impact: f"Impact_{nid}"}
    )
    date = Literal(article["date"], datatype=XSD.date)

    # The article itself (straight from selected_articles.csv).
    b.add(nid, news, "type", FIN.FinancialNews)
    b.add(nid, news, "newsId", Literal(nid))
    b.add(nid, news, "headline", Literal(article["headline"]))
    b.add(nid, news, "publishedDate", date)
    if isinstance(article["url"], str) and article["url"]:
        b.add(nid, news, "url", Literal(article["url"], datatype=XSD.anyURI))

    # The event it reports (type from the LLM label in picks.csv).
    event_class = EVENT_CLASSES.get(article["event"], "Event")
    b.add(nid, news, "reports", event)
    b.add(nid, event, "type", FIN[event_class], "picks: event label")
    b.add(nid, event, "eventType", Literal(article["event"]))
    b.add(nid, event, "eventDate", date)

    # Companies and regulators it names (picks.csv).
    for raw in article["companies"]:
        if names.is_regulator(raw):
            reg = b.node("Regulator", names.company_name(raw))
            b.add(nid, event, "decidedBy", reg, "picks: companies")
        else:
            company = b.node("Company", names.company_name(raw))
            b.add(nid, news, "mentions", company)
            b.add(nid, event, "involves", company, "picks: companies")

    # Products it names (picks.csv), minus generic words like "cell therapy".
    for raw in article["products"]:
        name = names.product_name(raw)
        if name:
            b.add(
                nid,
                event,
                "relatesTo",
                b.node("ProductOrService", name),
                "picks: products",
            )

    # Market impact: the IIS label of the headline, measured on its ticker.
    b.add(nid, impact, "type", FIN.MarketImpact)
    b.add(
        nid,
        impact,
        "iisScore",
        Literal(int(article["IIS"]), datatype=XSD.integer),
        "dataset IIS",
    )
    b.add(nid, impact, "symbol", Literal(article["symbol"]))
    company_name = TICKER_COMPANIES.get(article["symbol"])
    if company_name:
        company = b.node("Company", company_name)
        b.g.add((company, FIN.tickerSymbol, Literal(article["symbol"])))
        b.add(nid, impact, "impactOn", company)
    b.add(nid, news, "hasMarketImpact", impact)
    b.add(nid, event, "hasMarketImpact", impact)


def add_relation(b: GraphBuilder, names: Names, rel: pd.Series) -> None:
    nid, pred = rel["news_id"], rel["predicate"]
    if names.is_regulator(rel["subject"]):
        print(f"  skipped {nid}: {rel['subject']} is a regulator, not a company")
        return
    subject = b.node("Company", names.company_name(rel["subject"]))
    if pred == "develops":
        name = names.product_name(rel["object"])
        if not name:
            print(f"  skipped {nid}: '{rel['object']}' is too generic for a product")
            return
        obj = b.node("ProductOrService", name)
    else:
        if names.is_regulator(rel["object"]):
            print(f"  skipped {nid}: {rel['object']} is a regulator, not a company")
            return
        obj = b.node("Company", names.company_name(rel["object"]))
    b.add(nid, subject, pred, obj, "LLM relation")


def check_against_ontology(g: Graph) -> list[str]:
    """Return a message for every object-property triple whose subject or
    object does not have the class the ontology's domain / range asks for."""
    query = """
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        PREFIX owl:  <http://www.w3.org/2002/07/owl#>
        SELECT ?s ?p ?o ?domain ?range WHERE {
            ?p a owl:ObjectProperty .
            ?s ?p ?o .
            OPTIONAL { ?p rdfs:domain ?domain }
            OPTIONAL { ?p rdfs:range ?range }
            FILTER (
                (BOUND(?domain) && NOT EXISTS { ?s a/rdfs:subClassOf* ?domain }) ||
                (BOUND(?range)  && NOT EXISTS { ?o a/rdfs:subClassOf* ?range })
            )
        }"""
    return [
        f"{r.s.split('#')[-1]} {r.p.split('#')[-1]} {r.o.split('#')[-1]}"
        for r in g.query(query)
    ]


def load_inputs(articles_path: Path, picks_path: Path, relations_path: Path):
    articles = pd.read_csv(articles_path)
    picks = pd.read_csv(picks_path)
    if len(articles) != len(picks) or (articles["headline"] != picks["headline"]).any():
        raise SystemExit(
            "selected_articles.csv and picks.csv disagree. Re-run python -m kg.select_articles."
        )
    for column in ("event", "companies", "products"):
        articles[column] = picks[column].to_numpy()
    articles["companies"] = articles["companies"].map(json.loads)
    articles["products"] = articles["products"].map(json.loads)

    if not relations_path.exists():
        raise SystemExit(
            f"{relations_path} not found. Run python -m kg.extract_relations first."
        )
    relations = pd.read_csv(relations_path, keep_default_na=False)
    relations = relations[relations["predicate"] != ""]
    return articles, relations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--ontology", type=Path, default=KG_DIR / "ontology.ttl")
    parser.add_argument(
        "--articles", type=Path, default=KG_DIR / "selected_articles.csv"
    )
    parser.add_argument("--picks", type=Path, default=KG_DIR / "picks.csv")
    parser.add_argument("--relations", type=Path, default=KG_DIR / "relations.csv")
    parser.add_argument("--out", type=Path, default=KG_DIR / "graph.ttl")
    parser.add_argument("--sample", type=Path, default=KG_DIR / "validation_sample.csv")
    parser.add_argument(
        "--n-check", type=int, default=5, help="headlines in the hand-check sample"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    articles, relations = load_inputs(args.articles, args.picks, args.relations)
    names = Names(articles, relations)

    print("Merged name variants:")
    raw = {n for col in ("companies", "products") for ns in articles[col] for n in ns}
    raw |= set(relations["subject"]) | set(relations["object"])
    for name in sorted(raw):
        key = clean(name)
        merged = names.company.get(entity_key(key)) or names.product.get(
            product_key(key)
        )
        if merged and merged != name:
            # backslashreplace shows hidden characters such as a non-breaking hyphen
            shown = name.encode("ascii", "backslashreplace").decode()
            print(f"  {shown:30} -> {merged}")

    b = GraphBuilder(args.ontology)
    for _, article in articles.iterrows():
        add_article(b, names, article)
    for _, rel in relations.iterrows():
        add_relation(b, names, rel)

    problems = check_against_ontology(b.g)
    for p in problems:
        print(f"  does not fit the ontology: {p}")

    b.g.serialize(args.out, format="turtle")
    kinds = {
        k: len(set(b.g.subjects(RDF.type, FIN[k])))
        for k in (
            "Company",
            "Regulator",
            "ProductOrService",
            "FinancialNews",
            "MarketImpact",
        )
    }
    print(
        f"\nGraph: {len(b.g) - b.n_ontology} instance triples + {b.n_ontology} ontology "
        f"triples -> {args.out.name}"
    )
    print("  " + ", ".join(f"{v} {k}" for k, v in kinds.items()))
    print(f"  {len(relations)} LLM relations, {len(problems)} ontology violations")

    # Hand-check sample: every logged triple of a few random headlines.
    log = pd.DataFrame(b.log).drop_duplicates()
    chosen = articles.sample(n=min(args.n_check, len(articles)), random_state=SEED)
    sample = log[log["news_id"].isin(set(chosen["news_id"]))].copy()
    sample.insert(
        1,
        "headline",
        sample["news_id"].map(dict(zip(articles["news_id"], articles["headline"]))),
    )
    sample["correct"] = ""  # fill in y / n
    sample["note"] = ""
    sample.sort_values("news_id", kind="stable").to_csv(args.sample, index=False)
    print(
        f"Hand-check sample: {len(sample)} triples from {sorted(chosen['news_id'])} -> {args.sample.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
