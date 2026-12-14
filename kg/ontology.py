"""Part 3, step 2: the financial-news ontology for the Gilead / Kite Pharma topic.

Defines the classes (OWL classes) and relationships (OWL object and datatype
properties) that the knowledge graph in step 3 is built from, using RDFLib:

  Classes (the five required ones, plus a Regulator class and Event subtypes)
    Company, FinancialNews, ProductOrService, Event, MarketImpact, Regulator
    Event subclasses: Acquisition, RegulatoryApproval, RegulatoryReview,
                      Filing, ClinicalTrialResult, Partnership

  Object properties (subject class -> object class)
    Company          develops         ProductOrService
    Company          subsidiaryOf     Company
    Company          acquired         Company
    FinancialNews    reports          Event
    FinancialNews    mentions         Company
    FinancialNews    hasMarketImpact  MarketImpact
    Event            involves         Company
    Event            relatesTo        ProductOrService
    Event            decidedBy        Regulator
    Event            hasMarketImpact  MarketImpact
    MarketImpact     impactOn         Company

  Datatype properties
    name (Company / ProductOrService / Regulator), tickerSymbol (Company),
    headline, publishedDate, url, newsId (FinancialNews),
    eventDate, eventType (Event), iisScore (-3..3), symbol (MarketImpact)

Writes kg/ontology.ttl (Turtle) and kg/ontology_diagram.png.

Run from the project folder:
    python -m kg.ontology
"""

from pathlib import Path

from rdflib import OWL, RDF, RDFS, XSD, Graph, Literal, Namespace

KG_DIR = Path(__file__).resolve().parent
FIN = Namespace("http://example.org/fin#")

CLASSES = {
    "Company": "A company mentioned in financial news (e.g. Gilead, Kite Pharma).",
    "FinancialNews": "A financial news article or report (one headline here).",
    "ProductOrService": "A product or service of a company (e.g. the CAR-T therapy Yescarta).",
    "Event": "A business or financial event reported in the news.",
    "MarketImpact": "The observed market impact (IIS score, -3..3) of a news event on a stock.",
    "Regulator": "A regulatory body that approves or reviews products (e.g. FDA, EMA).",
}

EVENT_TYPES = {
    "Acquisition": "One company buys another company or its assets.",
    "RegulatoryApproval": "A regulator approves a product.",
    "RegulatoryReview": "A regulatory step short of approval (review, waiting period, recommendation).",
    "Filing": "A company submits an application to a regulator.",
    "ClinicalTrialResult": "Clinical trial data for a product.",
    "Partnership": "A collaboration or partnership between companies.",
}

# name: (domain, range, comment)
OBJECT_PROPERTIES = {
    "develops": (
        "Company",
        "ProductOrService",
        "The company develops or offers the product.",
    ),
    "subsidiaryOf": (
        "Company",
        "Company",
        "The company is owned by the other company.",
    ),
    "acquired": ("Company", "Company", "The company acquired the other company."),
    "reports": ("FinancialNews", "Event", "The article reports the event."),
    "mentions": ("FinancialNews", "Company", "The article names the company."),
    "hasMarketImpact": (
        None,
        "MarketImpact",
        "The article or event is associated with the market impact.",
    ),
    "involves": ("Event", "Company", "The company takes part in the event."),
    "relatesTo": ("Event", "ProductOrService", "The event concerns the product."),
    "decidedBy": ("Event", "Regulator", "The regulator made or reviews the decision."),
    "impactOn": ("MarketImpact", "Company", "The company whose stock reacted."),
}

# name: (domain, datatype, comment)
DATA_PROPERTIES = {
    "name": (None, XSD.string, "Display name of a company, product or regulator."),
    "tickerSymbol": ("Company", XSD.string, "Stock ticker, e.g. GILD."),
    "newsId": (
        "FinancialNews",
        XSD.string,
        "ID from kg/selected_articles.csv, e.g. N01.",
    ),
    "headline": ("FinancialNews", XSD.string, "The news headline text."),
    "publishedDate": ("FinancialNews", XSD.date, "Publication date."),
    "url": ("FinancialNews", XSD.anyURI, "Source URL."),
    "eventDate": ("Event", XSD.date, "Date of the event."),
    "eventType": (
        "Event",
        XSD.string,
        "Event label from the picks (acquisition, approval, ...).",
    ),
    "iisScore": ("MarketImpact", XSD.integer, "Information Impact Score from -3 to 3."),
    "symbol": (
        "MarketImpact",
        XSD.string,
        "Ticker of the stock the score was measured on.",
    ),
}


def build_ontology() -> Graph:
    g = Graph()
    g.bind("fin", FIN)
    g.bind("owl", OWL)

    ontology = FIN["FinancialNewsOntology"]
    g.add((ontology, RDF.type, OWL.Ontology))
    g.add(
        (
            ontology,
            RDFS.label,
            Literal("Financial news ontology: Gilead / Kite Pharma CAR-T"),
        )
    )

    for name, comment in CLASSES.items():
        g.add((FIN[name], RDF.type, OWL.Class))
        g.add((FIN[name], RDFS.label, Literal(name)))
        g.add((FIN[name], RDFS.comment, Literal(comment)))

    for name, comment in EVENT_TYPES.items():
        g.add((FIN[name], RDF.type, OWL.Class))
        g.add((FIN[name], RDFS.subClassOf, FIN.Event))
        g.add((FIN[name], RDFS.label, Literal(name)))
        g.add((FIN[name], RDFS.comment, Literal(comment)))

    for name, (domain, rng, comment) in OBJECT_PROPERTIES.items():
        prop = FIN[name]
        g.add((prop, RDF.type, OWL.ObjectProperty))
        g.add((prop, RDFS.label, Literal(name)))
        g.add((prop, RDFS.comment, Literal(comment)))
        if domain:
            g.add((prop, RDFS.domain, FIN[domain]))
        g.add((prop, RDFS.range, FIN[rng]))

    # acquired and subsidiaryOf point in opposite directions (buyer -> target vs
    # target -> owner), so declare subsidiaryOf's inverse as a separate property.
    g.add((FIN.owns, RDF.type, OWL.ObjectProperty))
    g.add((FIN.owns, OWL.inverseOf, FIN.subsidiaryOf))
    g.add((FIN.owns, RDFS.label, Literal("owns")))

    for name, (domain, datatype, comment) in DATA_PROPERTIES.items():
        prop = FIN[name]
        g.add((prop, RDF.type, OWL.DatatypeProperty))
        g.add((prop, RDFS.label, Literal(name)))
        g.add((prop, RDFS.comment, Literal(comment)))
        if domain:
            g.add((prop, RDFS.domain, FIN[domain]))
        g.add((prop, RDFS.range, datatype))
    return g


def draw_diagram(path: Path) -> None:
    """Draw the classes as boxes and the object properties as labelled arrows."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    pos = {
        "FinancialNews": (0.0, 0.62),
        "Event": (0.5, 0.62),
        "Regulator": (1.0, 0.62),
        "MarketImpact": (0.0, 0.05),
        "Company": (0.5, 0.05),
        "ProductOrService": (1.0, 0.05),
    }
    # (from, to, label, where along the arrow to put the label)
    edges = [
        ("FinancialNews", "Event", "reports", 0.5),
        ("Event", "Regulator", "decidedBy", 0.5),
        ("FinancialNews", "MarketImpact", "hasMarketImpact", 0.5),
        ("Event", "MarketImpact", "hasMarketImpact", 0.3),
        ("FinancialNews", "Company", "mentions", 0.3),
        ("Event", "Company", "involves", 0.5),
        ("Event", "ProductOrService", "relatesTo", 0.5),
        ("Company", "ProductOrService", "develops", 0.5),
        ("MarketImpact", "Company", "impactOn", 0.5),
    ]
    fig, ax = plt.subplots(figsize=(12, 7.5))
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(-0.32, 0.92)
    ax.axis("off")
    w, h = 0.28, 0.1
    pad = 0.012

    def edge_point(center, toward):
        """Point where the line from center toward the other box leaves this box."""
        (cx, cy), (tx, ty) = center, toward
        dx, dy = tx - cx, ty - cy
        scale = min(
            (w / 2 + pad) / abs(dx) if dx else float("inf"),
            (h / 2 + pad) / abs(dy) if dy else float("inf"),
        )
        return cx + dx * scale, cy + dy * scale

    for name, (x, y) in pos.items():
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - h / 2),
                w,
                h,
                boxstyle="round,pad=0.01",
                fc="#e8f0fe" if name != "Regulator" else "#f1f3f4",
                ec="#1a73e8",
                lw=1.5,
            )
        )
        ax.text(x, y, name, ha="center", va="center", fontsize=12, fontweight="bold")
    for src, dst, label, t in edges:
        start = edge_point(pos[src], pos[dst])
        end = edge_point(pos[dst], pos[src])
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=15,
                lw=1.2,
                color="#444",
                shrinkA=0,
                shrinkB=0,
            )
        )
        mx, my = start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=9.5,
            color="#202124",
            bbox=dict(fc="white", ec="none", pad=1.5),
        )
    # Self-loops on Company, drawn as a note to keep the figure readable.
    ax.text(
        0.5,
        -0.06,
        "Company → Company: acquired, subsidiaryOf (inverse: owns)",
        ha="center",
        va="top",
        fontsize=9.5,
        style="italic",
    )
    ax.text(
        0.5,
        0.80,
        "Event subclasses: Acquisition, RegulatoryApproval, RegulatoryReview,\n"
        "Filing, ClinicalTrialResult, Partnership",
        ha="center",
        va="center",
        fontsize=9.5,
    )
    ax.text(
        -0.22,
        -0.25,
        "Datatype properties — FinancialNews: newsId, headline, publishedDate, url;  "
        "Event: eventDate, eventType;\nMarketImpact: iisScore (−3..3), symbol;  "
        "Company: name, tickerSymbol;  ProductOrService / Regulator: name",
        ha="left",
        va="center",
        fontsize=9,
    )
    ax.set_title("Ontology: Gilead / Kite Pharma CAR-T financial news", fontsize=14)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    g = build_ontology()
    ttl_path = KG_DIR / "ontology.ttl"
    g.serialize(ttl_path, format="turtle")
    n_classes = len(set(g.subjects(RDF.type, OWL.Class)))
    n_obj = len(set(g.subjects(RDF.type, OWL.ObjectProperty)))
    n_data = len(set(g.subjects(RDF.type, OWL.DatatypeProperty)))
    print(
        f"Ontology: {n_classes} classes, {n_obj} object properties, "
        f"{n_data} datatype properties, {len(g)} triples -> kg/ontology.ttl"
    )

    draw_diagram(KG_DIR / "ontology_diagram.png")
    print("Diagram -> kg/ontology_diagram.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
