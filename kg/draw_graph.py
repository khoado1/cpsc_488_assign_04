"""Part 3.2: draw the knowledge graph (kg/graph.ttl) for the report.

Nodes: companies (blue), products (green), the regulator (grey) and one node
per news event (labelled with its news ID, coloured by IIS score).
Edges: develops / subsidiaryOf / acquired between entities (solid, labelled),
and involves / relatesTo / decidedBy from each event (thin grey).

Run from the project folder:
    python -m kg.draw_graph        -> kg/graph_diagram.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
from rdflib import RDF, Graph, Namespace  # noqa: E402

KG_DIR = Path(__file__).resolve().parent
FIN = Namespace("http://example.org/fin#")
ENTITY_EDGES = ("develops", "subsidiaryOf", "acquired")
EVENT_EDGES = ("involves", "relatesTo", "decidedBy")
COLORS = {"Company": "#8ab4f8", "ProductOrService": "#81c995", "Regulator": "#bdc1c6"}


def build_nx(g: Graph) -> tuple[nx.DiGraph, dict]:
    G, kinds = nx.DiGraph(), {}
    for kind in COLORS:
        for node in g.subjects(RDF.type, FIN[kind]):
            name = str(g.value(node, FIN.name))
            G.add_node(name)
            kinds[name] = kind
    for prop in ENTITY_EDGES:
        for s, o in g.subject_objects(FIN[prop]):
            G.add_edge(str(g.value(s, FIN.name)), str(g.value(o, FIN.name)), label=prop)
    for news, event in g.subject_objects(FIN.reports):
        nid = str(g.value(news, FIN.newsId))
        iis = int(g.value(g.value(event, FIN.hasMarketImpact), FIN.iisScore))
        G.add_node(nid)
        kinds[nid] = ("Event", iis)
        for prop in EVENT_EDGES:
            for o in g.objects(event, FIN[prop]):
                G.add_edge(nid, str(g.value(o, FIN.name)), label=prop)
    return G, kinds


def draw(G: nx.DiGraph, kinds: dict, path: Path) -> None:
    # Pin the two hubs apart so they do not overlap; spread the rest around them.
    fixed = {"Gilead Sciences": (-0.5, 0.0), "Kite Pharma": (0.5, 0.0)}
    pos = nx.spring_layout(
        G.to_undirected(),
        pos={**nx.circular_layout(G), **fixed},
        fixed=[n for n in fixed if n in G],
        k=0.45,
        seed=42,
    )
    fig, ax = plt.subplots(figsize=(16, 12))
    ax.axis("off")

    event_edges = [
        (u, v) for u, v, d in G.edges(data=True) if d["label"] in EVENT_EDGES
    ]
    entity_edges = [
        (u, v) for u, v, d in G.edges(data=True) if d["label"] in ENTITY_EDGES
    ]
    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=event_edges,
        ax=ax,
        edge_color="#dadce0",
        width=0.8,
        arrows=True,
        arrowsize=8,
    )
    nx.draw_networkx_edges(
        G,
        pos,
        edgelist=entity_edges,
        ax=ax,
        edge_color="#3c4043",
        width=2,
        arrows=True,
        arrowsize=16,
    )
    # Gilead -> Kite (acquired) and Kite -> Gilead (subsidiaryOf) share one
    # line, so put both labels on it.
    labels = {}
    for u, v, d in G.edges(data=True):
        if d["label"] in ENTITY_EDGES:
            key = (v, u) if (v, u) in labels else (u, v)
            labels[key] = " / ".join(filter(None, [labels.get(key), d["label"]]))
    nx.draw_networkx_edge_labels(G, pos, ax=ax, font_size=8, edge_labels=labels)

    entities = [n for n in G if kinds[n] in COLORS]
    events = [n for n in G if n not in entities]
    nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=entities,
        ax=ax,
        node_size=2200,
        node_color=[COLORS[kinds[n]] for n in entities],
    )
    scatter = nx.draw_networkx_nodes(
        G,
        pos,
        nodelist=events,
        ax=ax,
        node_size=700,
        node_shape="s",
        node_color=[kinds[n][1] for n in events],
        cmap="RdYlGn",
        vmin=-3,
        vmax=3,
    )
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=8)
    fig.colorbar(scatter, ax=ax, shrink=0.5, label="IIS of the news event (squares)")
    handles = [
        plt.Line2D([], [], marker="o", ls="", ms=12, color=c, label=k)
        for k, c in COLORS.items()
    ]
    handles.append(
        plt.Line2D(
            [], [], color="#dadce0", label="event: involves / relatesTo / decidedBy"
        )
    )
    ax.legend(handles=handles, loc="lower left", fontsize=9)
    ax.set_title(
        "Knowledge graph: Gilead / Kite Pharma CAR-T news (N01–N16)", fontsize=14
    )
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    g = Graph().parse(KG_DIR / "graph.ttl")
    G, kinds = build_nx(g)
    out = KG_DIR / "graph_diagram.png"
    draw(G, kinds, out)
    print(f"{G.number_of_nodes()} nodes, {G.number_of_edges()} edges -> {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
