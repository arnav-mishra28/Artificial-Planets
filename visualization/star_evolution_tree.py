"""
Star evolution tree using NetworkX — interactive + static.
Shows the full branching lifecycle of stars by mass.
"""
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import plotly.graph_objects as go
import os
from utils.config import CHART_DIR
from utils.logger import get_logger

log = get_logger("EvolutionTree")


def build_stellar_evolution_graph() -> nx.DiGraph:
    """Build a directed graph of stellar evolution pathways."""
    G = nx.DiGraph()

    nodes = [
        # (id, label, stage_type, color)
        ("ISM",            "Interstellar\nMedium",          "environment", "#334455"),
        ("GMC",            "Giant Molecular\nCloud",         "nebula",      "#446677"),
        ("nebula",         "Nebula\n(Gas + Dust)",           "nebula",      "#5544aa"),
        ("collapse",       "Gravitational\nCollapse",        "process",     "#aa6633"),
        ("protostar",      "Protostar\n(KH contraction)",    "forming",     "#cc7733"),
        ("pms",            "Pre-Main\nSequence",             "forming",     "#dd8833"),
        ("ms_low",         "Low-Mass\nMain Sequence\n< 0.5 M☉","mainseq",  "#88aaff"),
        ("ms_solar",       "Solar-Type\nMain Sequence\n0.5-8 M☉","mainseq","#ffd700"),
        ("ms_massive",     "Massive\nMain Sequence\n> 8 M☉",  "mainseq",   "#ff8800"),
        ("ms_very_massive","Very Massive\n> 20 M☉",           "mainseq",   "#ff4400"),
        ("subgiant",       "Subgiant\n(core H exhausted)",   "giant",      "#ffaa00"),
        ("rgb",            "Red Giant\nBranch",               "giant",      "#ff6600"),
        ("hb",             "Horizontal\nBranch",              "giant",      "#ffcc00"),
        ("agb",            "Asymptotic Giant\nBranch (AGB)", "giant",      "#ff8800"),
        ("red_supergiant", "Red\nSupergiant",                "giant",      "#dd2200"),
        ("pn",             "Planetary\nNebula",              "remnant",    "#aa44ff"),
        ("wd",             "White\nDwarf",                   "remnant",    "#aaddff"),
        ("wd_cool",        "Black\nDwarf (>10 Gyr)",         "remnant",    "#334466"),
        ("supernova_II",   "Core Collapse\nSupernova (II)",  "explosion",  "#ffffff"),
        ("supernova_Ia",   "Thermonuclear\nSupernova (Ia)",  "explosion",  "#ffffaa"),
        ("ns",             "Neutron\nStar",                  "remnant",    "#00ccff"),
        ("pulsar",         "Pulsar\n(rotating NS)",          "remnant",    "#00ffcc"),
        ("bh_stellar",     "Stellar\nBlack Hole",            "remnant",    "#330000"),
        ("bh_massive",     "Massive\nBlack Hole",            "remnant",    "#220000"),
        ("snr",            "Supernova\nRemnant",             "nebula",     "#663300"),
    ]

    for nid, label, ntype, color in nodes:
        G.add_node(nid, label=label, ntype=ntype, color=color)

    edges = [
        # Formation
        ("ISM",            "GMC",            "10-100 Myr"),
        ("GMC",            "nebula",         "compression"),
        ("nebula",         "collapse",       "gravity"),
        ("collapse",       "protostar",      "~1 Myr"),
        ("protostar",      "pms",            "~10 Myr"),
        # Main sequence branching
        ("pms",            "ms_low",         "M < 0.5 M☉"),
        ("pms",            "ms_solar",       "0.5-8 M☉"),
        ("pms",            "ms_massive",     "8-20 M☉"),
        ("pms",            "ms_very_massive","M > 20 M☉"),
        # Low mass -> direct WD
        ("ms_low",         "wd",             ">100 Gyr"),
        # Solar-type path
        ("ms_solar",       "subgiant",       "H exhausted"),
        ("subgiant",       "rgb",            "shell burning"),
        ("rgb",            "hb",             "He flash"),
        ("hb",             "agb",            "He exhausted"),
        ("agb",            "pn",             "envelope ejected"),
        ("pn",             "wd",             "core exposed"),
        ("wd",             "wd_cool",        ">10 Gyr"),
        # WD binary -> Type Ia
        ("wd",             "supernova_Ia",   "accretion from companion"),
        # Massive star path
        ("ms_massive",     "red_supergiant", "H exhausted"),
        ("red_supergiant", "supernova_II",   "core collapse"),
        ("supernova_II",   "ns",             "M < 20 M☉"),
        ("supernova_II",   "bh_stellar",     "M = 20-40 M☉"),
        ("supernova_II",   "snr",            "ejecta"),
        # Very massive
        ("ms_very_massive","red_supergiant", "rapid evolution"),
        ("red_supergiant", "bh_massive",     "M > 40 M☉ direct"),
        # NS
        ("ns",             "pulsar",         "rapid spin"),
        # Recycled
        ("snr",            "nebula",         "enriched ISM"),
    ]

    for src, dst, label in edges:
        G.add_edge(src, dst, label=label)

    return G


def draw_evolution_tree_static(save=True):
    """Draw the full evolution tree as a static Matplotlib figure."""
    G = build_stellar_evolution_graph()

    # Custom layout
    pos = {
        "ISM":            (0, 10),
        "GMC":            (0,  9),
        "nebula":         (0,  8),
        "collapse":       (0,  7),
        "protostar":      (0,  6),
        "pms":            (0,  5),
        "ms_low":         (-6, 4),
        "ms_solar":       (-2, 4),
        "ms_massive":     ( 2, 4),
        "ms_very_massive":( 6, 4),
        "wd":             (-5, 1),
        "wd_cool":        (-5,-1),
        "subgiant":       (-2, 3),
        "rgb":            (-2, 2),
        "hb":             (-1.5,1),
        "agb":            (-1, 0),
        "pn":             (-1,-1),
        "red_supergiant": ( 3, 2),
        "supernova_II":   ( 3, 1),
        "supernova_Ia":   (-3,-2),
        "ns":             ( 2,-1),
        "pulsar":         ( 2,-2),
        "bh_stellar":     ( 4, 0),
        "bh_massive":     ( 6, 1),
        "snr":            ( 5,-1),
    }

    fig, ax = plt.subplots(figsize=(22, 16), facecolor="#050510")
    ax.set_facecolor("#050510")

    # Draw edges
    for u, v, data in G.edges(data=True):
        if u in pos and v in pos:
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                        arrowprops=dict(
                            arrowstyle="-|>",
                            color="rgba(200,200,200,0.4)",
                            lw=1.2,
                            connectionstyle="arc3,rad=0.05",
                        ))
            mx, my = (x1+x2)/2, (y1+y2)/2
            ax.text(mx, my, data.get("label",""), fontsize=5,
                    color="#888888", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.1", fc="#0a0a1a", alpha=0.7))

    # Draw nodes
    for node, data in G.nodes(data=True):
        if node not in pos:
            continue
        x, y   = pos[node]
        color  = data.get("color", "#334455")
        ntype  = data.get("ntype", "")
        label  = data.get("label", node)

        size = {
            "explosion": 2200, "remnant": 1800,
            "mainseq": 2000, "giant": 1800,
            "nebula": 1600, "forming": 1500,
            "process": 1200, "environment": 1200,
        }.get(ntype, 1500)

        ax.scatter([x], [y], s=size, c=color, zorder=5,
                   edgecolors="white", linewidths=1.0, alpha=0.9)
        ax.text(x, y, label, ha="center", va="center",
                color="white", fontsize=7, fontweight="bold", zorder=6,
                multialignment="center")

    # Legend
    legend_items = [
        mpatches.Patch(color="#5544aa", label="Nebula / Cloud"),
        mpatches.Patch(color="#aa6633", label="Formation"),
        mpatches.Patch(color="#ffd700", label="Main Sequence"),
        mpatches.Patch(color="#ff6600", label="Giant Phase"),
        mpatches.Patch(color="#ffffff", label="Supernova"),
        mpatches.Patch(color="#00ccff", label="Compact Remnant"),
    ]
    ax.legend(handles=legend_items, facecolor="#0a0a1a",
              labelcolor="white", fontsize=9, loc="lower left")

    ax.set_xlim(-8, 9)
    ax.set_ylim(-3.5, 11)
    ax.axis("off")
    ax.set_title("Complete Stellar Evolution Tree — All Star Types",
                 color="white", fontsize=16, pad=15, fontweight="bold")

    if save:
        path = os.path.join(CHART_DIR, "star_evolution_tree.png")
        plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="#050510")
        plt.close()
        log.info(f"Evolution tree saved -> {path}")
    return fig


def draw_evolution_tree_interactive(save=True) -> go.Figure:
    """
    Interactive Plotly version of the evolution tree with hover info.
    """
    G = build_stellar_evolution_graph()

    pos = {
        "ISM":             (0,  10), "GMC":            (0,   9),
        "nebula":          (0,   8), "collapse":       (0,   7),
        "protostar":       (0,   6), "pms":            (0,   5),
        "ms_low":          (-6,  4), "ms_solar":       (-2,  4),
        "ms_massive":      ( 2,  4), "ms_very_massive":( 6,  4),
        "wd":              (-5,  1), "wd_cool":        (-5, -1),
        "subgiant":        (-2,  3), "rgb":            (-2,  2),
        "hb":              (-1.5,1), "agb":            (-1,  0),
        "pn":              (-1, -1), "red_supergiant": ( 3,  2),
        "supernova_II":    ( 3,  1), "supernova_Ia":   (-3, -2),
        "ns":              ( 2, -1), "pulsar":         ( 2, -2),
        "bh_stellar":      ( 4,  0), "bh_massive":     ( 6,  1),
        "snr":             ( 5, -1),
    }

    fig = go.Figure()

    # Edges
    for u, v in G.edges():
        if u in pos and v in pos:
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            fig.add_trace(go.Scatter(
                x=[x1, x2, None], y=[y1, y2, None],
                mode="lines",
                line=dict(color="rgba(200,200,200,0.25)", width=1.5),
                hoverinfo="skip", showlegend=False,
            ))

    # Nodes
    for node, data in G.nodes(data=True):
        if node not in pos:
            continue
        x, y  = pos[node]
        color = data.get("color", "#334455")
        label = data.get("label", node).replace("\n", " ")
        ntype = data.get("ntype", "")
        size  = {"explosion":40,"remnant":30,"mainseq":35,
                  "giant":28,"nebula":25,"forming":22}.get(ntype, 20)

        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode="markers+text",
            marker=dict(size=size, color=color,
                        line=dict(width=1.5, color="white")),
            text=[label], textposition="middle center",
            textfont=dict(color="white", size=8),
            name=label,
            hovertemplate=f"<b>{label}</b><br>Type: {ntype}<extra></extra>",
        ))

    fig.update_layout(
        title=dict(text="Interactive Stellar Evolution Tree",
                   font=dict(size=20, color="white")),
        paper_bgcolor="#050510",
        plot_bgcolor="#050510",
        font=dict(color="white"),
        showlegend=False,
        height=800,
        xaxis=dict(visible=False, range=[-8, 9]),
        yaxis=dict(visible=False, range=[-3.5, 11]),
        margin=dict(l=20, r=20, t=60, b=20),
    )

    if save:
        path = os.path.join(CHART_DIR, "star_evolution_tree_interactive.html")
        fig.write_html(path)
        log.info(f"Interactive evolution tree -> {path}")
    return fig