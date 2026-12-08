"""Render docs/architecture.png (the technical-architecture figure)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BOXES = {  # name: (x, y, w, h, colour, text)
    "in1": (0.2, 6.6, 2.6, 0.9, "#e5e7eb", "Sensor streams\n(mixed rates, packet loss)"),
    "in2": (0.2, 5.4, 2.6, 0.9, "#e5e7eb", "Event log\n(batches, failures, maintenance)"),
    "ing": (3.4, 6.0, 2.4, 0.9, "#dbeafe", "1. Ingestion &\nalignment"),
    "disc": (6.4, 6.0, 2.9, 0.9, "#ede9fe", "2. Causal discovery\nPCMCI + stability selection"),
    "scm": (6.4, 4.4, 2.9, 0.9, "#ede9fe", "3. Structural causal model\nspline+interaction eqs, ensemble"),
    "drift": (10.0, 6.0, 2.9, 0.9, "#fef3c7", "7. Drift monitor\nCUSUM on equation errors"),
    "conf": (10.0, 4.4, 2.9, 0.9, "#fef3c7", "8. Trust layer\nplacebo, split-half, hidden-confounder"),
    "wi": (0.6, 2.4, 2.6, 0.9, "#dcfce7", "4. What-if simulator\ndo-interventions, Monte-Carlo"),
    "rec": (3.6, 2.4, 2.6, 0.9, "#dcfce7", "5. Minimal-intervention\nrecommender (cost-aware)"),
    "rca": (6.6, 2.4, 2.6, 0.9, "#dcfce7", "6. Counterfactual RCA\nabduction-action-prediction"),
    "exp": (9.6, 2.4, 2.6, 0.9, "#dcfce7", "9. Experiment designer\nsmallest safe test"),
    "ui": (1.5, 0.5, 4.2, 0.9, "#fde68a", "Streamlit dashboard (12 tabs)"),
    "api": (7.2, 0.5, 4.2, 0.9, "#fde68a", "REST API: /whatif /recommend /monitor"),
}
ARROWS = [("in1", "ing"), ("in2", "ing"), ("ing", "disc"), ("disc", "scm"), ("disc", "drift"), ("scm", "conf"),
          ("drift", "disc"), ("scm", "wi"), ("scm", "rec"), ("scm", "rca"), ("scm", "exp"),
          ("wi", "ui"), ("rec", "ui"), ("rca", "api"), ("exp", "api"), ("rec", "api")]

fig, ax = plt.subplots(figsize=(13.5, 7.8))
ax.set_xlim(0, 13.2)
ax.set_ylim(0, 7.8)
ax.axis("off")
for x, y, w, h, c, t in BOXES.values():
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=c, ec="#374151", lw=1.2))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9.5)
def anchor(box, other):
    x, y, w, h = box
    ox, oy, ow, oh = other
    cx, cy, ocx, ocy = x + w / 2, y + h / 2, ox + ow / 2, oy + oh / 2
    if oy + oh < y or oy > y + h:                      # other box above / below -> top or bottom edge
        return (cx + (ocx - cx) * 0.15, y if ocy < cy else y + h)
    return (x + w if ocx > cx else x, cy)               # side by side -> left / right edge


for a, b in ARROWS:
    A, B = BOXES[a][:4], BOXES[b][:4]
    rad = 0.25 if (a, b) == ("drift", "disc") else (-0.25 if (a, b) == ("disc", "drift") else 0.0)
    ax.add_patch(FancyArrowPatch(anchor(A, B), anchor(B, A), arrowstyle="-|>", mutation_scale=14,
                                 color="#6b7280", lw=1.2, shrinkA=2, shrinkB=2,
                                 connectionstyle=f"arc3,rad={rad}"))
ax.text(6.6, 7.55, "CausalTwin architecture", ha="center", fontsize=14, fontweight="bold")
ax.text(6.6, 0.12, "every prediction validated against ground truth (simulator oracle) and on TEP + SKAB benchmarks",
        ha="center", fontsize=9, style="italic", color="#4b5563")
fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(os.path.abspath(__file__)), "architecture.png"), dpi=140)
