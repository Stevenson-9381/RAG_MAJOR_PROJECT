"""
scripts/generate_figures.py — Print-Quality Figures for Deliverable 2
──────────────────────────────────────────────────────────────────────
Generates:
  - Figure 1: Architecture diagram (7.0 in wide, vector PDF + 300 dpi PNG)
  - Figure 3: Retrieval & Re-ranking bar chart from results/eval_20261211.json
              (3.5 in wide, vector PDF + 300 dpi PNG)
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
EVAL_JSON = REPO_ROOT / "results" / "eval_20261211.json"
FIG_DIR = REPO_ROOT / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#F8FAFC", ec="#334155", title_color="#0F172A", sub_color="#475569", lw=1.1, title_size=8.5, sub_size=8.0):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=4, family="sans-serif")
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                fontsize=sub_size, color=sub_color, zorder=4, family="sans-serif")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color, zorder=4, family="sans-serif")


def draw_arrow(ax, x1, y1, x2, y2, color="#475569", lw=1.1, style="-|>", ls="-", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=10,
        linewidth=lw, linestyle=ls, color=color,
        connectionstyle=f"arc3,rad={rad}", zorder=2
    )
    ax.add_patch(arr)


def make_figure1():
    """Figure 1: End-to-End DocMind Architecture (7.0 in wide, >= 8pt labels)."""
    fig, ax = plt.subplots(figsize=(7.0, 4.3), dpi=300)
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 6.1)
    ax.axis("off")

    # Background Zone: Tenant Isolation Boundary
    tenant_bg = FancyBboxPatch(
        (0.18, 0.25), 9.64, 5.55,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.0, linestyle="--", zorder=1
    )
    ax.add_patch(tenant_bg)
    ax.text(0.32, 5.60, "Multi-Tenant Isolation Boundary (JWT Auth + CSRF + Per-User FAISS / DocStore)",
            ha="left", va="center", fontsize=8.5, fontweight="bold", color="#1E293B", family="sans-serif")

    # Row 1 (Top): Ingestion Pipeline (Upload -> Store)
    draw_box(ax, 0.35, 4.45, 1.75, 0.85, "1. Upload", "PDF/DOCX/CSV/Img", fc="#EFF6FF", ec="#2563EB")
    draw_box(ax, 2.40, 4.45, 2.25, 0.85, "2. Ingestion", "Chunk + Embed Cache", fc="#EFF6FF", ec="#2563EB")
    draw_box(ax, 4.95, 4.45, 2.45, 0.85, "3. Tenant Index", "Per-User FAISS + BM25", fc="#ECFDF5", ec="#059669")
    draw_box(ax, 7.70, 4.45, 1.95, 0.85, "Langfuse Tracing", "Spans, Tokens, Latency", fc="#FEFCE8", ec="#CA8A04")

    draw_arrow(ax, 2.10, 4.87, 2.40, 4.87, color="#2563EB")
    draw_arrow(ax, 4.65, 4.87, 4.95, 4.87, color="#059669")

    # Row 2 (Middle): Query -> Guardrails -> Hybrid Retrieval -> Re-ranking
    draw_box(ax, 0.35, 2.85, 1.75, 0.90, "4. User Query", "SSE /stream + Auth", fc="#F1F5F9", ec="#475569")
    draw_box(ax, 2.40, 2.85, 2.25, 0.90, "5. Guardrails (In)", "Injection Scan + Limit", fc="#FEF2F2", ec="#DC2626")
    draw_box(ax, 4.95, 2.85, 2.35, 0.90, "6. Hybrid Retrieval", "FAISS 0.6 + BM25 0.4", fc="#ECFDF5", ec="#059669")
    draw_box(ax, 7.60, 2.85, 2.05, 0.90, "7. Re-ranking", "CrossEncoder + Gate", fc="#ECFDF5", ec="#059669")

    draw_arrow(ax, 2.10, 3.30, 2.40, 3.30, color="#DC2626")
    draw_arrow(ax, 4.65, 3.30, 4.95, 3.30, color="#059669")
    draw_arrow(ax, 7.30, 3.30, 7.60, 3.30, color="#059669")
    # Index -> Hybrid Retrieval
    draw_arrow(ax, 6.15, 4.45, 6.15, 3.75, color="#059669")

    # Row 3 (Bottom): LangGraph Agent -> Human Approval / MCP Tools -> Output Guardrails -> Answer
    draw_box(ax, 7.45, 1.15, 2.20, 0.95, "8. LangGraph Agent", "Route/Grade/Rewrite", fc="#F3E8FF", ec="#7C3AED")
    draw_box(ax, 4.95, 1.58, 2.15, 0.68, "9. MCP Tools", "search/list/sum/del", fc="#FFF7ED", ec="#EA580C")
    draw_box(ax, 4.95, 0.42, 2.15, 0.68, "Human Approval", "HITL Gate (delete_doc)", fc="#FFF7ED", ec="#EA580C")
    draw_box(ax, 2.40, 1.15, 2.20, 0.95, "10. Output Guard", "XML Fence + PII/Leak", fc="#FEF2F2", ec="#DC2626")
    draw_box(ax, 0.35, 1.15, 1.75, 0.95, "11. Answer", "Cited [Source, Page]", fc="#EFF6FF", ec="#2563EB")

    # Re-ranking -> LangGraph Agent
    draw_arrow(ax, 8.62, 2.85, 8.62, 2.10, color="#7C3AED")
    # Agent <-> MCP Tools & Human Approval
    draw_arrow(ax, 7.45, 1.90, 7.10, 1.90, color="#EA580C", style="<|-|>")
    draw_arrow(ax, 6.02, 1.58, 6.02, 1.10, color="#EA580C", style="<|-|>")
    # Agent -> Output Guard (routed cleanly in the gap between MCP Tools and Human Approval)
    draw_arrow(ax, 7.45, 1.34, 4.60, 1.34, color="#DC2626")
    draw_arrow(ax, 2.40, 1.62, 2.10, 1.62, color="#2563EB")

    # Tracing dashed lines
    draw_arrow(ax, 8.67, 3.75, 8.67, 4.45, color="#CA8A04", ls=":", style="-|>")

    plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    pdf_path = FIG_DIR / "fig1_architecture.pdf"
    png_path = FIG_DIR / "fig1_architecture.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return pdf_path, png_path


def make_figure3():
    """Figure 3: Bar chart comparing BM25, Dense, Hybrid, Hybrid+Re-rank on Recall@10 and nDCG@10."""
    with open(EVAL_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    ret = data["a_retrieval"]
    rerank = data["b_reranking_ablation"]

    methods = ["BM25\nOnly", "Dense\n(FAISS)", "Hybrid\n(0.6/0.4)", "Hybrid +\nRe-rank"]
    recall_10 = [
        ret["bm25_only"]["recall_at_10"],
        ret["dense_faiss_only"]["recall_at_10"],
        ret["hybrid"]["recall_at_10"],
        rerank["with_crossencoder"]["recall_at_10"],
    ]
    ndcg_10 = [
        ret["bm25_only"]["ndcg_at_10"],
        ret["dense_faiss_only"]["ndcg_at_10"],
        ret["hybrid"]["ndcg_at_10"],
        rerank["with_crossencoder"]["ndcg_at_10"],
    ]

    x = np.arange(len(methods))
    width = 0.36

    fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
    bars1 = ax.bar(x - width / 2, recall_10, width, label="Recall@10", color="#2563EB", edgecolor="#1E3A8A", linewidth=0.6)
    bars2 = ax.bar(x + width / 2, ndcg_10, width, label="nDCG@10", color="#10B981", edgecolor="#065F46", linewidth=0.6)

    ax.set_ylabel("Score", fontsize=9, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=8)
    ax.set_ylim(0.0, 1.15)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for bar in bars1:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)
    for bar in bars2:
        h = bar.get_height()
        ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    ax.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white", framealpha=0.92)
    plt.tight_layout(pad=0.35)

    pdf_path = FIG_DIR / "fig3_retrieval_results.pdf"
    png_path = FIG_DIR / "fig3_retrieval_results.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    return pdf_path, png_path


if __name__ == "__main__":
    from PIL import Image
    f1_pdf, f1_png = make_figure1()
    f3_pdf, f3_png = make_figure3()
    for p in [f1_png, f3_png]:
        im = Image.open(p)
        print(f"{p.name}: size={im.size}, dpi={im.info.get('dpi')}")
    print("Generated PDFs:", f1_pdf.name, f3_pdf.name)
