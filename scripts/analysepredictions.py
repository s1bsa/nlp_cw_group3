import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.hotpot_evaluate_v1 import exact_match_score, f1_score, update_answer, update_sp

# All systems (experiment names in scripts/run.py), in report order, with display names
SYSTEMS = {
    "zero_shot": "Zero-shot",
    "single_hop": "Single-hop",
    "multi_hop_no_bridge": "Multi-hop, no bridge",
    "multi_hop": "Multi-hop",
    "bm25_single_hop": "BM25 single-hop",
    "bm25_multi_hop_no_bridge": "BM25 multi-hop, no bridge",
    "bm25_multi_hop": "BM25 multi-hop",
}
GROUPS = [["zero_shot"],
          ["single_hop", "multi_hop_no_bridge", "multi_hop"],
          ["bm25_single_hop", "bm25_multi_hop_no_bridge", "bm25_multi_hop"]]
BEST = "bm25_multi_hop"
BRIDGE_SYSTEMS = ["multi_hop", "bm25_multi_hop"]
PAIRS = [
    ("single_hop", "zero_shot"),
    ("bm25_multi_hop", "zero_shot"),
    ("bm25_multi_hop", "single_hop"),
    ("bm25_multi_hop", "bm25_single_hop"),
    ("bm25_multi_hop", "bm25_multi_hop_no_bridge"),
    ("multi_hop", "multi_hop_no_bridge"),
    ("bm25_single_hop", "single_hop"),
    ("bm25_multi_hop", "multi_hop"),
]
SAMPLES = 10_000
SEED = 0
FILE_RE = re.compile(r"^(\d{8}-\d{6})_(.+)_(predictions|per_question)\.json$")
PARENTHETICAL_RE = re.compile(r"\s*\([^)]*\)\s*$")

# Chart style: print-friendly, matches the Times font of the ACL template
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#2fb5a6"  # categorical slots 1-3
GRAY = "#b5b5b5"
INK, INK_2, GRID = "#191919", "#666666", "#e3e3e3"
COLUMN_WIDTH = 3.03  # inches, one ACL column
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.edgecolor": INK_2,
    "axes.labelcolor": INK,
    "xtick.color": INK_2,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "pdf.fonttype": 42,
})


def norm_title(title: str) -> str:
    return PARENTHETICAL_RE.sub("", title).strip().lower()

def latest_results(results_dir: Path) -> dict[str, dict[str, Path]]:
    """{experiment: {"predictions": path, "per_question": path}} for the latest run of each."""
    found: dict[str, dict[str, tuple[str, Path]]] = {}
    for path in results_dir.glob("*.json"):
        match = FILE_RE.match(path.name)
        if not match:
            continue
        stamp, name, kind = match.groups()
        current = found.setdefault(name, {}).get(kind)
        if current is None or stamp > current[0]:
            found[name][kind] = (stamp, path)
    return {name: {kind: path for kind, (_, path) in kinds.items()} for name, kinds in found.items()}


def corpus_titles(index_dir: Path, gold: list[dict]) -> tuple[set[str], str]:
    """Titles in the BM25 index; falls back to the Dev file's own paragraphs, which is
    what `build_bm25_index --from-dataset` indexes."""
    paragraphs = index_dir / "paragraphs.jsonl"
    if paragraphs.exists():
        with paragraphs.open(encoding="utf-8") as file:
            return {json.loads(line)["title"] for line in file if line.strip()}, str(paragraphs)
    return {c[0] for dp in gold for c in dp["context"]}, "Dev file paragraphs (--from-dataset)"


def paragraphs_seen_and_read(name: str, dp: dict, trace: dict | None) -> tuple[set[str], set[str]]:
    """Titles shown to the model as candidates (seen) and titles in its final answer prompt (read)."""
    context = {c[0] for c in dp["context"]}
    if name == "zero_shot":
        return set(), set()
    if name == "single_hop":
        return context, context
    if name == "bm25_single_hop":
        retrieved = set((trace or {}).get("retrieved", []))
        return retrieved, retrieved
    hops = (trace or {}).get("hops", [])
    seen = {t for hop in hops for t in hop.get("candidates", [])}
    read = {t for hop in hops for t in hop.get("selected", [])}
    if (trace or {}).get("used_fallback") and name == "multi_hop":
        seen, read = seen | context, read | context
    return seen, read

def official_metrics(prediction: dict, gold: list[dict]) -> dict[str, float]:
    """Same computation as hotpot_evaluate_v1.eval, without reading files."""
    metrics = dict.fromkeys(
        ["em", "f1", "prec", "recall", "sp_em", "sp_f1", "sp_prec", "sp_recall",
         "joint_em", "joint_f1", "joint_prec", "joint_recall"], 0.0)
    for dp in gold:
        qid = dp["_id"]
        em, prec, recall = update_answer(metrics, prediction["answer"].get(qid, ""), dp["answer"])
        sp_em, sp_prec, sp_recall = update_sp(metrics, prediction["sp"].get(qid, []), dp["supporting_facts"])
        joint_prec, joint_recall = prec * sp_prec, recall * sp_recall
        joint_f1 = (2 * joint_prec * joint_recall / (joint_prec + joint_recall)
                    if joint_prec + joint_recall > 0 else 0.0)
        metrics["joint_em"] += em * sp_em
        metrics["joint_f1"] += joint_f1
        metrics["joint_prec"] += joint_prec
        metrics["joint_recall"] += joint_recall
    return {key: 100 * value / len(gold) for key, value in metrics.items()}


def permutation_test(diffs: list[float]) -> tuple[float, float]:
    """Two-sided paired sign-flip test; returns (mean difference, p-value)."""
    d = np.asarray(diffs, dtype=float)
    observed = float(d.mean())
    rng = np.random.default_rng(SEED)
    hits = 0
    for start in range(0, SAMPLES, 500):  # batches keep memory small
        signs = rng.choice((-1.0, 1.0), size=(min(500, SAMPLES - start), d.size))
        hits += int((np.abs(signs @ d / d.size) >= abs(observed) - 1e-9).sum())
    return observed, hits / SAMPLES


def pct(count: float, total: int) -> float:
    return 100 * count / total if total else 0.0

def write_table(path: Path, column_spec: str, header: list[str], groups: list[list[list[str]]]) -> None:
    """Write a booktabs tabular (no table/caption wrapper); a \\midrule separates row groups."""
    lines = [f"\\begin{{tabular}}{{{column_spec}}}", "\\toprule", *header, "\\midrule"]
    groups = [g for g in groups if g]
    for index, group in enumerate(groups):
        if index:
            lines.append("\\midrule")
        lines += [" & ".join(row) + " \\\\" for row in group]
    lines += ["\\bottomrule", "\\end{tabular}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt(value: float, best: float) -> str:
    return f"\\textbf{{{value:.1f}}}" if abs(value - best) < 1e-9 else f"{value:.1f}"


def p_text(p: float) -> str:
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def style_axis(ax) -> None:
    ax.xaxis.grid(True, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def save(fig, path: Path) -> None:
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def grouped_bars(labels, series, xlabel, path, xmax=100, reference=None) -> None:
    """Horizontal grouped bars: one row per item, one bar per series."""
    n, k = len(labels), len(series)
    height = 0.72 / k
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, (0.16 + 0.11 * k) * n + 0.6))
    for offset, (series_name, values, color) in enumerate(series):
        ys = [i + (offset - (k - 1) / 2) * (height + 0.02) for i in range(n)]
        ax.barh(ys, values, height=height, color=color, label=series_name,
                edgecolor="white", linewidth=0.6)
    if reference is not None:
        x, text = reference
        ax.axvline(x, color=INK_2, linewidth=0.8, linestyle=(0, (3, 2)))
        ax.text(x + xmax * 0.012, -0.55, text, ha="left", va="center", fontsize=7, color=INK_2)
    ax.set_yticks(range(n), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.set_xlabel(xlabel)
    style_axis(ax)
    ax.legend(loc="lower right", frameon=False, ncol=k, fontsize=7,
              bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2, handlelength=1.2, columnspacing=1.0)
    save(fig, path)


def single_bars(labels, values, xlabel, path, value_format="{:,}") -> None:
    """Horizontal bars in one colour, value printed at each bar end."""
    n = len(labels)
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH, 0.24 * n + 0.55))
    top = max(max(values), 1)
    ax.barh(range(n), values, height=0.6, color=BLUE)
    for i, value in enumerate(values):
        ax.text(value + top * 0.015, i, value_format.format(value), va="center", fontsize=7, color=INK)
    ax.set_yticks(range(n), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, top * 1.18)
    ax.set_xlabel(xlabel)
    style_axis(ax)
    save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"), help="folder written by scripts/run.py")
    parser.add_argument("--gold", type=Path, default=Path("data/hotpot_dev_fullwiki_v1.json"), help="Dev file")
    parser.add_argument("--index", type=Path, default=Path("data/bm25_index"), help="BM25 index folder (for corpus coverage)")
    parser.add_argument("--out", type=Path, default=Path("report_assets"), help="folder for tables and figures")
    args = parser.parse_args()

    tables, figures = args.out / "tables", args.out / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    gold = json.load(open(args.gold, encoding="utf-8"))
    by_id = {dp["_id"]: dp for dp in gold}
    total = len(gold)
    print(f"Gold: {args.gold} ({total:,} questions)")

    files = latest_results(args.results)
    predictions, traces = {}, {}
    for name in SYSTEMS:
        if "predictions" not in files.get(name, {}):
            print(f"  skipping {name}: no predictions file in {args.results}")
            continue
        predictions[name] = json.load(open(files[name]["predictions"], encoding="utf-8"))
        traces[name] = {}
        if "per_question" in files[name]:
            per_question = json.load(open(files[name]["per_question"], encoding="utf-8"))["per_question"]
            traces[name] = {qid: entry.get("trace") for qid, entry in per_question.items()}
        answers = predictions[name]["answer"]
        missing = sum(qid not in answers for qid in by_id)
        empty = sum(answers.get(qid, "") == "" for qid in by_id)
        print(f"  {name}: {files[name]['predictions'].name} | {missing} missing, {empty} empty or missing answers")
    if not predictions:
        raise SystemExit("No prediction files found.")
    names = list(predictions)
    display = [SYSTEMS[n] for n in names]

    #Table: official metrics
    metrics = {n: official_metrics(predictions[n], gold) for n in names}
    columns = ("em", "f1", "sp_em", "sp_f1", "joint_em", "joint_f1")
    print("\n== Official metrics (%)")
    for n in names:
        print(f"{n:26s} " + " ".join(f"{k}={metrics[n][k]:5.1f}" for k in columns))
    best = {k: max(metrics[n][k] for n in names) for k in columns}

    def main_row(n: str) -> list[str]:
        row = [SYSTEMS[n]]
        for k in columns:
            no_sp = n == "zero_shot" and k.startswith(("sp", "joint"))  # zero-shot cites no facts
            row.append("--" if no_sp else fmt(metrics[n][k], best[k]))
        return row

    write_table(
        tables / "tab_main.tex", "lcccccc",
        [" & \\multicolumn{2}{c}{Answer} & \\multicolumn{2}{c}{SP} & \\multicolumn{2}{c}{Joint} \\\\",
         "System & EM & F1 & EM & F1 & EM & F1 \\\\"],
        [[main_row(n) for n in group if n in predictions] for group in GROUPS])

    #per-question records
    corpus, corpus_source = corpus_titles(args.index, gold)
    per = {}
    for n in names:
        per[n] = {}
        for qid, dp in by_id.items():
            answer = predictions[n]["answer"].get(qid, "")
            gold_titles = {t for t, _ in dp["supporting_facts"]}
            cited = {t for t, _ in predictions[n]["sp"].get(qid, [])}
            seen, read = paragraphs_seen_and_read(n, dp, traces[n].get(qid))
            per[n][qid] = {
                "em": 100 * float(exact_match_score(answer, dp["answer"])),
                "f1": 100 * f1_score(answer, dp["answer"])[0],
                "seen": gold_titles <= seen,
                "read": gold_titles <= read,
                "cited": gold_titles <= cited,
            }
    in_corpus = {qid: {t for t, _ in dp["supporting_facts"]} <= corpus for qid, dp in by_id.items()}
    supplied = {qid: {t for t, _ in dp["supporting_facts"]} <= {c[0] for c in dp["context"]}
                for qid, dp in by_id.items()}
    ceiling = pct(sum(in_corpus.values()), total)
    supplied_pct = pct(sum(supplied.values()), total)

    #Table: by question type
    types = [t for t in ("bridge", "comparison") if any(dp["type"] == t for dp in gold)]
    ids_by_type = {t: [q for q, dp in by_id.items() if dp["type"] == t] for t in types}
    by_type = {n: {t: (sum(per[n][q]["em"] for q in ids_by_type[t]) / len(ids_by_type[t]),
                       sum(per[n][q]["f1"] for q in ids_by_type[t]) / len(ids_by_type[t]))
                   for t in types} for n in names}
    print("\n== Answer EM / F1 (%) by question type")
    for n in names:
        print(f"{n:26s} " + " | ".join(f"{t} {by_type[n][t][0]:.1f} / {by_type[n][t][1]:.1f}" for t in types))
    best_em = {t: max(by_type[n][t][0] for n in names) for t in types}
    best_f1 = {t: max(by_type[n][t][1] for n in names) for t in types}
    write_table(
        tables / "tab_by_type.tex", "l" + "c" * len(types),
        ["System & " + " & ".join(f"{t.capitalize()} ({len(ids_by_type[t]):,})" for t in types) + " \\\\"],
        [[[SYSTEMS[n]] + [f"{fmt(by_type[n][t][0], best_em[t])} / {fmt(by_type[n][t][1], best_f1[t])}"
                          for t in types] for n in group if n in predictions] for group in GROUPS])

    # Table: gold-paragraph coverage
    retrieval = [n for n in names if n != "zero_shot"]
    coverage = {n: {k: pct(sum(per[n][q][k] for q in by_id), total) for k in ("seen", "read", "cited")}
                for n in retrieval}
    print(f"\n== Gold-paragraph coverage (% of questions with BOTH gold paragraphs)")
    print(f"corpus: {corpus_source} ({len(corpus):,} titles) contains both: {ceiling:.1f}%")
    print(f"paragraphs supplied with the Dev file contain both: {supplied_pct:.1f}%")
    for n in retrieval:
        c = coverage[n]
        print(f"{n:26s} retrieved {c['seen']:5.1f} | read {c['read']:5.1f} | cited {c['cited']:5.1f}")
    best_cov = {k: max(coverage[n][k] for n in retrieval) for k in ("seen", "read", "cited")}
    write_table(
        tables / "tab_coverage.tex", "lccc",
        ["System & Retrieved & Read & Cited \\\\"],
        [[[SYSTEMS[n]] + [fmt(coverage[n][k], best_cov[k]) for k in ("seen", "read", "cited")]
          for n in group if n in coverage] for group in GROUPS[1:]]
        + [[[f"Corpus upper bound & \\multicolumn{{3}}{{c}}{{{ceiling:.1f}}}"]]])

    # Table: significance
    print(f"\n== Paired permutation tests ({SAMPLES:,} sign flips)")
    rows = []
    for a, b in PAIRS:
        if a not in predictions or b not in predictions:
            continue
        row = [f"{SYSTEMS[a]} vs.\\ {SYSTEMS[b]}"]
        for metric in ("em", "f1"):
            diff, p = permutation_test([per[a][q][metric] - per[b][q][metric] for q in by_id])
            print(f"{a} vs {b} {metric.upper()}: {diff:+.1f}  p={p:.3f}")
            row += [f"{diff:+.1f}", p_text(p)]
        rows.append(row)
    if rows:
        write_table(
            tables / "tab_significance.tex", "lcccc",
            [" & \\multicolumn{2}{c}{EM} & \\multicolumn{2}{c}{F1} \\\\",
             "Comparison & $\\Delta$ & $p$ & $\\Delta$ & $p$ \\\\"],
            [rows])

    # Table: where the best system's wrong answers fail
    if BEST in predictions:
        stages = {
            "Gold paragraph not in corpus": 0,
            "Not retrieved": 0,
            "Retrieved, not selected": 0,
            "Read both, partial answer": 0,
            "Read both, wrong answer": 0,
        }
        for q in by_id:
            r = per[BEST][q]
            if r["em"] == 100:
                continue
            if not in_corpus[q]:
                stages["Gold paragraph not in corpus"] += 1
            elif not r["seen"]:
                stages["Not retrieved"] += 1
            elif not r["read"]:
                stages["Retrieved, not selected"] += 1
            elif r["f1"] > 0:
                stages["Read both, partial answer"] += 1
            else:
                stages["Read both, wrong answer"] += 1
        errors = sum(stages.values())
        print(f"\n== Error stages, {BEST} ({errors:,} wrong answers)")
        for k, v in stages.items():
            print(f"{k:32s} {v:6,} ({pct(v, errors):.1f}%)")
        read_both = stages["Read both, partial answer"] + stages["Read both, wrong answer"]
        print(f"wrong answers with both gold paragraphs in the answer prompt: {pct(read_both, errors):.1f}%")
        write_table(
            tables / "tab_errors.tex", "lrr", ["Stage & $n$ & Share \\\\"],
            [[[k, f"{v:,}", f"{pct(v, errors):.1f}\\%"] for k, v in stages.items()],
             [["Total wrong (EM $=0$)", f"{errors:,}", "100.0\\%"]]])
        single_bars(list(stages), list(stages.values()),
                    f"Questions (of {errors:,} wrong answers)", figures / "fig_errors.pdf")

    # Table: bridge-entity accuracy (bridge questions only)
    rows = []
    print("\n== Bridge entity on bridge questions (named entity matches a gold paragraph title)")
    for n in BRIDGE_SYSTEMS:
        if n not in predictions:
            continue
        hit_ids, miss_ids = [], []
        for q in ids_by_type.get("bridge", []):
            hops = (traces[n].get(q) or {}).get("hops", [])
            entities = [h["bridge_entity"] for h in hops if h.get("bridge_entity")]
            if not entities:
                continue
            gold_norm = {norm_title(t) for t, _ in by_id[q]["supporting_facts"]}
            (hit_ids if norm_title(entities[-1]) in gold_norm else miss_ids).append(q)
        named = len(hit_ids) + len(miss_ids)
        hit_rate = pct(len(hit_ids), named)
        em_hit = sum(per[n][q]["em"] for q in hit_ids) / max(len(hit_ids), 1)
        em_miss = sum(per[n][q]["em"] for q in miss_ids) / max(len(miss_ids), 1)
        print(f"{n:26s} named {named:,} | matches gold {hit_rate:.1f}% | EM if match {em_hit:.1f} | "
              f"EM if not {em_miss:.1f} | gap {em_hit - em_miss:.1f}")
        rows.append([SYSTEMS[n], f"{named:,}", f"{hit_rate:.1f}", f"{em_hit:.1f}", f"{em_miss:.1f}"])
    if rows:
        write_table(
            tables / "tab_bridge.tex", "lcccc",
            ["System & Named & Match (\\%) & EM, match & EM, no match \\\\"], [rows])

    # Figures
    grouped_bars(display,
                 [("EM", [metrics[n]["em"] for n in names], BLUE),
                  ("F1", [metrics[n]["f1"] for n in names], ORANGE)],
                 "Answer score (%)", figures / "fig_main_scores.pdf")
    if len(types) == 2:
        grouped_bars(display,
                     [(f"{t.capitalize()} ({len(ids_by_type[t]):,})", [by_type[n][t][0] for n in names], c)
                      for t, c in zip(types, (BLUE, ORANGE))],
                     "Answer EM (%)", figures / "fig_by_type.pdf")
    grouped_bars([SYSTEMS[n] for n in retrieval],
                 [("Retrieved", [coverage[n]["seen"] for n in retrieval], BLUE),
                  ("Read", [coverage[n]["read"] for n in retrieval], ORANGE),
                  ("Cited", [coverage[n]["cited"] for n in retrieval], AQUA)],
                 "Questions with both gold paragraphs (%)", figures / "fig_coverage.pdf",
                 xmax=max(10, 10 * np.ceil((ceiling + 8) / 10)),
                 reference=(ceiling, f"corpus upper bound {ceiling:.1f}%"))

    print(f"\nWrote LaTeX tables to {tables}/ and PDF figures to {figures}/")


if __name__ == "__main__":
    main()
