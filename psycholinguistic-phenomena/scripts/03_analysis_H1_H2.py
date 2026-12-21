"""H1/H2: preregistered mixed models and exploratory allocation comparisons.

H2 keeps the preregistered factorial allocation model and compares both
measures using matched within-stimulus preference models and paired t tests.
Random-effect terms with boundary-zero variance are reduced without using
fixed-effect significance. Initial fits and the reduction path are logged.

Primary: V0_human_original / dbmdz--german-gpt2.
Other models are robustness analyses; other stimulus versions are exploratory.
Uses existing 02 summary.csv; requires Rscript with lme4, lmerTest, emmeans.
Particle-free designs compare AI-target and NAI-target conditions at
post_particle (first word after the omitted particle slot). No fictitious
aber/doch labels are introduced. Only H1 and H2 contrasts are tested.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import tempfile
import subprocess
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
REGIONS = ("pre_particle", "particle", "post_particle",
           "disambiguation_onset", "denial_end")
DESIGNS = {"V0_human_original", "V1_ohne_Partikel", "V2_ohne_Genushinweis", "V3_mit_wollen",
           "V3b", "V3c", "V4_lexikalisch", "V4b", "V4c"}
METRICS = ("attention_entropy_bits", "ai_mean_attention", "nai_mean_attention",
           "ai_share_of_clause_attention", "nai_share_of_clause_attention")
META = ("variant", "stimulus_id", "item", "statement_order", "denial_target",
        "particle_identity", "region_type", "sentence", "region_start", "region_end",
        *(f"{r}_word_position" for r in REGIONS))
REQUIRED = set((*META, "layer", "head", *METRICS))
COLORS = ("#226aa2", "#c94e36")
NAMES = {
    "pre_particle": "Pre-particle",
    "particle": "Particle",
    "post_particle": "Post-particle",
    "disambiguation_onset": "Divergence",
    "denial_end": "Denial end",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "axes.labelcolor": "#243448",
    "text.color": "#243448", "axes.titleweight": "bold",
})


@dataclass(frozen=True)
class Stage:
    regions: tuple[str, ...]
    representative: str
    label: str
    table_label: str
    before_factor: bool


def read_summary(path: Path) -> pd.DataFrame:
    header = set(pd.read_csv(path, nrows=0).columns)
    missing = REQUIRED - header
    if missing:
        raise ValueError(f"{path}: missing columns {sorted(missing)}; "
                         "regenerate metrics with multi-region 02_extract_metrics.py")
    df = pd.read_csv(path, usecols=sorted(REQUIRED), keep_default_na=False,
                     na_values=["", "NaN", "nan"])
    if df.empty:
        raise ValueError(f"{path}: empty metrics file")
    ids = ["stimulus_id", "region_type", "layer", "head"]
    if df[ids].isna().any().any() or df.duplicated(ids).any():
        raise ValueError(f"{path}: missing or duplicate stimulus/region/layer/head identifiers")
    if len(set(df.variant)) != 1 or not set(df.region_type).issubset(REGIONS):
        raise ValueError(f"{path}: inconsistent design or query labels")
    if not set(df.denial_target).issubset({"AI", "NAI"}):
        raise ValueError(f"{path}: invalid denial target")
    if set(df.statement_order) != {"x", "y"}:
        raise ValueError(f"{path}: expected both x/y statement orders")
    for col in METRICS:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if np.isinf(df[col]).any():
            raise ValueError(f"{path}: infinite values in {col}")
    allocation = df[list(METRICS[1:])].stack().to_numpy()
    if ((allocation < 0) | (allocation > 1)).any():
        raise ValueError(f"{path}: attention measures outside [0, 1]")
    shares = df[list(METRICS[3:])].dropna()
    if not np.allclose(shares.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError(f"{path}: AI/NAI clause shares must sum to 1")

    # No attention-head pseudoreplication. Every stimulus/query must have the
    # same full layer/head set; missing metrics cannot silently change the set.
    n_heads = len(set(zip(df.layer, df["head"])))
    grouped = df.groupby(["stimulus_id", "region_type"], sort=False)
    sizes = grouped.size()
    if (sizes != n_heads).any():
        raise ValueError(f"{path}: incomplete head/layer coverage")
    meta_cols = [c for c in META if c not in ("stimulus_id", "region_type")]
    for col in meta_cols:
        if (grouped[col].nunique(dropna=False) != 1).any():
            raise ValueError(f"{path}: inconsistent {col} within a stimulus/query")
    avg = grouped[list(METRICS)].mean()
    avg = avg.where(grouped[list(METRICS)].count().eq(sizes, axis=0))
    return grouped[meta_cols].first().join(avg).reset_index()


def strict_mean(g, columns):
    return g[list(columns)].mean().where(g[list(columns)].count().eq(g.size(), axis=0))


def stages_and_cells(stimuli: pd.DataFrame):
    """Align the annotated query regions in their observed word order."""
    particles = set(stimuli.particle_identity)
    has_particle = particles == {"aber", "doch"}
    if not has_particle and particles != {"none"}:
        raise ValueError("Expected both aber and doch, or exclusively no-particle stimuli")
    expected = set(REGIONS) if has_particle else set(REGIONS) - {"particle"}
    if set(stimuli.region_type) != expected:
        raise ValueError(f"Expected {sorted(expected)}; got {sorted(set(stimuli.region_type))}")

    groups = {r: stimuli[stimuli.region_type == r].set_index("stimulus_id").sort_index()
              for r in REGIONS if r in expected}
    all_ids = set(stimuli.stimulus_id)
    expected_cells = {(o, t, p) for o in ("x", "y") for t in ("AI", "NAI") for p in particles}
    for r, d in groups.items():
        if set(d.index) != all_ids or not d.index.is_unique:
            raise ValueError(f"{r}: incomplete or duplicate stimulus coverage")
        if d.duplicated(["item", "statement_order", "denial_target", "particle_identity"]).any():
            raise ValueError(f"{r}: duplicate item/order/target/particle cells")
        for item, g in d.groupby("item", sort=False):
            if set(zip(g.statement_order, g.denial_target, g.particle_identity)) != expected_cells:
                raise ValueError(f"{r}: incomplete factorial cells at item {item}")
        if d[f"{r}_word_position"].isna().any():
            raise ValueError(f"{r}: missing word positions")

    # Merge region names only if they refer to exactly the same character span
    # in EVERY stimulus. A final word can coincide with a previous stage for
    # individual short denials without being identical throughout the design.
    aliases = []
    for r in REGIONS:
        if r not in groups:
            continue
        d = groups[r]
        match = next((a for a in aliases if d[["region_start", "region_end"]].equals(
            groups[a[0]][["region_start", "region_end"]])), None)
        if match is None:
            aliases.append([r])
        else:
            other = groups[match[0]]
            if not np.allclose(d[list(METRICS)], other[list(METRICS)],
                               atol=1e-5, rtol=1e-5, equal_nan=True):
                raise ValueError(f"{r} and {match[0]} annotate the same span but metrics disagree")
            match.append(r)

    def order(a):
        if "denial_end" in a and len(a) == 1:
            return float("inf")
        return float(groups[a[0]][f"{a[0]}_word_position"].median())

    labels = ("aber", "doch") if has_particle else ("AI denial", "NAI denial")
    stages = []
    item_cells = []
    diagnostics = []
    for stage_index, alias in enumerate(sorted(aliases, key=order)):
        r = "particle" if "particle" in alias else alias[0]
        d = groups[r].copy()
        positions = d[f"{r}_word_position"]
        boundary = d["particle_word_position"] if has_particle else d["disambiguation_onset_word_position"]
        if boundary.isna().any():
            raise ValueError(f"{r}: missing particle/divergence position")
        factor_visible = positions >= boundary
        if factor_visible.nunique() != 1:
            raise ValueError(f"{r}: factor availability differs across stimuli")
        before_factor = not bool(factor_visible.iloc[0])

        # Verify identical prefixes when the compared factor has not yet been
        # encountered. Pool its future condition labels into one item baseline;
        # draw that same baseline twice so the time course is continuous.
        if before_factor:
            d["prefix"] = [s[:int(end)] for s, end in zip(d.sentence, d.region_end)]
            check = ["item", "statement_order", "denial_target"] if has_particle else [
                "item", "statement_order", "particle_identity"]
            g = d.groupby(check, sort=False)
            if (g.prefix.nunique() != 1).any():
                raise ValueError(f"{r}: supposed shared query prefixes are not identical")
            spread = (g[list(METRICS)].max() - g[list(METRICS)].min()).to_numpy(dtype=float)
            max_difference = float(np.nanmax(spread)) if np.isfinite(spread).any() else 0
            if max_difference > 1e-4:
                diagnostics.append(f"{r}: shared-prefix metric discrepancy up to {max_difference:.3g}; pooled for display.")
            means = strict_mean(d.groupby("item", sort=False), METRICS).reset_index()
            cells = pd.concat([means.assign(group=label) for label in labels], ignore_index=True)
        else:
            d["group"] = d.particle_identity if has_particle else d.denial_target.map(
                {"AI": labels[0], "NAI": labels[1]})
            cells = strict_mean(d.groupby(["item", "group"], sort=False), METRICS).reset_index()

        # In a particle design both AI and NAI denial conditions and x/y orders
        # are equally weighted. In a particle-free design x/y are equally weighted.
        cells["stage"] = stage_index
        item_cells.append(cells)
        pos = sorted(set(int(v) for v in positions))
        word_label = "Final word" if "denial_end" in alias and len(alias) == 1 else (
            f"Word {pos[0]}" if len(pos) == 1 else f"Words {pos[0]}–{pos[-1]}")
        description = " / ".join(
            ("Pre-slot" if a == "pre_particle" else "Post-slot" if a == "post_particle" else NAMES[a])
            if not has_particle else NAMES[a] for a in alias
        )
        label = f"{word_label}\n{description}"
        table_label = f"{word_label}: {description}"
        stages.append(Stage(tuple(alias), r, label, table_label, before_factor))
    return stages, pd.concat(item_cells, ignore_index=True), has_particle, labels, diagnostics


def mean_ci(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    n = len(a)
    if n == 0:
        return n, np.nan, np.nan, np.nan
    mean = float(a.mean())
    if n < 2:
        return n, mean, np.nan, np.nan
    half = float(stats.t.ppf(.975, n - 1) * a.std(ddof=1) / math.sqrt(n))
    return n, mean, mean - half, mean + half


def stage_data(cells, labels, stage_index):
    d = cells[cells.stage == stage_index]
    result = {key: d.pivot(index="item", columns="group", values=metric).reindex(columns=labels)
              for key, metric in zip(("entropy", "matrix", "relative", "share_matrix", "share_relative"), METRICS)}
    # Separate complete-case sets by hypothesis; keep every compared condition
    # aligned to the same items at this stage for means and paired differences.
    result["entropy"] = result["entropy"].dropna()
    complete_h2 = result["matrix"].dropna().index.intersection(result["relative"].dropna().index)
    result["matrix"] = result["matrix"].loc[complete_h2]
    result["relative"] = result["relative"].loc[complete_h2]
    result["h1diff"] = result["entropy"][labels[0]] - result["entropy"][labels[1]]
    preference = result["relative"] - result["matrix"]
    result["h2diff"] = preference[labels[0]] - preference[labels[1]]

    # Match the two share regions by item, just as for per-token allocation.
    complete_share = (result["share_matrix"].dropna().index
                      .intersection(result["share_relative"].dropna().index))
    for region in ("share_matrix", "share_relative"):
        result[region] = result[region].loc[complete_share]
    share_pref = result["share_relative"] - result["share_matrix"]
    result["share_h2diff"] = share_pref[labels[0]] - share_pref[labels[1]]
    return result


def paired_interaction(values, measure, has_particle):
    """One difference of differences per item; two-sided one-sample t test."""
    x = np.asarray(values, dtype=float)
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("H2 paired test requires at least two complete items")
    n, estimate, lo, hi = mean_ci(x)
    se = float(x.std(ddof=1) / math.sqrt(n))
    t = estimate / se if se > 1e-14 else np.nan
    return dict(measure=measure, method="paired_t", status="exploratory",
                hypothesis="H2", contrast=("(NAI-AI)_aber - (NAI-AI)_doch" if has_particle
                                           else "(NAI-AI)_AI-target - (NAI-AI)_NAI-target"),
                predicted_direction="positive" if has_particle else "not specified",
                estimate=estimate,
                se=se, df=n-1, lower95=lo, upper95=hi, t=t,
                p=float(2 * stats.t.sf(abs(t), n-1)) if np.isfinite(t) else np.nan,
                n_items=n, singular=None, converged=None, rank_deficient=None,
                note="" if np.isfinite(t) else "Zero variance; t test undefined")


def fmt(x, digits=3):
    return f"{x:.{digits}f}" if np.isfinite(x) else "NA"


def p_fmt(p):
    if not np.isfinite(p):
        return "NA"
    return f"{p:.2e}" if p < .001 else f"{p:.3f}"


def format_test(result, hypothesis, has_particle):
    if result is None:
        return "Model contrast unavailable."
    digits = 6 if hypothesis.startswith("H2") else 4
    estimate = (f"Estimate {fmt(result['estimate'], digits)}; 95% CI "
                f"[{fmt(result['lower95'], digits)}, {fmt(result['upper95'], digits)}]; "
                f"t({fmt(result['df'], 1)}) = {fmt(result['t'], 2)}, p = {p_fmt(result['p'])}.")
    if result["singular"] or not result["converged"] or result["rank_deficient"]:
        estimate += " Model diagnostics flagged."
    return estimate


def add_series(ax, xs, values, label, color, linestyle="-", marker="o"):
    stats_ = [mean_ci(v) for v in values]
    means = [v[1] for v in stats_]
    half = [v[1]-v[2] if np.isfinite(v[2]) else 0.0 for v in stats_]
    ax.errorbar(xs, means, yerr=half, color=color, linestyle=linestyle,
                marker=marker, markersize=5.5, capsize=3, linewidth=1.8,
                label=label, zorder=3)


def axes_style(ax):
    ax.grid(axis="y", color="#dce4ec", linewidth=.7)
    ax.set_axisbelow(True)
    ax.spines["left"].set_color("#a0afbd")
    ax.spines["bottom"].set_color("#a0afbd")


def draw_profile(pdf, stages, data, labels, has_particle, test, hyp, variant, model):
    xs = np.arange(len(stages))
    critical_region = "particle" if has_particle else "post_particle"
    primary = next(i for i, stage in enumerate(stages) if critical_region in stage.regions)
    fig, (top, diff) = plt.subplots(2, 1, figsize=(11.7, 8.3), sharex=True,
                                    gridspec_kw={"height_ratios": [1.65, 1]})
    fig.subplots_adjust(left=.105, right=.965, top=.78, bottom=.25, hspace=.30)
    heading = {"H1": "H1 — Attention entropy",
               "H2": "H2 — Mean attention per token",
               "H2_share": "H2 — Clause attention share (exploratory)"}[hyp]
    fig.text(.075, .955, f"{variant}  |  {model}", fontsize=11, color="#60788c")
    fig.text(.075, .903, heading, fontsize=22, fontweight="bold")
    fig.text(.075, .865, "Sequential query regions • means and 95% item-level confidence intervals"
             + ("" if has_particle else " • exploratory, no particles"),
             fontsize=10.5, color="#526579")
    for ax in (top, diff):
        axes_style(ax)
        if primary is not None:
            ax.axvspan(primary-.20, primary+.20, color="#dbe5ed", alpha=.65, zorder=0)
        ax.set_xlim(-.30, len(xs)-.70)

    if hyp == "H1":
        for i, label in enumerate(labels):
            add_series(top, xs, [d["entropy"][label] for d in data],
                       label, COLORS[i])
        top.set_ylabel("Attention entropy (bits)")
        add_series(diff, xs, [d["h1diff"] for d in data],
                   "Paired difference", "#2c4a60", marker="D")
        diff.set_ylabel(f"{labels[0]} − {labels[1]}\n(bits)")
        contrast = "H1: entropy(aber) − entropy(doch) at the particle; predicted negative."
    else:
        for i, label in enumerate(labels):
            for region, linestyle, marker in (("matrix", "--", "s"), ("relative", "-", "o")):
                clause = "matrix / AI" if region == "matrix" else "relative / NAI"
                add_series(top, xs, [d[region][label] for d in data], f"{label} · {clause}",
                           COLORS[i], linestyle=linestyle, marker=marker)
        top.set_ylabel("Share of AI + NAI attention" if hyp == "H2_share"
                       else "Mean attention weight\nper model token")
        add_series(diff, xs, [d["h2diff"] for d in data],
                   "Paired interaction", "#2c4a60", marker="D")
        diff.set_ylabel("Difference in\nNAI − AI preference")
        contrast = "H2: (relative − matrix at aber) − (relative − matrix at doch); predicted positive."

    diff.axhline(0, color="#7c8b99", linestyle=":", linewidth=1)
    diff.set_xticks(xs, [s.label for s in stages], fontsize=9.5)
    diff.set_xlabel("Annotated position in the denial (ordered left to right)", labelpad=9)
    handles, legend_labels = top.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", bbox_to_anchor=(.54, .83),
               ncol=2 if hyp == "H1" else 4, frameon=False, fontsize=10)

    if has_particle:
        footer = contrast
    elif hyp == "H1":
        footer = "H1 analogue: entropy(AI-target) − entropy(NAI-target) at the post-slot word."
    else:
        footer = "H2 analogue: (NAI−AI at AI-target) − (NAI−AI at NAI-target) at the post-slot word."
    fig.text(.075, .125, footer, fontsize=11, fontweight="bold")
    fig.text(.075, .084, format_test(test, hyp, has_particle), fontsize=9.4)
    note = "Shading marks the only tested position. Other points and intervals are descriptive."
    fig.text(.075, .038, note + " Shared pre-factor prefixes are pooled.",
             fontsize=9.2, color="#526579")
    pdf.savefig(fig)
    plt.close(fig)


def cell_text(values):
    n, mean, lo, hi = mean_ci(values)
    return f"{fmt(mean, 5)}\n[{fmt(lo, 5)}, {fmt(hi, 5)}]" if n else "NA"


def table_page(pdf, stages, data, labels, has_particle, h1_test, h2_test,
               variant, model, item_count, diagnostics):
    fig = plt.figure(figsize=(11.7, 8.3))
    fig.text(.075, .955, f"{variant}  |  {model}", fontsize=11, color="#60788c")
    fig.text(.075, .903, "Descriptive estimates and analysis methods", fontsize=21, fontweight="bold")
    fig.text(.075, .860, f"{item_count} items in the design. Entries are means [95% CI] across available paired items.",
             fontsize=10.5, color="#526579")

    def table(ax, headers, rows, widths):
        ax.axis("off")
        t = ax.table(cellText=rows, colLabels=headers, colWidths=widths, cellLoc="center",
                     loc="upper left", bbox=[0, 0, 1, 1])
        t.auto_set_font_size(False)
        t.set_fontsize(9)
        for (row, col), cell in t.get_celld().items():
            cell.set_linewidth(.5)
            cell.set_edgecolor("#d6e0e8")
            if row == 0:
                cell.set_facecolor("#e6eef4")
                cell.set_text_props(weight="bold")
            elif row % 2 == 0:
                cell.set_facecolor("#f6f8fa")
            if col == 0:
                cell.set_text_props(ha="left")

    rows1, rows2 = [], []
    for stage, d in zip(stages, data):
        title = stage.table_label.replace(": ", ":\n")
        rows1.append([title, *[cell_text(d["entropy"][l]) for l in labels],
                      cell_text(d["h1diff"]), str(len(d["h1diff"]))])
        rows2.append([title, *[cell_text(d[reg][l]) for l in labels for reg in ("matrix", "relative")],
                      cell_text(d["h2diff"]), str(len(d["h2diff"]))])
    fig.text(.075, .820, "H1  ·  Entropy (bits)", fontweight="bold", fontsize=12)
    table(fig.add_axes([.075, .565, .85, .238]),
          ["Query position", *labels, "Paired difference", "n"], rows1, [.32, .21, .21, .21, .05])
    fig.text(.075, .527, "H2  ·  Mean attention per model token", fontweight="bold", fontsize=12)
    table(fig.add_axes([.075, .273, .85, .238]),
          ["Query position", f"{labels[0]}\nMatrix", f"{labels[0]}\nRelative",
           f"{labels[1]}\nMatrix", f"{labels[1]}\nRelative", "Interaction\ncontrast", "n"],
          rows2, [.24, .142, .142, .142, .142, .142, .05])
    lines = [
        ("Descriptive profiles: equal-weight mean over heads/layers, x/y orders, and both denial targets."
         if has_particle else "Descriptive profiles: equal-weight mean over heads/layers and x/y orders by denial target."),
        "H1: entropy in bits over preceding tokens. H2: arithmetic mean attention weight per model token within each clause.",
        "The matrix and relative clauses are structural proxies for AI and NAI. No clause-share normalization.",
        "Intervals in these tables and plots are descriptive item-level t intervals; primary tests use the mixed-effects models.",
        ("Only the particle is tested; identical future-target prefixes are pooled before fitting."
         if has_particle else "Only post_particle (word 3, after the omitted slot) is tested; no aber/doch manipulation."),
        "All positions are 02 annotated regions, not every intervening word. Identical spans are merged.",
    ]
    if not has_particle:
        lines.append("Particle-free conditions: AI vs NAI target contrasts are exploratory analogues, not particle effects.")
    fig.text(.075, .230, "\n".join(lines), va="top", fontsize=9.1, linespacing=1.35)
    if diagnostics:
        fig.text(.075, .048, "Diagnostic: " + "; ".join(diagnostics[:2]),
                 fontsize=8.1, color="#9d4929", wrap=True)
    pdf.savefig(fig)
    plt.close(fig)


R_CODE = r"""
# Run by Python on one averaged critical-region dataset.
args <- commandArgs(trailingOnly = TRUE)
suppressPackageStartupMessages({
  library(lme4)
  library(lmerTest)
  library(emmeans)
})
options(contrasts = c("contr.sum", "contr.poly"))
d <- read.csv(args[1], fileEncoding = "UTF-8")
out <- args[2]
mode <- args[3]
stopifnot(mode %in% c("early", "late", "no_particle"))
early <- mode == "early"
has_particle <- mode != "no_particle"
d$item <- factor(d$item)
d$statement_order <- factor(d$statement_order, levels = c("x", "y"))
# For particle-present designs the group IS Particle. For particle-free
# designs the group IS Target Content; b/d source rows were identical.
group_levels <- if (has_particle) c("aber", "doch") else c("AI", "NAI")
d$group <- factor(if (has_particle) d$particle_identity else d$denial_target,
                  levels = group_levels)
d$target <- factor(if (early) d$denial_target else rep("unavailable", nrow(d)),
                   levels = if (early) c("AI", "NAI") else "unavailable")
stopifnot(!anyNA(d[, c("item", "statement_order", "group", "target")]))
h1_label <- if (has_particle) "aber - doch" else "AI-target - NAI-target"
h2_label <- if (has_particle) "(NAI-AI)_aber - (NAI-AI)_doch" else
  "(NAI-AI)_AI-target - (NAI-AI)_NAI-target"
main_status <- if (has_particle) "primary" else "exploratory_baseline"
h1_direction <- if (has_particle) "negative" else "not specified"
h2_direction <- if (has_particle) "positive" else "not specified"
# Numeric sum-coding for uncorrelated by-item random slopes (P = group).
d$P <- ifelse(d$group == group_levels[1], .5, -.5)
d$O <- ifelse(d$statement_order == "x", .5, -.5)
d$T <- ifelse(d$target == "AI", .5, -.5)
d$PT <- d$P * d$T

# Random-effects structure not specified beyond item effects in AsPredicted.
# Start with the same uncorrelated slopes as in the previous script.
# Remove ONLY components whose fitted SD relative to residual SD is < 1e-4
# (the usual lme4 singularity tolerance for independent random effects).
# Keep an item intercept even if it is singular; never remove all item effects.
# If an actual optimization warning remains, do not use singularity to simplify.
# The same rule is used for every version and outcome, regardless of p-values.
ctl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 200000))
tol <- 1e-4
optimization_ok <- function(m) {
  messages <- m@optinfo$conv$lme4$messages
  non_singular_messages <- messages[!grepl("boundary (singular) fit", messages, fixed = TRUE)]
  isTRUE(m@optinfo$conv$opt == 0) && length(non_singular_messages) == 0L
}
reduction_log <- list()
fit_reduced <- function(fixed, dat, slopes, label, stimulus = FALSE) {
  terms <- c(item_intercept = "(1 | item)",
             setNames(paste0("(0 + ", slopes, " | item)"), slopes))
  if (stimulus) terms <- c(terms, stimulus_intercept = "(1 | stimulus_id)")
  step <- 0L
  repeat {
    f <- as.formula(paste(fixed, paste(terms, collapse = " + "), sep = " + "))
    m <- lmer(f, data = dat, REML = TRUE, control = ctl, na.action = na.fail)
    v <- as.data.frame(VarCorr(m))
    v <- v[!is.na(v$var1) & is.na(v$var2), ]
    v$term <- ifelse(v$var1 != "(Intercept)", v$var1,
                     ifelse(v$grp == "stimulus_id", "stimulus_intercept",
                            "item_intercept"))
    v$relative_sd <- v$sdcor / sigma(m)
    stopifnot(setequal(v$term, names(terms)))
    zeros <- v$term[v$relative_sd < tol & v$term != "item_intercept"]
    remove <- intersect(names(terms), zeros)
    can_reduce <- isSingular(m, tol = tol) && optimization_ok(m) &&
      length(remove) > 0L
    # Save starting and every later model, including diagnostics.
    reduction_log[[length(reduction_log) + 1L]] <<- list(
      model = label, step = step, formula = f, variance = v,
      singular = isSingular(m, tol = tol), converged = optimization_ok(m),
      removed = if (can_reduce) remove else character(0))
    if (!can_reduce) return(m)
    terms <- terms[!names(terms) %in% remove]
    step <- step + 1L
  }
}

entropy_fixed <- if (early) "entropy ~ group * target + statement_order" else
  "entropy ~ group + statement_order"
entropy_slopes <- if (early) c("P", "T", "PT", "O") else c("P", "O")
m1 <- fit_reduced(entropy_fixed, d, entropy_slopes, "H1 entropy")

# Two discourse regions per query. Their rows are paired, not independent
# stimuli. The stimulus intercept accounts for this repeated measurement.
a <- rbind(transform(d, discourse_region = "AI", allocation = ai_mean_attention,
                     clause_share = ai_share_of_clause_attention),
           transform(d, discourse_region = "NAI", allocation = nai_mean_attention,
                     clause_share = nai_share_of_clause_attention))
a$discourse_region <- factor(a$discourse_region, levels = c("AI", "NAI"))
a$stimulus_id <- factor(a$stimulus_id)
a$R <- ifelse(a$discourse_region == "NAI", .5, -.5)
a$PR <- a$P * a$R
a$TR <- a$T * a$R
a$PTR <- a$P * a$T * a$R
allocation_fixed <- if (early) {
  "allocation ~ group * discourse_region * target + statement_order"
} else "allocation ~ group * discourse_region + statement_order"
allocation_slopes <- if (early) c("P", "R", "T", "PR", "PT", "TR", "PTR", "O") else
  c("P", "R", "PR", "O")
m2 <- fit_reduced(allocation_fixed, a, allocation_slopes,
                  "H2 factorial mean per token", stimulus = TRUE)

# EXPLORATORY matched models: one observation per stimulus, its NAI - AI
# preference. The particle effect IS the H2 difference of differences.
# This explicitly handles pairing. Especially important for normalized
# shares, since share_NAI = 1 - share_AI, not independent observations.
# Use the same fixed effects, candidate slopes and zero-variance rule for
# both measures. Retained random effects can differ by outcome.
pref_fixed <- if (early) "preference ~ group * target + statement_order" else
  "preference ~ group + statement_order"
d_mean <- transform(d, preference = nai_mean_attention - ai_mean_attention)
d_share <- transform(d, preference = nai_share_of_clause_attention - ai_share_of_clause_attention)
m2_pref <- fit_reduced(pref_fixed, d_mean, entropy_slopes, "H2 mean preference")
m2_share <- fit_reduced(pref_fixed, d_share, entropy_slopes, "H2 share preference")

# Use model-based marginal means with equal weights over target and order.
# Two-sided tests and 95% CIs, report the preregistered direction separately.
emm <- function(m, specs, ...) emmeans(m, specs, data = model.frame(m),
                                       weights = "equal", lmer.df = "satterthwaite", ...)
collect <- function(m, grid, weights, hypothesis, label, status, direction) {
  z <- as.data.frame(summary(contrast(grid, list(planned = weights)),
                             infer = c(TRUE, TRUE), adjust = "none"))
  lower <- if ("lower.CL" %in% names(z)) z$lower.CL else z$asymp.LCL
  upper <- if ("upper.CL" %in% names(z)) z$upper.CL else z$asymp.UCL
  stat <- if ("t.ratio" %in% names(z)) z$t.ratio else z$z.ratio
  data.frame(hypothesis = hypothesis, contrast = label, status = status,
             predicted_direction = direction, estimate = z$estimate,
             se = z$SE, df = z$df, lower95 = lower, upper95 = upper,
             t = stat, p = z$p.value, n_items = length(unique(d$item)),
             singular = isSingular(m),
             converged = optimization_ok(m),
             rank_deficient = anyNA(fixef(m, add.dropped = TRUE)))
}

# Exactly two contrasts: H1 group main effect, H2 group-by-region
# interaction. Target (when already available) is averaged out.
e1 <- emm(m1, ~ group)
w1 <- ifelse(as.data.frame(e1)$group == group_levels[1], 1, -1)
h1 <- collect(m1, e1, w1, "H1", h1_label, main_status, h1_direction)
e2 <- emm(m2, ~ group * discourse_region)
g2 <- as.data.frame(e2)
w2 <- ifelse(g2$group == group_levels[1], 1, -1) *
      ifelse(g2$discourse_region == "NAI", 1, -1)
h2 <- collect(m2, e2, w2, "H2", h2_label, main_status, h2_direction)
tests <- rbind(h1, h2)

# The matched exploratory tests estimate exactly the same H2 contrast.
preference_contrast <- function(m) {
  grid <- emm(m, ~ group)
  g <- as.data.frame(grid)
  w <- ifelse(g$group == group_levels[1], 1, -1)
  collect(m, grid, w, "H2", h2_label, "exploratory", h2_direction)
}
pref_tests <- preference_contrast(m2_pref)
share_tests <- preference_contrast(m2_share)

write.csv(pref_tests, file.path(out, "exploratory_mean_preference_tests.csv"), row.names = FALSE)
write.csv(share_tests, file.path(out, "exploratory_share_model_tests.csv"), row.names = FALSE)
write.csv(tests, file.path(out, "mixed_model_tests.csv"), row.names = FALSE)
write.csv(d, file.path(out, "particle_model_data.csv"), row.names = FALSE)
write.csv(a, file.path(out, "allocation_model_data.csv"), row.names = FALSE)
report <- capture.output({
  cat("H1/H2 mixed-effects analyses at the selected region\n")
  cat("Mode:", mode, "| Region:", if (has_particle) "particle" else "post_particle", "\n")
  cat("Group:", if (has_particle) "Particle (aber vs doch)" else "Target content (AI vs NAI)", "\n")
  cat("Equal target/order weighting; two-sided unadjusted planned contrasts.\n")
  cat("Boundary-zero variance reduction; no tests of fixed effects used in selection.\n")
  cat(if (has_particle) "Factorial per-token model is the Section 5 H2 analysis.\n" else
      "No-particle target contrasts are exploratory analogues of H1/H2, not particle effects.\n")
  cat("Matched exploratory preference models use one within-stimulus NAI - AI difference.\n")
  models <- list("H1: entropy" = m1, "H2: factorial mean allocation" = m2,
                 "Exploratory H2: mean per-token preference" = m2_pref,
                 "Exploratory H2: normalized-share preference" = m2_share)
  for (name in names(models)) {
    m <- models[[name]]
    cat("\n", name, "\n")
    print(formula(m))
    print(VarCorr(m))
    cat("Observations:", nobs(m), "| Items:", length(unique(d$item)), "\n")
    cat("Singular:", isSingular(m), "| Optimizer OK:", optimization_ok(m), "\n")
    print(m@optinfo$conv)
    cat("\n")
  }
  print(tests)
  cat("\nExploratory mean preference contrasts:\n")
  print(pref_tests)
  cat("\nExploratory share preference contrasts:\n")
  print(share_tests)
  diagnostics <- rbind(tests, pref_tests, share_tests)
  if (any(diagnostics$singular | !diagnostics$converged | diagnostics$rank_deficient)) {
    cat("\nWARNING: Inspect flagged singular/convergence/rank-deficient models.\n")
  }
  cat("Singularity and optimizer convergence are separate diagnostics.\n")
  cat("A singular fit must be interpreted cautiously; see also the item-paired contrast.\n")
  cat("\nINITIAL FITS AND VARIANCE REDUCTION PATH\n")
  for (entry in reduction_log) {
    cat("\n", entry$model, " step ", entry$step, "\n", sep = "")
    print(entry$formula)
    print(entry$variance[, c("term", "vcov", "sdcor", "relative_sd")])
    cat("Singular:", entry$singular, "| Optimizer OK:", entry$converged, "\n")
    cat("Removed:", if (length(entry$removed)) paste(entry$removed, collapse = ", ") else "none", "\n")
  }
})
writeLines(report, file.path(out, "mixed_model_results.txt"))
print(tests)
"""

def analysis_scope(variant, model):
    if variant == "V0_human_original":
        return ("Primary preregistered materials" if model == "dbmdz--german-gpt2"
                else "Preregistered model-robustness analysis")
    return "Exploratory design variant"


def critical_inputs(stimuli):
    """Select the only tested region; pool unobserved future targets."""
    has_particle = set(stimuli.particle_identity) == {"aber", "doch"}
    region = "particle" if has_particle else "post_particle"
    d = stimuli.loc[stimuli.region_type == region].copy()
    if d.empty:
        raise ValueError(f"Missing required critical region {region}")
    if not np.isfinite(d[list(METRICS)].to_numpy()).all():
        raise ValueError(f"Non-finite entropy/allocation metrics at {region}")
    cols = ["stimulus_id", "item", "statement_order", "denial_target",
            "particle_identity", *METRICS]
    if not has_particle:
        if set(d.particle_identity) != {"none"}:
            raise ValueError("Unexpected particle identities")
        if (d.post_particle_word_position < d.disambiguation_onset_word_position).any():
            raise ValueError("Cannot test target before it is distinguishable")
        cells = d[cols].copy()
        mode = "no_particle"
    else:
        delta = d.disambiguation_onset_word_position - d.particle_word_position
        if delta.isna().any() or (delta == 0).any() or not ((delta < 0).all() or (delta > 0).all()):
            raise ValueError("Mixed or ambiguous disambiguation timing at the particle")
        mode = "early" if (delta < 0).all() else "late"
    if mode == "early":
        cells = d[cols].copy()
    elif mode == "late":
        d["prefix"] = [s[:int(end)] for s, end in zip(d.sentence, d.region_end)]
        keys = ["item", "statement_order", "particle_identity"]
        grouped = d.groupby(keys, sort=False)
        if (grouped.size() != 2).any() or (grouped.denial_target.nunique() != 2).any():
            raise ValueError("Late design lacks matched AI/NAI target pairs")
        if (grouped.prefix.nunique() != 1).any():
            raise ValueError("Late design has different prefixes before target onset")
        difference = grouped[list(METRICS)].max() - grouped[list(METRICS)].min()
        if (difference.abs() > 1e-4).any().any():
            print("  WARNING: shared-prefix metrics differ > 1e-4; inspect extraction.")
        cells = grouped[list(METRICS)].mean().reset_index()
        cells["stimulus_id"] = [
            f"prefix:{i}:{o}:{p}" for i, o, p in
            zip(cells.item, cells.statement_order, cells.particle_identity)
        ]
        cells["denial_target"] = "unavailable"
    cells = cells.rename(columns={"attention_entropy_bits": "entropy"})
    return cells, mode


def run_mixed_models(stimuli, workdir, rscript):
    cells, mode = critical_inputs(stimuli)
    input_path = workdir / "critical_input.csv"
    cells.to_csv(input_path, index=False)
    helper = workdir / "mixed_models.R"
    helper.write_text(R_CODE, encoding="utf-8")
    cmd = [rscript, "--vanilla", str(helper), str(input_path), str(workdir),
           mode]
    completed = subprocess.run(cmd, capture_output=True, text=True)
    (workdir / "R_output.txt").write_text(completed.stdout + "\n" + completed.stderr,
                                         encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(f"R mixed models failed:\n{completed.stderr}\n"
                           "Check R packages lme4, lmerTest and emmeans.")
    tests = pd.read_csv(workdir / "mixed_model_tests.csv")
    if len(tests) != 2 or set(tests.hypothesis) != {"H1", "H2"}:
        raise RuntimeError("Unexpected R contrast results")
    if not tests.converged.all() or tests.singular.any() or tests.rank_deficient.any():
        print("  WARNING: mixed-model diagnostics flagged; inspect results before inference.")
    share_tests = pd.read_csv(workdir / "exploratory_share_model_tests.csv")
    if len(share_tests) != 1 or set(share_tests.hypothesis) != {"H2"}:
        raise RuntimeError("Unexpected R clause-share contrast results")
    if (share_tests.singular.any() or not share_tests.converged.all()
            or share_tests.rank_deficient.any()):
        print("  WARNING: exploratory share-model diagnostics flagged.")
    pref_tests = pd.read_csv(workdir / "exploratory_mean_preference_tests.csv")
    if len(pref_tests) != 1 or set(pref_tests.hypothesis) != {"H2"}:
        raise RuntimeError("Unexpected mean-preference contrasts")
    if (pref_tests.singular.any() or not pref_tests.converged.all()
            or pref_tests.rank_deficient.any()):
        print("  WARNING: exploratory per-token preference diagnostics flagged.")
    return tests, pref_tests, share_tests, mode


def comparison_table(primary_tests, pref_tests, share_tests, particle_profile, scope, has_particle):
    """Preregistered factorial model plus matched exploratory 2 x 2 comparison."""
    rows = []
    for measure, tests, key, method in (
            ("mean_per_token", primary_tests, "h2diff", "factorial_LMM"),
            ("mean_per_token", pref_tests, "h2diff", "preference_LMM"),
            ("clause_share", share_tests, "share_h2diff", "preference_LMM")):
        row = tests.loc[tests.hypothesis == "H2"].iloc[0].to_dict()
        if len(particle_profile[key]) != row["n_items"]:
            raise ValueError("Paired and mixed-model tests must use the same items")
        row.update(measure=measure, method=method, note="")
        rows.append(row)
        if method == "preference_LMM":
            rows.append(paired_interaction(particle_profile[key], measure, has_particle))
    comparison = pd.DataFrame(rows)
    comparison["analysis_scope"] = scope
    return comparison[["analysis_scope", "measure", "method", "status", "hypothesis",
                       "contrast", "predicted_direction", "estimate", "se", "df",
                       "lower95", "upper95", "t", "p", "n_items",
                       "singular", "converged", "rank_deficient", "note"]]


def comparison_page(pdf, comparison, variant, model, has_particle):
    fig = plt.figure(figsize=(11.7, 8.3))
    fig.text(.075, .955, f"{variant}  |  {model}", fontsize=11, color="#60788c")
    fig.text(.075, .90, "H2 — Compare the two measures and tests", fontsize=20, fontweight="bold")
    fig.text(.075, .85,
             "(NAI − AI) at aber minus (NAI − AI) at doch." if has_particle else
             "(NAI − AI) at AI-target minus (NAI − AI) at NAI-target; post-slot word.",
             fontsize=10.4)
    headers = ["Attention measure", "Test", "Estimate", "95% CI", "p-value", "Model check"]
    rows = []
    for r in comparison.to_dict("records"):
        mixed = r["method"] != "paired_t"
        flagged = mixed and (r["singular"] or not r["converged"] or r["rank_deficient"])
        check = ("Singular" if r["singular"] and r["converged"] and not r["rank_deficient"]
                 else "Flagged" if flagged else "OK") if mixed else "—"
        measure = "Mean per token" if r["measure"] == "mean_per_token" else "Clause share"
        method = {"factorial_LMM": "Factorial LMM*" if has_particle else "Factorial LMM",
                  "preference_LMM": "Preference LMM",
                  "paired_t": "Paired t"}[r["method"]]
        rows.append([measure, method, fmt(r["estimate"], 6),
                     f"[{fmt(r['lower95'], 6)}, {fmt(r['upper95'], 6)}]",
                     p_fmt(r["p"]), check])
    ax = fig.add_axes([.075, .49, .85, .29])
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=headers, cellLoc="center",
                     colWidths=[.19, .19, .13, .25, .12, .12], bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#d6e0e8")
        cell.set_linewidth(.5)
        if r == 0:
            cell.set_facecolor("#e6eef4")
            cell.set_text_props(weight="bold")
        elif r == 1:
            cell.set_facecolor("#e7f2eb")
        elif r % 2 == 0:
            cell.set_facecolor("#f6f8fa")
    fig.text(.075, .455,
             "*Factorial per-token LMM = Section 5 analysis; all other rows exploratory." if has_particle
             else "All rows are exploratory target-based analogues, not particle effects.",
             fontsize=11, fontweight="bold")
    fig.text(.075, .415,
             "Mean per token = clause attention mass / number of model tokens in that clause.\n"
             "Clause share = clause attention mass / total attention mass to AI and NAI combined.\n"
             "Both measures are averaged locally across heads/layers. Estimates are on different scales.",
             va="top", fontsize=10.25, linespacing=1.5)
    fig.text(.075, .315,
             "Preference LMM: one NAI - AI difference per stimulus; group effect tests H2. Both measures use\n"
             "the same candidate model and zero-variance reduction rule. Paired t: one contrast per item.\n"
             "All p-values are two-sided and unadjusted; these results are not independent replications.",
             va="top", fontsize=10, linespacing=1.45)
    fig.text(.075, .10, "Normalized shares sum to 1, so preference models avoid treating the paired shares as independent.\n"
             "See mixed_model_results.txt for initial models, removed variance components and final diagnostics.",
             va="top", fontsize=9.5, color="#526579", linespacing=1.4)
    pdf.savefig(fig)
    plt.close(fig)


def model_page(pdf, tests, variant, model, mode, scope):
    fig = plt.figure(figsize=(11.7, 8.3))
    fig.text(.075, .955, f"{variant}  |  {model}", fontsize=11, color="#60788c")
    has_particle = mode != "no_particle"
    early = mode == "early"
    fig.text(.075, .90, "H1 and H2 — " + ("at the particle" if has_particle else "at the post-slot word"),
             fontsize=20, fontweight="bold")
    fig.text(.075, .85, scope, fontsize=11, color="#526579")
    factor = "Particle" if has_particle else "Target Content"
    text = [
        f"H1: main effect of {factor} on attention entropy.",
        f"H2: {factor} × Discourse Region interaction on attention allocation.",
        "Both models: x/y order control; begin with uncorrelated by-item random slopes.",
        "Remove only boundary-zero variance terms; retain item intercept. See full reduction log.",
        "REML estimates; Satterthwaite df, equal-weight marginal means, two-sided contrasts.",
    ]
    text.append("Both effects averaged across target conditions (target included in the model)." if early
                else "Identical future-target prefixes pooled before fitting." if has_particle
                else "AI-target vs NAI-target; analogues of H1/H2, no particle manipulation.")
    fig.text(.075, .79, "\n".join(text), va="top", fontsize=11, linespacing=1.5)
    y = .53
    for row in tests.to_dict("records"):
        note = ("; diagnostics flagged" if row["singular"] or not row["converged"] or row["rank_deficient"] else "")
        fig.text(.075, y, f"{row['hypothesis']} ({row['status']}): {row['contrast']}",
                 fontsize=12, fontweight="bold")
        fig.text(.075, y-.035, format_test(row, row["hypothesis"], True), fontsize=10)
        fig.text(.075, y-.063, f"Expected sign: {row['predicted_direction']}{note}", fontsize=9.5)
        y -= .115
    fig.text(.075, .035, "Raw p-values; no correction across versions. See mixed_model_results.txt for model formulas and diagnostics.",
             fontsize=9, color="#526579")
    pdf.savefig(fig)
    plt.close(fig)


def analyze_version(summary, out, variant, model, rscript):
    stimuli = read_summary(summary)
    if set(stimuli.variant) != {variant}:
        raise ValueError(f"{summary}: folder and variant metadata disagree")
    stages, cells, has_particle, labels, diagnostics = stages_and_cells(stimuli)
    profiles = [stage_data(cells, labels, i) for i in range(len(stages))]
    scope = analysis_scope(variant, model)
    if not has_particle:
        scope = "Exploratory particle-free baseline (AI vs NAI target)"
    region = "particle" if has_particle else "post_particle"
    critical_stage = next(i for i, stage in enumerate(stages) if region in stage.regions)
    out.mkdir(parents=True, exist_ok=True)
    destination = out / "H1_H2_comparison_report.pdf"
    with tempfile.TemporaryDirectory(prefix=".analysis_", dir=out) as tmp:
        work = Path(tmp).resolve()
        tests, pref_tests, share_tests, mode = run_mixed_models(stimuli, work, rscript)
        for df, name in [(tests, "mixed_model_tests.csv"),
                         (pref_tests, "exploratory_mean_preference_tests.csv"),
                         (share_tests, "exploratory_share_model_tests.csv")]:
            df.insert(0, "analysis_scope", scope)
            df.insert(1, "tested_region", region)
            df.to_csv(work / name, index=False)
        h1 = tests.loc[tests.hypothesis == "H1"].iloc[0].to_dict()
        h2 = tests.loc[tests.hypothesis == "H2"].iloc[0].to_dict()
        h2_share = share_tests.loc[share_tests.hypothesis == "H2"].iloc[0].to_dict()
        comparison = comparison_table(tests, pref_tests, share_tests,
                                      profiles[critical_stage], scope, has_particle)
        comparison.insert(1, "tested_region", region)
        comparison.to_csv(work / "H2_comparison.csv", index=False)
        share_profiles = [dict(d, matrix=d["share_matrix"], relative=d["share_relative"],
                               h2diff=d["share_h2diff"]) for d in profiles]
        path = work / destination.name
        with PdfPages(path, metadata={"Title": f"H1/H2 mixed models: {variant} | {model}"}) as pdf:
            model_page(pdf, tests, variant, model, mode, scope)
            comparison_page(pdf, comparison, variant, model, has_particle)
            draw_profile(pdf, stages, profiles, labels, has_particle, h1, "H1", variant, model)
            draw_profile(pdf, stages, profiles, labels, has_particle, h2, "H2", variant, model)
            draw_profile(pdf, stages, share_profiles, labels, has_particle, h2_share,
                         "H2_share", variant, model)
            table_page(pdf, stages, profiles, labels, has_particle, h1, h2,
                       variant, model, cells.item.nunique(), diagnostics)
        path.replace(destination)
        for name in ("mixed_model_tests.csv", "mixed_model_results.txt",
                     "particle_model_data.csv", "allocation_model_data.csv", "R_output.txt",
                     "exploratory_share_model_tests.csv", "exploratory_mean_preference_tests.csv",
                     "H2_comparison.csv"):
            (work / name).replace(out / name)
    print(f"Saved {destination}", flush=True)
    print("  " + scope, flush=True)
    print("  Tested region: " + region, flush=True)
    print("  H1: " + format_test(h1, "H1", has_particle), flush=True)
    print("  H2: " + format_test(h2, "H2", has_particle), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path,
                        default=ROOT / "data/metrics/aber_doch_design_variants")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results/attention_analysis_H1_H2_revised")
    parser.add_argument("--variant", help="Exact design folder name; default: all")
    parser.add_argument("--model", help="Hugging Face model name or output folder; default: all")
    parser.add_argument("--rscript", default="Rscript", help="Path to Rscript executable")
    args = parser.parse_args()
    files = sorted(args.input_dir.glob("*/*/summary.csv"))
    if args.variant:
        files = [p for p in files if p.parent.parent.name == args.variant]
    if args.model:
        folder = args.model.replace("/", "--")
        files = [p for p in files if p.parent.name == folder]
    if not files:
        parser.error(f"No matching summary.csv under {args.input_dir}/<variant>/<model>/")
    if not args.variant:
        for model in sorted({p.parent.name for p in files}):
            missing = DESIGNS - {p.parent.parent.name for p in files if p.parent.name == model}
            if missing:
                print(f"WARNING: {model}: no summary.csv for {', '.join(sorted(missing))}")
    if not shutil.which(args.rscript):
        parser.error("Rscript not found. Install R and R packages lme4, lmerTest, emmeans.")
    for path in files:
        variant, model = path.parent.parent.name, path.parent.name
        analyze_version(path, args.output_dir / variant / model, variant, model, args.rscript)


if __name__ == "__main__":
    main()
