"""Project_Report.pdf for ML Project 4 (group_21), with one chart (public vs private score per submission)."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, Paragraph,  # noqa: E402
                                SimpleDocTemplate, Spacer, Table, TableStyle)

out_pdf, out_png = sys.argv[1], sys.argv[2]

# ---------------------------------------------------------------- chart: public vs private per submission
subs = [("v01", .84247, .80575), ("v02", .84774, .79904), ("v03", .84774, .80977), ("v04", .84317, .81559),
        ("v05", .84423, .81618), ("v06", .84388, .82319), ("v07", .84915, .80724), ("v08", .85689, .82006),
        ("v10", .87025, .82826), ("v11", .86954, .84570), ("v12", .86814, .84227), ("v13", .87236, .84436),
        ("v14", .86603, .84868), ("v15", .87376, .84734), ("v16", .87728, .84958), ("v17", .87728, .85196)]
fig, ax = plt.subplots(figsize=(7.2, 2.5), dpi=200)
x = range(len(subs))
ax.plot(x, [s[1] for s in subs], marker="o", ms=3.5, lw=1.6, color="#2f6fdf", label="public leaderboard")
ax.plot(x, [s[2] for s in subs], marker="s", ms=3.5, lw=1.6, color="#d9822b", label="private leaderboard")
ax.set_xticks(list(x), [s[0] for s in subs], fontsize=7)
ax.tick_params(axis="y", labelsize=7)
ax.set_ylabel("MAP@3", fontsize=8)
ax.grid(axis="y", lw=0.4, alpha=0.5)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.axvspan(-0.5, 7.5, color="#888888", alpha=0.07, lw=0)
ax.axvspan(7.5, 13.5, color="#2f6fdf", alpha=0.05, lw=0)
ax.text(3.5, 0.873, "team blends + graph (Aruhi)", ha="center", fontsize=6.5, color="#555555")
ax.text(10.5, 0.879, "multi-view propagation + blends", ha="center", fontsize=6.5, color="#555555")
ax.text(14.6, 0.879, "seed bags, final", ha="center", fontsize=6.5, color="#555555")
ax.set_ylim(0.79, 0.885)
ax.legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout()
fig.savefig(out_png)

# ---------------------------------------------------------------- document
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Title"], fontSize=17, leading=21, spaceAfter=4)
SUB = ParagraphStyle("SUB", parent=ss["Normal"], fontSize=9.5, leading=12.5, alignment=1, textColor=colors.HexColor("#333333"))
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, leading=15, spaceBefore=9, spaceAfter=3,
                    textColor=colors.HexColor("#1b3a6b"))
P = ParagraphStyle("P", parent=ss["Normal"], fontSize=9, leading=12, spaceAfter=3)
SM = ParagraphStyle("SM", parent=P, fontSize=8, leading=10)
TC = ParagraphStyle("TC", parent=P, fontSize=7.8, leading=9.6, spaceAfter=0)
TH = ParagraphStyle("TH", parent=TC, fontName="Helvetica-Bold")


def table(rows, widths, bold_last=False):
    data = [[Paragraph(c, TH) for c in rows[0]]] + [[Paragraph(c, TC) for c in r] for r in rows[1:]]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c2d0")),
          ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
          ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3),
          ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]
    if bold_last:
        st.append(("BACKGROUND", (0, len(data) - 1), (-1, len(data) - 1), colors.HexColor("#fff4d6")))
    t.setStyle(TableStyle(st))
    return t


def bullets(items):
    return ListFlowable([ListItem(Paragraph(i, P), leftIndent=10) for i in items], bulletType="bullet",
                        start="•", leftIndent=10, bulletFontSize=8)


story = [
    Paragraph("ML Project 4: <i>Listening Past the Noise</i> - Project Report", H1),
    Paragraph("Team <b>group_21</b>: Aruhi Sharma (group representative), Prajeet Kumar, "
              "Medhansh Milind Singh (2024345). Submitted by Medhansh Milind Singh.", SUB),
    Spacer(1, 6),
    table([["Final result", "Value"],
           ["Final Kaggle submission", "<b>sub-v17</b> (<font face='Courier'>Inference_Test.csv</font>), "
            "produced by <font face='Courier'>Final_Code.ipynb</font>"],
           ["sub-v17 score", "public MAP@3 <b>0.87728</b>, private MAP@3 <b>0.85196</b> (our best private score)"],
           ["Kaggle final leaderboard", "<b>4th of 6</b> teams (0.84958, the best private score among the 3 "
            "submissions selected for the leaderboard; 1st: 0.88789)"],
           ["Code", "github.com/aruhis10/ml-project-p4, branch medhansh/noisy-label-pipeline, tag "
            "sub-v17-2026-11-27"]], [4.2, 13.2]),

    Paragraph("1. Task, data and constraints", H2),
    Paragraph("Each audio clip belongs to one of 41 sound categories (C01-C41); predictions are scored by MAP@3. "
              "There are 5,604 training clips and 1,592 test clips (mono, 22.05 kHz, 0.4-31 s). Only <b>620 "
              "training labels (11%) are verified</b>. The other 4,984 are unverified, and our EM estimate puts "
              "their noise at about 40% (EDA: about 50%), with label precision ranging from 0.13 to 0.97 by "
              "class. Test labels are clean. The course allows only classical models and libraries (numpy, "
              "pandas, scipy, scikit-learn, LightGBM/XGBoost/CatBoost, librosa, soundfile), with no external "
              "data and no pretrained models.", P),
    Paragraph("<b>Validation.</b> 5-fold cross-validation on the 620 verified clips (unverified clips always in "
              "training), class-balanced MAP@3. Verified clips over-represent 7 small classes, and the test set "
              "looks class-balanced. Blend selection was scored nested, and model comparisons used fixed folds "
              "with paired bootstraps.", P),

    Paragraph("2. Approach and models we experimented with", H2),
    table([["Stage (who)", "Models / ideas", "Offline", "Public", "Private"],
           ["Baseline (Aruhi)", "Logistic regression on 590 clip statistics, unverified weight 0.3", "0.73 CV",
            "-", "-"],
           ["Arena agents and blends v01-v06 (Aruhi)",
            "Agents A-W: frame statistics, LDA-kNN + LogReg (D), bag-of-audio-words + Fisher vectors (B), "
            "spectro-temporal features (F), trimmed and PCEN audio, stacking, blends",
            "0.80-0.83 plain", "0.842-0.848", "0.799-0.823"],
           ["Graph label propagation v07-v09 (Aruhi)",
            "Transductive kNN graph over train + test in an LDA space, reliability-weighted noisy seeds, "
            "LogReg prior, 1-3 feature views", "0.856", "0.849-0.857", "0.807-0.820"],
           ["Multi-view LDA label propagation v10-v14 (Medhansh)",
            "One weighted LDA per feature view (our clip features + bag-of-frames, Fisher vectors, team "
            "statistics, team frame blocks), cosine kNN graph, label spreading; class-precision seed weights "
            "(EM), decoupled LDA, trimmed-audio views, self-training, 10-fold models",
            "0.873-0.889", "0.866-0.870", "0.828-0.849"],
           ["Blending and seed bags v13, v15, v16 (Prajeet)",
            "Nested greedy blend of 14 models; v4ust averaged over 5 / 9 feature seeds + the v09 graph "
            "(fixed 0.6 / 0.4)", "0.880-0.889", "0.872-0.877", "0.844-0.850"],
           ["Final notebooks v17 (Medhansh)",
            "pk09a recipe rebuilt from raw audio: training notebook saves the artifacts; the inference notebook "
            "uses the same feature code (24 min + 9 min on 18 CPUs)", "0.888", "<b>0.87728</b>",
            "<b>0.85196</b>"]],
          [3.3, 8.2, 1.9, 1.9, 1.9], bold_last=True),
    Spacer(1, 4),
    Image(out_png, width=17.4 * cm, height=6.0 * cm),
    Paragraph("Public and private MAP@3 of all 16 Kaggle submissions in order. v13 and v15 are Prajeet's "
              "pk07 and pk08g.", SM),

    Paragraph("3. Final model", H2),
    bullets([
        "<b>Features</b> (all computed by the same functions for training and test clips): 1,012 clip "
        "statistics (MFCC, log-mel, spectral, chroma, modulation, temporal) + 96 bag-of-frames; Fisher "
        "vectors (2,560, GMM-32 over MFCC+delta frames); the team's agent-F blocks (1,206); the team's clean "
        "statistics (1,098); agent-F blocks on silence-trimmed audio.",
        "<b>v4ust (weight 0.6)</b>: four-view weighted LDA, cosine kNN graph over training + test clips, "
        "label spreading. Verified clips are full-weight seeds and unverified clips are weighted by the EM "
        "estimate of their class's label precision, with self-training on confident predictions. It is "
        "averaged over 9 feature seeds (re-fitted codebooks and GMMs) x 5 cross-validation fold models.",
        "<b>v09 graph (weight 0.4)</b>: three views (team F, clean statistics, trimmed F), one LDA kNN graph "
        "per view, averaged, with reliability-weighted noisy seeds and a LogReg prior.",
        "<b>Post-processing</b>: uniform test prior, Sinkhorn class balancing at strength 0.5, a 0.05 rank "
        "anchor toward submission v10, then the top-3 labels."]),

    Paragraph("4. What improved the score, and what did not", H2),
    table([["Helped (offline class-balanced MAP@3 unless noted)", "Did not help"],
           ["Loudness-normalised frame statistics (+0.03); very low weight on unverified rows for LogReg "
            "(+0.02-0.04); LDA-projected cosine kNN (+0.015-0.02); spectro-temporal features (+0.012-0.018)",
            "Model-driven label cleaning or relabelling (-0.03 to -0.15), EM noise models, confident-learning "
            "reweighting"],
           ["Multi-view propagation with one LDA per feature view (two views 0.842 -> four views 0.873); "
            "class-precision seed weights and decoupled LDA (+0.005); trimmed-audio views and self-training "
            "(to 0.882)",
            "Large GBDTs and RBF-SVM (slow, below LogReg), stacking, CQT/pitch view, recording-chain "
            "fingerprints, eigenvalue-weighted LDA"],
           ["Transductive graph propagation over train + test; uniform test prior (+0.011) and partial "
            "Sinkhorn balancing (+0.007)",
            "Greedy blends over bigger pools (in-sample gains, nested losses); adding LogReg / LDA-kNN to the "
            "final mix"],
           ["Averaging over feature seeds (v4ust 0.877 -> 0.889 offline; public +0.0035; best private score)",
            "Spherical k-means patch features (helped single models, not the mix); full balancing; more than "
            "9 seeds"]], [8.7, 8.7]),

    Paragraph("5. Analysis", H2),
    bullets([
        "<b>The public leaderboard was misleading; cross-validation was the better guide.</b> v11, v12 and "
        "v14 improved offline but dropped on the public leaderboard (0.870 -> 0.866). On the private "
        "leaderboard (the rest of the test set) they improved as cross-validation predicted (0.828 -> "
        "0.849). Every team lost 0.02-0.05 from public to private.",
        "<b>Variance reduction mattered most at the end.</b> Bagging over the random frame encoders gave the "
        "only consistent late gains, and the final notebook output (v17) scored the best private result of "
        "all 16 submissions.",
        "<b>Errors.</b> The weakest classes were C34, C26, C39, C04 and C08 (class MAP@3 0.48-0.63). The "
        "main confusions were C05->C11, C26->C19, C37->C17, C38->C20 and C08->C16. Clip duration was not a "
        "bottleneck.",
        "<b>Limitations.</b> The model is transductive, so the graph is rebuilt for each test set. It relies "
        "on several hand-crafted feature views and costs about 9 minutes of inference. Offline estimates "
        "carry about ±0.005 noise from 620 verified clips. The gap to the winner (0.888 private) suggests "
        "better representations, not better noise handling, are the remaining lever."]),

    KeepTogether([
        Paragraph("6. Individual contributions", H2),
        table([["Member", "Contributions (see the git history and tags in the repository)"],
               ["Aruhi Sharma", "Competition setup and EDA; the agent arena (features A-W, holdout referee); "
                "blends v01-v06; the clean-feature pipeline; transductive graph propagation v07-v09; the "
                "repository and submission log"],
               ["Prajeet Kumar", "Validated rebuild of the graph; nested greedy member blends (pk03, pk04, "
                "pk07); pair specialists; feature-seed bags with the graph (pk08g, pk09a)"],
               ["Medhansh Milind Singh", "Independent multi-view LDA label-propagation pipeline (EM "
                "class-precision weights, decoupled LDA, trimmed-audio views, self-training); submissions "
                "v10-v12, v14, v16, v17; experiment rounds 3-7; the final training and inference notebooks "
                "and the Kaggle notebooks"]], [3.6, 13.8])]),
]


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(1.6 * cm, 1.0 * cm, "ML Project 4 - group_21 - Project Report")
    canvas.drawRightString(A4[0] - 1.6 * cm, 1.0 * cm, f"Page {doc.page}")
    canvas.restoreState()


doc = SimpleDocTemplate(out_pdf, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.4 * cm,
                        bottomMargin=1.6 * cm, title="ML Project 4 - group_21 - Project Report",
                        author="Medhansh Milind Singh")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", out_pdf)
