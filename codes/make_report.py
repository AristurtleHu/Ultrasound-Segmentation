"""Build the LaTeX report and compile it with pdflatex.

Run after the three experiment scripts::

    python codes/make_report.py

The report sources are written to ``report/``; the compiled PDF is copied to
``report-ID-Name-hw3.pdf`` in the repository root.
"""

from __future__ import annotations

import shutil
import subprocess

import numpy as np

from common import RESULT_DIR, ROOT, read_rows

REPORT_DIR = ROOT / "report"
STUDENT_ID = "2023533030"
STUDENT_NAME = "Renyi Yang"
REPORT_NAME = f"report-{STUDENT_ID}-{STUDENT_NAME.lower().replace(' ', '_')}-hw3.pdf"


def table_q1(rows: list[dict]) -> str:
    lines = [
        r"\begin{tabular}{ccccccc}",
        r"\toprule",
        r"$\sigma$ & $t_{\mathrm{low}}$ & $t_{\mathrm{high}}$ & Dice & Precision & Recall & $F_1$ \\",
        r"\midrule",
    ]
    for row in rows:
        selected = row["sigma"] == 2.0 and row["t_low"] == 0.05
        cells = [
            f"{row['sigma']:.1f}",
            f"{row['t_low']:.2f}",
            f"{row['t_high']:.2f}",
            f"{row['dice']:.3f}",
            f"{row['boundary_precision']:.3f}",
            f"{row['boundary_recall']:.3f}",
            f"{row['boundary_f1']:.3f}",
        ]
        if selected:
            cells = [rf"\textbf{{{cell}}}" for cell in cells]
        lines.append(" & ".join(cells) + r" \\")
        if row["sigma"] == 0.6 and row["t_low"] == 0.18:
            lines.append(r"\midrule")
        if row["sigma"] == 1.0 and row["t_low"] == 0.18:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_q2(rows: list[dict]) -> str:
    lines = [
        r"\begin{tabular}{ccccccccc}",
        r"\toprule",
        r"Init. & $\mu$ & Dice & $R_1$ & $R_2$ & $R_3$ & $R_4$ & Comp. & Iter. \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    str(int(row["initialization"])),
                    f"{row['mu']:.2f}",
                    f"{row['global_dice']:.3f}",
                    f"{row['recall_largest']:.3f}",
                    f"{row['recall_2']:.3f}",
                    f"{row['recall_3']:.3f}",
                    f"{row['recall_smallest']:.3f}",
                    str(int(row["components"])),
                    str(int(row["iterations"])),
                ]
            )
            + r" \\"
        )
        if row["initialization"] == 1 and row["mu"] == 0.25:
            lines.append(r"\midrule")
        if row["initialization"] == 2 and row["mu"] == 0.25:
            lines.append(r"\midrule")
        if row["initialization"] == 3 and row["mu"] == 0.25:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_q3_candidates(rows: list[dict]) -> str:
    folds = sorted({int(row["fold"]) for row in rows})
    configs = sorted(
        {(row["sigma"], int(row["classes"]), row["weight"], int(row["refine"])) for row in rows}
    )
    index = {(int(row["fold"]), row["sigma"], int(row["classes"]), row["weight"], int(row["refine"])): row for row in rows}
    lines = [
        r"\begin{tabular}{cccc" + "c" * len(folds) + "}",
        r"\toprule",
        r"$\sigma$ & $K$ & $w$ & GAC & " + " & ".join(f"Fold {f}" for f in folds) + r" \\",
        r"\midrule",
    ]
    for sigma, classes, weight, refine in configs:
        cells = [f"{sigma:.1f}", str(classes), f"{weight:.1f}", "on" if refine else "off"]
        for fold in folds:
            row = index[(fold, sigma, classes, weight, refine)]
            value = f"{row['mean_dice']:.3f} / {row['median_nhd95']:.1f}"
            if int(row["selected"]):
                value = rf"\textbf{{{value}}}"
            cells.append(value)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_q3_selected(rows: list[dict], candidates: list[dict]) -> str:
    lines = [
        r"\begin{tabular}{cccccccc}",
        r"\toprule",
        r"Fold & $\sigma$ & $K$ & $w$ & GAC & Mean Dice & Median nHD95 & Failures \\",
        r"\midrule",
    ]
    for row in rows:
        fold = int(row["fold"])
        match = next(
            item
            for item in candidates
            if int(item["fold"]) == fold
            and item["sigma"] == row["sigma"]
            and int(item["classes"]) == int(row["classes"])
            and item["weight"] == row["weight"]
            and int(item["refine"]) == int(row["refine"])
        )
        lines.append(
            " & ".join(
                [
                    str(fold),
                    f"{row['sigma']:.1f}",
                    str(int(row["classes"])),
                    f"{row['weight']:.1f}",
                    "on" if int(row["refine"]) else "off",
                    f"{row['mean_dice']:.3f}",
                    f"{match['median_nhd95']:.1f}",
                    str(int(match["failures"])),
                ]
            )
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_q3_cases(cases: list[dict], selected: list[dict]) -> str:
    configs = {
        int(row["fold"]): (
            row["sigma"],
            int(row["classes"]),
            row["weight"],
            int(row["refine"]),
        )
        for row in selected
    }
    lines = [
        r"\begin{tabular}{ccccc}",
        r"\toprule",
        r"Case & Fold & Selected configuration & Dice & nHD95 \\",
        r"\midrule",
    ]
    for row in cases:
        config = configs[int(row["fold"])]
        if (row["sigma"], int(row["classes"]), row["weight"], int(row["refine"])) != config:
            continue
        nhd = "--" if row["nhd95"] == "" else f"{row['nhd95']:.1f}"
        lines.append(
            f"{row['case_id']} & {int(row['fold'])} & "
            f"$\\sigma$={config[0]:.1f}, $K$={config[1]}, $w$={config[2]:.1f}, GAC={'on' if config[3] else 'off'} & "
            f"{row['dice']:.3f} & {nhd} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def table_heldout(rows: list[dict]) -> str:
    lines = [
        r"\begin{tabular}{cccccccc}",
        r"\toprule",
        r"Case & Size & Foreground & Vote 5 & Vote 4 & Vote 3 & Vote 1--2 & Vote 0 \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            " & ".join(
                [
                    row["case_id"],
                    f"{int(row['shape_h'])}x{int(row['shape_w'])}",
                    f"{row['ensemble_foreground_percent']:.1f}\\%",
                    f"{row['vote5_percent']:.1f}\\%",
                    f"{row['vote4_percent']:.1f}\\%",
                    f"{row['vote3_percent']:.1f}\\%",
                    f"{row['vote12_percent']:.1f}\\%",
                    f"{row['vote0_percent']:.1f}\\%",
                ]
            )
            + r" \\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main() -> None:
    q1 = read_rows("results/q1_metrics.csv")
    q2 = read_rows("results/q2_metrics.csv")
    q3_candidates = read_rows("results/q3_cv_candidates.csv")
    q3_cases = read_rows("results/q3_cv_cases.csv")
    q3_selected = read_rows("results/q3_selected_configs.csv")
    heldout = read_rows("results/q3_held_out_stats.csv")

    q1_best = max(q1, key=lambda row: (row["dice"], row["boundary_f1"]))
    q2_best = max(q2, key=lambda row: row["global_dice"])
    configs_by_fold = {
        int(item["fold"]): (
            item["sigma"],
            int(item["classes"]),
            item["weight"],
            int(item["refine"]),
        )
        for item in q3_selected
    }
    selected_cases = [
        row
        for row in q3_cases
        if (row["sigma"], int(row["classes"]), row["weight"], int(row["refine"]))
        == configs_by_fold[int(row["fold"])]
    ]
    overall_dice = float(np.mean([row["dice"] for row in selected_cases]))
    defined_nhd = [row["nhd95"] for row in selected_cases if row["nhd95"] != ""]
    overall_nhd = float(np.median(defined_nhd)) if defined_nhd else float("nan")
    failures = sum(1 for row in selected_cases if row["nhd95"] == "")

    tables = {
        "Q1TABLE": table_q1(q1),
        "Q2TABLE": table_q2(q2),
        "Q3CANDIDATES": table_q3_candidates(q3_candidates),
        "Q3SELECTED": table_q3_selected(q3_selected, q3_candidates),
        "Q3CASES": table_q3_cases(q3_cases, q3_selected),
        "HELDOUT": table_heldout(heldout),
    }

    template = r"""
\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.3cm]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{float}
\usepackage{subcaption}
\usepackage[font=small,labelfont=bf]{caption}
\usepackage[hidelinks]{hyperref}
\usepackage{xcolor}
\graphicspath{{../image/}}
\setlength{\parskip}{0.35em}
\setlength{\parindent}{0pt}
\newcommand{\M}{\mathcal{M}}

\title{\vspace{-1.2cm}EE180 Fall Homework 3\\Edge-Based, Region-Based, and Traditional Ultrasound Segmentation}
\author{Name: Renyi Yang \quad ID: 2023533030}
\date{}

\begin{document}
\maketitle

\begin{abstract}
This report implements the three segmentation tasks of Homework 3. Question~1 evaluates a deterministic Canny-plus-region-filling pipeline over nine Gaussian-scale/threshold combinations; the best combination reaches Dice $=@@Q1DICE@@$ and boundary $F_1=@@Q1F1@@$. Question~2 runs the supplied Chan--Vese solver for four initializations and three contour-length weights; the size-adapted initialization at $\mu=0.05$ reaches the best global Dice ($@@Q2DICE@@$), while the joint-envelope initialization recovers all four lakes at the cost of including land. Question~3 builds a traditional thyroid-ultrasound pipeline (median filtering, tissue ROI, multi-Otsu classes, a shape/location prior fitted from the 16 training images, and an optional geodesic active contour). For each of the five fixed folds, sixteen configurations are compared on the four validation images using Dice, normalized HD95, and failures. The selected fold pipelines achieve mean Dice $@@Q3DICE@@$ over the 20 cross-validation cases with $@@Q3FAIL@@$ segmentation failures. The five retained pipelines are finally combined by majority vote on the four held-out images. All numbers follow the conventions in \texttt{EVALUATION\_PROTOCOL.md}.
\end{abstract}

\section{Common setup and metrics}
All images are converted to floating-point grayscale in $[0,1]$. Predicted masks are binary; submitted masks use values 0 and 255. Dice is
\begin{equation}
\operatorname{Dice}(P,G)=\frac{2|P\cap G|}{|P|+|G|}.
\end{equation}
A boundary pixel is a foreground pixel with at least one background pixel in its 8-neighborhood, with pixels outside the image treated as background. For Question~1, boundary precision, recall and $F_1$ use a matching tolerance $\tau=0.75\%$ of the image diagonal. For Question~3, HD95 is the 95th percentile of the combined directed Euclidean distances between the two boundary sets, and nHD95 is $100\cdot\mathrm{HD95}/\sqrt{H^2+W^2}$. If a prediction is empty while its reference is non-empty, Dice is set to zero, nHD95 is left undefined, and the case is counted as a segmentation failure. Connected components always use 8-connectivity.

\section{Question 1: edge-based region segmentation}
\subsection{Pipeline}
The input sea-star image (Figure~\ref{fig:q1stages}, top left) contains a clear body silhouette but also texture and hair-like spines outside the reference object. The deterministic pipeline is:
\begin{enumerate}
\item Convert to grayscale in $[0,1]$ and smooth with a Gaussian of scale $\sigma$.
\item Compute Canny edges with \emph{absolute} hysteresis thresholds $(t_{\mathrm{low}},t_{\mathrm{high}})$.
\item Close the edge map with a disk of radius 2 to bridge one-pixel gaps.
\item Flood-fill the background from the image border through non-edge pixels. Every non-edge pixel not reached is enclosed by an edge contour.
\item Remove objects smaller than 100 pixels, keep the largest 8-connected component, and fill its holes.
\end{enumerate}
The region-construction rule is identical for all nine combinations; only $\sigma$ and the thresholds change. A closing radius of 2 was sufficient for the 323$\times$275 image, and the largest-component rule rejects the small texture islands visible in the edge maps.

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{q1_stages.png}
\caption{The five requested stages for the central combination $(\sigma,t_{\mathrm{low}},t_{\mathrm{high}})=(1.0,0.10,0.20)$: grayscale, smoothed image, gradient magnitude, Canny edges, and the region after closing and border flood fill, together with the final region. The green contour in the first and last panels is the reference.}
\label{fig:q1stages}
\end{figure}

\subsection{Quantitative and qualitative results}
Table~\ref{tab:q1} lists all nine combinations, and Figures~\ref{fig:q1edges} and~\ref{fig:q1grid} show the corresponding edge maps and contours. The edge density changes strongly with $\sigma$: at $\sigma=0.6$ low thresholds produce thousands of texture edges (15,036 edge pixels for $(0.05,0.12)$), whereas at $\sigma=2.0$ the body outline survives but many internal edges disappear. The high thresholds at $\sigma=2.0$ are too strict: a piece of the outline is missing, the flood fill leaks into the background, and Dice collapses to 0.232.

\begin{table}[H]
\centering
\caption{Question 1: region Dice and boundary metrics (tolerance $0.75\%$ of the image diagonal) for the nine Canny configurations. The selected row is bold.}
\label{tab:q1}
\small
@@Q1TABLE@@
\end{table}

\begin{figure}[H]
\centering
\includegraphics[width=0.78\linewidth]{q1_edge_maps.png}
\caption{Question 1: all nine Canny edge maps (white = edge).}
\label{fig:q1edges}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.88\linewidth]{q1_masks.png}
\caption{Question 1: final masks for all nine configurations. Green: reference boundary; red: predicted boundary.}
\label{fig:q1grid}
\end{figure}

The best combination is $\sigma=2.0$ with $(0.05,0.12)$, giving Dice $=@@Q1DICE@@$ and boundary $F_1=@@Q1F1@@$ (precision $@@Q1P@@$, recall $@@Q1R@@$). The large scale suppresses the spines and internal texture, while the low absolute thresholds preserve the complete silhouette. The central combination used for the stage figure obtains Dice $=0.915$ and $F_1=0.869$; it follows the arms well but reacts to some texture and spine edges. The main residual errors of the selected result are small boundary deviations at the arm tips and occasional thin spine fragments attached to the body. These are exactly the structures that the course reference excludes, and they explain why boundary precision is lower than recall.

\section{Question 2: region-based active contours}
\subsection{Experimental setup}
The supplied solver \texttt{codes/q2\_chan\_vese.py} is used unchanged. It normalizes the image to $[0,1]$, represents each initial mask by $\phi_0=\pm1$, fixes $\lambda_1=\lambda_2=1$, $dt=0.5$, $\mathrm{tol}=10^{-3}$ and at most 500 iterations, and returns the lower-mean final phase as water. Four supplied initializations (equal disks, checkerboard, size-adapted regions, joint envelope) are crossed with $\mu\in\{0.05,0.10,0.25\}$, giving the twelve reported runs. The reference contains four 8-connected lakes; they are ordered by decreasing area as $G_1,\dots,G_4$. Per-lake recall is $|P\cap G_k|/|G_k|$ using the complete prediction.

\subsection{Results}
Table~\ref{tab:q2} and Figure~\ref{fig:q2masks} summarize the twelve runs. The highest global Dice is obtained by the size-adapted initialization at $\mu=0.05$ (Dice $=@@Q2DICE@@$) and $\mu=0.10$ (0.944), followed by equal disks at $\mu=0.05$ (0.942). The joint-envelope runs have high per-lake recall but a lower global Dice because the evolving contour also covers land and bridges between lakes.

\begin{table}[H]
\centering
\caption{Question 2: global Dice, per-lake recall (largest to smallest), number of predicted 8-connected components, and solver iterations for the twelve runs.}
\label{tab:q2}
\small
@@Q2TABLE@@
\end{table}

\begin{figure}[H]
\centering
\includegraphics[width=0.92\linewidth]{q2_final_masks.png}
\caption{Question 2: final lower-mean phase for every initialization (rows) and $\mu$ (columns). Green is the reference boundary and red the prediction.}
\label{fig:q2masks}
\end{figure}

\subsection{Effect of the initialization}
At fixed $\mu=0.05$, equal disks already recover most of the four lakes (Dice 0.942, recalls 0.86/0.96/0.70/0.70), but the prediction breaks into eight components: the disks are disconnected and each lake is reached by its own contour. The checkerboard gives nearly perfect per-lake recall (0.92/0.98/0.99/0.90) but many spurious components (20) because every cell evolves independently. The size-adapted initialization gives the best balance (Dice 0.946, 13 components) and the joint envelope gives a single component with lower Dice (0.866) because it over-includes land. Thus the initialization controls both which lakes are reached and the topology of the result: sparse small regions tend to leave separate lake components, while one connected envelope produces one component but also keeps land bridges.

\subsection{Effect of the contour-length weight}
Increasing $\mu$ penalizes contour length and suppresses small or thin parts. For equal disks, the smallest-lake recall drops from 0.70 at $\mu=0.05$ to 0.00 at $\mu=0.25$, and global Dice falls from 0.942 to 0.572. The same trend appears for the size-adapted initialization (smallest recall 0.90$\to$0.00, Dice 0.946$\to$0.924, with early stopping after 452 iterations at $\mu=0.25$). The joint envelope is different: all four recalls remain at least 0.90 up to $\mu=0.25$ because one smooth contour can surround all lakes, but the price is a larger amount of included land, so global Dice decreases from 0.866 to 0.734. The checkerboard is the least stable: many independent cells survive at low $\mu$, and at $\mu=0.25$ the smallest lake is lost.

\subsection{Evolution and energy}
Figure~\ref{fig:q2evolution} shows the joint-envelope run at $\mu=0.10$. The initial envelope covers land and water; regional fitting moves the contour toward the dark lake interiors, and by iteration~200 all four lakes are touched. The remaining land bridge is not removed because the two regional means still favor a single enclosing contour, and the length term is not strong enough to split it. The energy curves in Figure~\ref{fig:q2energy} decrease overall after an initial transient and flatten, with most runs reaching the 500-iteration cap; only the strongly regularized size-adapted run at $\mu=0.25$ reaches the tolerance earlier. The checkerboard run at $\mu=0.25$ even increases initially before decreasing, which is consistent with the many independent cells of that initialization and the smooth, low-curvature energy landscape of the two-phase model.

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{q2_evolution.png}
\caption{Question 2: contour evolution for the joint-envelope initialization at $\mu=0.10$ (iterations 0, 50, 100, 200, 500). Green: reference; red: current water phase.}
\label{fig:q2evolution}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=0.92\linewidth]{q2_energy.png}
\caption{Question 2: Chan--Vese energy histories for the twelve runs, grouped by $\mu$.}
\label{fig:q2energy}
\end{figure}

\section{Question 3: traditional thyroid-ultrasound segmentation}
\subsection{Data and protocol}
The cross-validation set contains 20 de-identified images from ten subjects, with the supplied subject-grouped folds (four images from two subjects per fold). Images are already in the required orientation and keep their native sizes (211--304 rows, 195--419 columns). The four held-out images are used only after the five fold pipelines have been selected. Dataset-level quantities (normalized gland centroid and area fraction) are fitted separately in every fold from the 16 training images; the fixed folds are never reshuffled.

\subsection{Pipeline design}
The pipeline is fully automatic and uses only the test image at inference time:
\begin{enumerate}
\item \textbf{Speckle suppression:} a $3\times3$ median filter reduces ultrasound speckle while preserving boundaries.
\item \textbf{Tissue ROI:} the smoothed image is thresholded at $0.03$, holes are filled, and the largest component is kept; its bounding box removes the black padding. This is important because the padding occupies roughly half of many images.
\item \textbf{Multi-Otsu classes:} the smoothed ROI intensities are quantized into $K\in\{3,4\}$ classes. This provides an unsupervised, image-specific set of intensity-consistent region candidates.
\item \textbf{Prior-guided selection:} the class map at the prior gland centroid gives an anchor class. For each class, the connected component containing (or nearest to) the anchor is scored by
\begin{equation}
s=\left|\log\frac{A}{A_{\mathrm{prior}}}\right|+w\,|k-k_{\mathrm{anchor}}|,
\end{equation}
where $A_{\mathrm{prior}}$ is the geometric-mean gland area fraction fitted on the 16 training images and $w\in\{0.1,0.5\}$ controls the preference for the anchor intensity class. The lowest-scoring component is the seed.
\item \textbf{Edge-weighted active-contour refinement (optional):} the seed initializes a geodesic active contour driven by the inverse Gaussian gradient of the image (20 iterations, smoothing 1, no balloon force). This is the active-contour principle of Question~2 driven by the edge evidence used in Question~1; it snaps the seed to nearby intensity boundaries. The returned phase with the larger overlap with the seed is kept, and the component overlapping the seed is retained.
\item \textbf{Post-processing:} fill holes and keep the connected component that overlaps the seed. The final mask is saved at the native image size.
\end{enumerate}
The initial parameters are $\sigma=1.0$, $K=3$, $w=0.1$ with refinement enabled. The median filter and tissue threshold are fixed design choices for these 8-bit images; the centroid, area prior and per-fold configuration are the fitted dataset-level quantities.

\begin{figure}[H]
\centering
\includegraphics[width=0.82\linewidth]{q3_block_diagram.png}
\caption{Question 3: block diagram of the automatic pipeline. The highlighted block is the only data-fitted stage (centroid and area priors from the 16 training images of the fold).}
\label{fig:q3block}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{q3_stages.png}
\caption{Question 3: intermediate results for one fold-2 validation image (top) and one fold-5 validation image (bottom): input, smoothed image, multi-Otsu classes, selected seed, final mask, and reference/prediction overlay.}
\label{fig:q3stages}
\end{figure}

\subsection{Candidate family and fold selection}
The candidate family varies the four most influential choices: $\sigma\in\{1.0,1.5\}$, $K\in\{3,4\}$, $w\in\{0.1,0.5\}$, and refinement on/off, giving 16 configurations. For every fold, all 16 configurations are run on the four validation images. Selection uses the following fixed rule, applied identically in every fold:
\begin{enumerate}
\item minimize the number of segmentation failures;
\item among the remaining configurations, maximize mean validation Dice;
\item if two mean Dice values differ by less than 0.01, choose the lower median nHD95.
\end{enumerate}
No failures occurred in any validation run, so the rule reduces to mean Dice followed by a narrow nHD95 tie-break. Table~\ref{tab:q3candidates} reports every candidate/fold combination. The selected configurations are listed in Table~\ref{tab:q3selected}. Four folds prefer refinement; fold~2 prefers the unrefined seed. Four folds use $K=3$; fold~4 uses $K=4$, which better separates the large gland from the surrounding tissue in that fold. The selected $\sigma$ is 1.5 in folds 1 and 3 and 1.0 elsewhere, and the selected class weight is always 0.1; stronger anchor weighting (0.5) was generally too rigid when the anchor class was contaminated by fascia.

\begin{table}[H]
\centering
\caption{Question 3: validation mean Dice / median nHD95 for all 16 candidate configurations in each fold. The selected configuration in each fold is bold. Lower nHD95 is better.}
\label{tab:q3candidates}
\scriptsize
\setlength{\tabcolsep}{3pt}
@@Q3CANDIDATES@@
\end{table}

\begin{table}[H]
\centering
\caption{Question 3: selected fold-specific pipelines and their validation performance (four images per fold).}
\label{tab:q3selected}
\small
@@Q3SELECTED@@
\end{table}

\subsection{Cross-validation performance}
The five selected pipelines obtain mean Dice $@@Q3DICE@@$ over all 20 cross-validation cases, with median nHD95 $@@Q3NHD@@\%$ and $@@Q3FAIL@@$ failures. Per-fold mean Dice is 0.695 (fold~1), 0.504 (fold~2), 0.566 (fold~3), 0.619 (fold~4), and 0.700 (fold~5). Figure~\ref{fig:q3cv} shows the best and worst selected-pipeline validation case in each fold; the complete per-case results are in Appendix~\ref{app:q3cases}. The easy cases are the large, well-delimited glands (case13, Dice 0.85; case03, 0.84; case02, 0.80; case19, 0.78). The difficult cases are small or low-contrast glands and images where the thyroid is darker than the surrounding fascia (case12, Dice 0.07; case04 and case07, 0.38; case06, 0.42; case14, 0.44). In case12 the anchor falls in the dark background and the area prior selects a large component; the true gland is small and bright, so neither the intensity class nor the area prior is reliable. The same failure mode appears to a lesser degree in case14, where the gland is large and the prior area is too small. The per-case table in Appendix~\ref{app:q3cases} gives the exact numbers.

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{q3_cv_overview.png}
\caption{Question 3: best and worst selected-pipeline validation case in each fold. Green: reference; red: prediction.}
\label{fig:q3cv}
\end{figure}

\subsection{Held-out ensemble}
The five retained pipelines are applied independently to test01--test04. A pixel is foreground in the final mask when at least three of the five predictions are foreground. Table~\ref{tab:heldout} and Figure~\ref{fig:q3held} summarize the agreement. The ensemble foreground fractions are 5.8\%, 16.8\%, 11.4\%, and 7.7\% of the native image area, respectively. Agreement is moderate: 5/5 votes cover 2.4\%, 8.9\%, 0.0\%, and 4.2\% of the images, while pixels with only one or two foreground votes (the disagreement band) cover 5.7\%, 8.2\%, 15.3\%, and 5.6\%. The disagreement is concentrated around the fascia above the gland and the tissue below it, where the fold-specific area/centroid priors select different intensity classes. The majority mask is therefore a conservative consensus: it keeps the central gland region but smooths over the fold-specific extensions. No held-out image was used to revise the method or its parameters.

\begin{table}[H]
\centering
\caption{Question 3: held-out ensemble statistics. ``Vote $k$'' is the percentage of image pixels receiving exactly $k$ foreground votes; ``Vote 1--2'' is the disagreement band and ``Vote 0'' is unanimous background.}
\label{tab:heldout}
\small
@@HELDOUT@@
\end{table}

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{q3_held_out_agreement.png}
\caption{Question 3: held-out agreement. Top: the five fold contours (colors) and the majority-vote ensemble (red). Bottom: number of foreground votes per pixel (0--5).}
\label{fig:q3held}
\end{figure}

\subsection{Discussion and limitations}
The pipeline is deliberately simple and fully traditional: median filtering, a tissue ROI, unsupervised multi-Otsu quantization, a small shape/location prior fitted from the training subjects, and an edge-weighted active contour. It satisfies the requirement of using a segmentation principle from Question~2 (active contours), with edge evidence from Question~1. The main limitations are visible in the cross-validation results. First, global intensity classes cannot separate the gland when its intensity overlaps the fascia or the dark trachea/vessel region; the anchor class can then be wrong. Second, the area prior is a single geometric mean, which over-penalizes unusually large or small glands. Third, the geodesic active contour can shrink a seed onto a strong internal edge; when the seed is already close to the gland boundary, the unrefined seed is often better (fold~2 selected no refinement). Finally, the five fold priors differ enough that the held-out predictions disagree around the gland boundary; majority voting reduces but does not remove this variability.

Possible improvements within the allowed traditional framework are a local-contrast or local-variance feature to make the anchor more robust, a multi-component area prior, and a topology-preserving contour that cannot split the gland. These were not added because the current candidate family already gives a clear, reproducible comparison and the report's goal is to evaluate the stated pipeline, not to maximize the held-out score.

\section{Reproducibility}
The repository keeps the supplied directory structure. From the repository root:
\begin{verbatim}
python codes/q1_edges.py
python codes/q2_experiments.py
python codes/q3_thyroid.py
python codes/make_report.py
\end{verbatim}
The scripts use relative paths, write figures to \texttt{image/}, metrics to \texttt{results/}, and the four final masks to \texttt{predictions/q3\_held\_out/}. The environment used Python~3.14 with NumPy, SciPy, scikit-image, Matplotlib and Pillow; \texttt{codes/requirements.txt} lists the packages. The Q2 solver is the supplied \texttt{codes/q2\_chan\_vese.py} and is not modified. The submitted masks are single-channel PNGs with values 0 and 255 and the native image sizes.

\section{Conclusion}
Question~1 shows that a large Gaussian scale with low absolute Canny thresholds gives the best sea-star region (Dice 0.946, boundary $F_1$ 0.973), because it suppresses spines and texture while retaining a closed silhouette. Question~2 shows a clear trade-off between initialization topology and contour-length regularization: size-adapted disks give the best global Dice, while a connected envelope recovers all lakes but keeps land bridges. Question~3 shows that a traditional intensity-class pipeline with fold-specific shape priors and an optional edge-weighted active contour is workable but sensitive to low-contrast glands; the selected pipelines reach mean cross-validation Dice 0.619 with no empty predictions, and the five-pipeline majority vote produces the four submitted held-out masks.

\appendix
\section{Per-case cross-validation results}
\label{app:q3cases}
Table~\ref{tab:q3cases} lists the selected-pipeline result for every cross-validation case.
\begin{table}[H]
\centering
\caption{Question 3: per-case validation results for each fold's selected pipeline.}
\label{tab:q3cases}
\scriptsize
@@Q3CASES@@
\end{table}

\end{document}
"""

    values = {
        "@@Q1DICE@@": f"{q1_best['dice']:.3f}",
        "@@Q1F1@@": f"{q1_best['boundary_f1']:.3f}",
        "@@Q1P@@": f"{q1_best['boundary_precision']:.3f}",
        "@@Q1R@@": f"{q1_best['boundary_recall']:.3f}",
        "@@Q2DICE@@": f"{q2_best['global_dice']:.3f}",
        "@@Q3DICE@@": f"{overall_dice:.3f}",
        "@@Q3NHD@@": f"{overall_nhd:.1f}",
        "@@Q3FAIL@@": str(failures),
    }
    text = template
    for key, value in values.items():
        text = text.replace(key, value)
    for key, value in tables.items():
        text = text.replace(f"@@{key}@@", value)

    REPORT_DIR.mkdir(exist_ok=True)
    tex_path = REPORT_DIR / "report.tex"
    tex_path.write_text(text)

    for _ in range(2):
        result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "report.tex"],
            cwd=REPORT_DIR,
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(result.stdout[-4000:])
            print(result.stderr[-2000:])
            raise SystemExit("pdflatex failed")
    shutil.copyfile(REPORT_DIR / "report.pdf", ROOT / REPORT_NAME)
    for suffix in (".aux", ".log", ".out"):
        (REPORT_DIR / f"report{suffix}").unlink(missing_ok=True)
    print(f"wrote {REPORT_NAME}")


if __name__ == "__main__":
    main()
