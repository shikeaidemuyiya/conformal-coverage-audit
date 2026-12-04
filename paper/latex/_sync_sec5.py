"""把 manuscript.md 的新 §5 同步成 LaTeX，并拼接进 main.tex（一次性脚本）。"""
from __future__ import annotations

import io
import os

import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.abspath(os.path.join(BASE, "..", "..", "audit-v4", "results"))
ORDER = [("ETTH1", "dlinear"), ("ETTH1", "patchtst"), ("ETTH1", "itransformer"),
         ("ETTH2", "dlinear"), ("ETTH2", "patchtst"), ("ETTH2", "itransformer"),
         ("ETTM1", "dlinear"), ("ETTM1", "patchtst"), ("ETTM1", "itransformer"),
         ("ETTM2", "dlinear"), ("ETTM2", "patchtst"), ("ETTM2", "itransformer"),
         ("ELECTRICITY", "dlinear"), ("ELECTRICITY", "itransformer"),
         ("TRAFFIC", "dlinear"), ("TRAFFIC", "itransformer")]
NAME = {"ETTH1": "ETTh1", "ETTH2": "ETTh2", "ETTM1": "ETTm1", "ETTM2": "ETTm2",
        "ELECTRICITY": "Electricity", "TRAFFIC": "Traffic"}
BB = {"dlinear": "DLinear", "patchtst": "PatchTST", "itransformer": "iTransformer"}


def cell(df, ds, bb, meth, gamma=None):
    q = df[(df.dataset == ds) & (df.backbone == bb) & (df.method == meth)]
    if gamma is not None:
        q = q[q.gamma == gamma]
    if q.empty:
        return "--"
    r = q.iloc[0]
    return f"{r.marg:.3f} / {r.L3:.3f} / {r.L4big:.3f}"


def table3() -> str:
    df = pd.read_csv(os.path.join(RES, "grid_summary_95.csv"), encoding="utf-8-sig")
    rows = []
    for ds, bb in ORDER:
        rows.append(" & ".join([
            f"{NAME[ds]} / {BB[bb]}",
            cell(df, ds, bb, "static"),
            cell(df, ds, bb, "aci", 0.01),
            cell(df, ds, bb, "qt", 0.05),
            cell(df, ds, bb, "pi", 0.05)]) + r" \\")
    body = "\n".join(rows)
    return r"""\begin{table}[t]
\caption{Correction~$\times$~layer at 95\% nominal, all 16 combinations. Each cell is \textbf{marginal gap (L0) / worst-cell gap (L3) / worst-group gap (L4big)}, all $|\mathrm{coverage}-0.95|$ on the test segment. ACI at its primary $\gamma=0.01$; QT and PI at the middle of the swept gain grid, $g=0.05$. The full gain grid ($g\in\{0.01,0.05,0.2\}$) and the 80\%/90\% levels are in the released ladders. All five methods share one fitted backbone per combination.}\label{tab:corr}
\tiny
\setlength{\tabcolsep}{2pt}
\begin{tabular}{lcccc}
\toprule
Combination & Static & ACI ($\gamma{=}0.01$) & QT ($g{=}0.05$) & PI ($g{=}0.05$) \\
\midrule
""" + body + r"""
\bottomrule
\end{tabular}
\end{table}"""


SEC5 = r"""\section{Corrections~$\times$~failure types: what each repair can see}\label{sec:corrections}

\subsection{Three online controllers on one backbone: the level is reachable}\label{sec:online}\label{sec:aci}

All three online rules see exactly one signal --- the realised coverage error $\mathrm{err}_t$ of the previous window --- and all three are post-hoc on the \emph{same} fitted backbone, so a difference between them is a difference in how the gain is parametrised, never in what they are allowed to see. Table~\ref{tab:corr} reports, for all 16 combinations, the marginal gap (L0), the cell-level gap (L3, the worst $(c,h)$ cell) and the finest-layer gap (L4big, the worst $(c,h,\text{band})$ group), for static split conformal \cite{vovk2005}, ACI \cite{gibbs2021} ($\gamma=0.01$), QT \cite{pid2023} ($g=0.05$) and PI \cite{pid2023} ($g=0.05$).

""" + "{TABLE3}" + r"""

Two things happen, and they happen to all three online rules:

\begin{itemize}
\item \textbf{The marginal layer closes --- and only QT and PI close it cleanly.} Coverages of $0.911$--$0.972$ across the twelve ETT combinations come out at $0.947$--$0.953$ (QT) and $0.947$--$0.951$ (PI), i.e.\ within $0.3$ points of nominal everywhere. ACI lands in $0.913$--$0.940$: it repairs the under-covering series (ETTh2 $0.911\to0.940$) but \textbf{overshoots the conservative ones} (ETTh1 $0.968\to0.937$; ETTm1 $0.965$--$0.972\to0.913$--$0.919$), turning a conservative marginal into an under-covering one by 3--6 points. Section~\ref{sec:acimech} shows this is not a tuning artefact.
\item \textbf{The cell level closes only if the gain is cell-relative.} QT and PI drive the worst $(c,h)$ cell to within $0.2$--$0.9$ points of nominal on every ETT combination (L3 $0.0016$--$0.0091$) and the \emph{spread} of cell coverages to a standard deviation of $0.0005$--$0.0040$ --- nine to seventy-seven times tighter than static's own $0.022$--$0.045$ (\texttt{cell\_convergence.csv}). ACI does not: on ETTh1 its L3 \emph{rises} from $0.050$ to $0.149$ and its cell-coverage s.d.\ from $0.034$ to $0.046$; on ETTm2 it improves to $0.050$/$0.012$. The difference is not which layer the rule sees --- all three see the cell --- it is whether the gain means the same thing in every cell.
\end{itemize}

So ``the worst cell does not move under correction'' is not a property of online conformal inference. With a cell-relative gain the worst \emph{cell} moves to nominal on every combination we ran, including the high-dimensional ones (Electricity/DLinear L3 $0.4925\to0.0217$) --- with three informative exceptions that bound the claim: Traffic/DLinear (L3 $0.752\to0.061$ at $g=0.05$, $0.019$ at $g=0.20$), Traffic/iTransformer ($0.418\to0.052$/$0.037$) and Electricity/iTransformer ($0.775\to0.150$/$0.124$). These are five- to forty-fold improvements that are not convergence, and they share a property: a cell population heterogeneous enough --- 862 channels~$\times$~96 horizons, or 321 channels under a multivariate backbone --- that a single gain cannot equalise it. A cell-relative gain is necessary and not sufficient, and this is where the limit of the whole family is visible. Section~\ref{sec:depth} shows that a fast enough gain moves the two layers below it as well. What does not move is the single interval a deployment ships, and Section~\ref{sec:depth} measures that too.

\subsection{Why ACI stops at the marginal --- and it is not a tuning problem}\label{sec:acimech}

A $\gamma$ in $\alpha$-space is not a gain in score space: the quantile responds to an $\alpha$ update through the cell's own calibration distribution, so the loop gain is a property of the cell. Measured on the calibration segment (\texttt{online\_gain\_diagnostic.csv}), one $\gamma=0.01$ update moves the quantile by $4.35$--$6.89\%$ of the cell's own $\hat{q}$ at the median cell --- comparable to QT's $5\%$ at $g=0.05$ --- but the p10--p90 range spans $3.9$--$6.5\times$ across cells, i.e.\ a single $\gamma$ is a four-fold faster controller in one cell than in its neighbour, and the $\alpha\mapsto q$ map is convex (widening slope / narrowing slope $1.00$--$1.48$), which biases the limit cycle. A twenty-fold $\gamma$ sweep on ETTh1 ($0.0005$, $0.001$, $0.002$, $0.005$, $0.01$) leaves the per-cell picture untouched --- L3 $0.153$/$0.145$/$0.141$/$0.143$/$0.149$, cell s.d.\ $0.051$/$0.049$/$0.046$/$0.045$/$0.046$ --- while the slowest setting lands exactly on the marginal target ($0.9501$). ACI delivers what it guarantees: long-run \emph{marginal} coverage. The per-cell spread is not part of that guarantee and is not delivered. QT's gain is $g\cdot\hat{q}_{\mathrm{cell}}$, identical in every cell by construction (spread $1.0$), and it converges.

This corrects a reading we carried into earlier drafts: we had described ACI's ETTh1 degradation as ``the temporal repair overshoots on conservative streams''. It does overshoot, but the overshoot is a property of the parametrisation, not of temporal repair --- a differently parametrised temporal repair does not overshoot at all, it converges, and it does so with a \emph{smaller} width (ETTh1 $10.28\to9.35$, $-9\%$; ETTm1 $8.64\to7.72$, $-11\%$).

The bipartite mechanism is still visible against a \emph{real} (not synthetic) drift: amplifying test-segment forecast errors around their pre-deployment mean by factor $k\in\{1.5,2,3\}$ on ETTh1/DLinear degrades static marginal coverage $0.968\to0.927\to0.881\to0.778$. At $k=3$, ACI repairs part of the marginal failure ($0.815$) and substantially improves efficiency (Winkler $70.7\to52.0$) but remains $13.5$ points under-covering and \emph{worse} than static at L4big ($0.636$ vs.\ $0.380$): the injected drift is a pure level effect, and the temporal controller that cannot converge on the level leaves it where it is (Figure~\ref{fig:drift}).

\begin{figure}[t]
\centering
\includegraphics[width=\textwidth]{fig4_var_drift.png}
\caption{Real variance-drift probe on ETTh1/DLinear (amplification factor $k\in\{1.5,2,3\}$ around the pre-deployment mean): ACI recovers part of the marginal loss and improves Winkler efficiency, but L4big worsens relative to static --- the repair moves only the component it can converge on.}\label{fig:drift}
\end{figure}

\subsection{How far a cell-relative gain reaches --- and what it costs}\label{sec:depth}

The cell level is not the bottom of the ladder. Two questions follow, and both have answers that surprised us.

\textbf{How far down does it reach?} All the way, if the gain is fast enough. The band layer (L4big) and a purely temporal layer we did not previously measure --- the worst contiguous \textbf{384-window block} of each cell (L4block, the same block length the audit's null band uses as its primary premise) --- both fall under a cell-relative tracker. Table~\ref{tab:depth} gives the three ETT series at two gains.

\begin{table}[t]
\caption{How far a cell-relative gain reaches, and what it costs (95\%, DLinear). L3 = worst whole-stream cell; L4block = worst 384-window block of a cell; L4big = worst $(c,h,\text{band})$ group; width CV = coefficient of variation of the half-width over the test stream, median over cells; p99/p50 = 99th/50th percentile of the half-width within a cell; Winkler in the row's native units.}\label{tab:depth}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{llccccccc}
\toprule
Series & Method & L3 & L4block & L4big & Width & Winkler & width CV & p99/p50 \\
\midrule
ETTh1 & static & 0.050 & 0.109 & 0.059 & 10.28 & 14.14 & 0 (fixed) & 1.00 \\
ETTh1 & ACI $\gamma{=}0.01$ & 0.149 & 0.299 & 0.149 & 9.19 & 12.22 & -- & -- \\
ETTh1 & QT $g{=}0.05$ & 0.007 & 0.040 & 0.049 & 9.35 & 11.98 & 0.32 & 1.82 \\
ETTh1 & QT $g{=}0.20$ & 0.002 & 0.014 & 0.035 & 8.90 & 10.95 & 0.42 & 2.50 \\
\addlinespace
ETTm1 & static & 0.047 & 0.182 & 0.204 & 8.64 & 11.85 & 0 (fixed) & 1.00 \\
ETTm1 & ACI $\gamma{=}0.01$ & 0.183 & 0.497 & 0.372 & 6.24 & 9.18 & -- & -- \\
ETTm1 & QT $g{=}0.05$ & 0.002 & 0.091 & 0.149 & 7.72 & 9.74 & 0.40 & 2.37 \\
ETTm1 & QT $g{=}0.20$ & 0.001 & 0.029 & 0.072 & 6.40 & 7.37 & 0.51 & 2.94 \\
\addlinespace
ETTm2 & static & 0.102 & 0.656 & 0.341 & 10.29 & 18.94 & 0 (fixed) & 1.00 \\
ETTm2 & ACI $\gamma{=}0.01$ & 0.050 & 0.299 & 0.068 & 10.31 & 13.42 & -- & -- \\
ETTm2 & QT $g{=}0.05$ & 0.003 & 0.093 & 0.052 & 11.00 & 13.20 & 0.39 & 2.16 \\
ETTm2 & QT $g{=}0.20$ & 0.004 & 0.034 & 0.041 & 9.59 & 11.05 & 0.46 & 2.62 \\
\bottomrule
\end{tabular}
\end{table}

Three conclusions, in decreasing order of how much we liked them:

\begin{enumerate}
\item \textbf{Conditional coverage, as this audit measures it, is attainable online.} At $g=0.20$ a cell-relative tracker puts L4big inside its own block-384 null band on \textbf{all sixteen combinations} --- ETT $0.032$--$0.082$ (bands $0.128$--$0.234$), Electricity $0.095$/$0.124$ (band $0.176$), Traffic $0.134$/$0.188$ (band $0.250$) --- and drives L3 to $0.001$--$0.019$ on fourteen of the sixteen (Traffic/iTransformer $0.037$, Electricity/iTransformer $0.124$), with L4block $\leq0.034$ on the three series where that layer was computed. On the twelve ETT combinations it does this at a \emph{smaller} mean width than static ($-1.6\%$ to $-25.9\%$) with a better Winkler score everywhere ($-23\%$ to $-42\%$; ETTh1 $10.28\to8.90$ and $14.14\to10.95$; ETTm1 $8.64\to6.40$ and $11.85\to7.37$; ETTm2 $10.29\to9.59$ and $18.94\to11.05$). On Electricity and Traffic the mean width is 16--19\% \emph{larger} than static while Winkler still improves (Electricity/DLinear $2188.7\to1618.3$; Traffic/DLinear $0.22\to0.20$): those are the configurations where being right in the tail costs width, and that is the trade an adaptive interval is supposed to make. The conditional failure documented in Section~\ref{sec:verdict} is therefore not an unattainable ideal; it is a reachable target, and the earlier version of this study was wrong to describe it as immobile. What was immobile was ACI.
\item \textbf{But every statistic in the ladder is an average over $\geq200$ windows, and a controller that pins an average will pass all of them.} The gain needed to do this is large, and a large gain turns the half-width into a random walk: at $g=0.20$ the within-cell coefficient of variation of the half-width is $0.42$--$0.51$ and the p99/p50 ratio is $2.5$--$2.9$, with p1/p50 at $0.20$--$0.37$ --- the interval shipped in a given window ranges from about a fifth to three times the cell's median width. The coverage \emph{average} is right; the \emph{interval} at any particular time is not, and no column of Tables~\ref{tab:grid}--\ref{tab:corr} can see that, because all of them average.
\item \textbf{The dial has no stable end.} Slowing the gain does not buy stability: at $g=0.05$ the conditional gaps are $2$--$3\times$ larger than at $g=0.20$ while the width CV is still $0.32$--$0.40$ and p99/p50 still $1.8$--$2.4$. Any gain large enough to close the level makes the shipped interval a random walk, because the only way a quantile tracker can follow a drifting error process is by moving. We report the pair rather than choosing one --- and note that this is a place where the audit's \emph{own} primary criterion is decisive: a block-384 null band presumes a stationarity that a $2.4\times$-swinging half-width does not have.
\end{enumerate}

The level/shape vocabulary is still what separates the two families. Writing L3 $=\max_{c,h}|\mathrm{cov}_{\mathrm{cell}}-(1-\alpha)|$ for the \textbf{level} and L4shape $=\max_{c,h,b}|\mathrm{cov}_{\mathrm{group}}-\mathrm{cov}_{\mathrm{cell}}|$ for the \textbf{shape} (then L4big $\leq$ L3 $+$ L4shape), static's finest-layer gap on the two stationary series is nearly all shape (ETTh1 $0.040$ of $0.059$; ETTm1 $0.196$ of $0.204$), and a slow tracker leaves that shape almost exactly where it was (ETTh1 $0.040\to0.046$; ETTm1 $0.196\to0.147$ while L3 $\to0.002$). It is the \emph{fast} tracker that eats into shape, and it does so by chasing the band within the cell rather than by knowing what a band is. So shape is not a coordinate that online feedback cannot span --- it is a coordinate that online feedback spans \emph{only by becoming fast enough to follow it in time}, which is the same statement as (2): what a controller cannot do is be both fast and stable.

\subsection{The other coordinate: a score that sees scale (v2)}\label{sec:normscore}

The first referee question this audit invites: ``you audited the crudest score, $|y-\hat{y}|$ --- maybe conditional failure is just a scale artifact.'' Covariate-conditioned conformal procedures \cite{zaffran2022,hopcpt2023} are the principled version of that objection; we implement the simplest two-parameter version of it, because the audit needs a score \emph{family} to compare against, not a new method. We answer with a normalized-score baseline, built carefully because the obvious implementation fails dangerously. A first version with $\hat{\sigma}=$ input-window std collapsed on ETT's constant segments ($\hat{\sigma}\to$floor $\to$ scores explode $\to$ widths swinging $61\times$); it is \textbf{retracted in full} and documented as a warning: a broken implementation must not be used to indict a score family. Version 2 (used everywhere below): per (c,h), fit $|\mathrm{resid}| = a + b\cdot\sigma_{\mathrm{in}}$ on calibration residuals ($b$ clipped at 0), floor $\hat{\sigma}$ at the calibration p10, conformalize the normalized scores per cell, and report width percentiles (means are hostage to explosive cells).

v2's feedback signal is the input-window volatility --- the same variable that \emph{defines} the band --- so it is the one correction in our set that targets shape rather than level, and its signature is the mirror image of the online family's:

\begin{itemize}
\item \textbf{Shape falls, level does not.} ETTm2/PatchTST L3 $0.075\to0.073$ (flat) while L4big $0.297\to0.142$; ETTm2/iTransformer L3 $0.074\to0.072$ with L4big $0.372\to0.134$; ETTh2/PatchTST L3 $0.090\to0.071$ with L4big $0.225\to0.126$. Compare QT on the same combinations (Table~\ref{tab:corr}): the level moves to $0.009$ and the band gap stays at $0.05$--$0.07$. The two corrections close different coordinates of the same matrix.
\item \textbf{Where $\sigma_{\mathrm{in}}$ carries no signal, it changes nothing.} ETTm1: L3 $0.047\to0.046$ and L4big $0.204\to0.204$ on all three backbones --- the exact band structure that survives the slow tracker. Its fitted slope there is \textbf{weak but not zero} (within-cell $\hat{\sigma}$ p90/p10 $=1.07$--$1.40$: ETTm2-D 1.17, Elec-D 1.20, Traffic-D 1.07, ETTh1 $1.32$--$1.40$), i.e.\ a real but small signal that nudges typical cells without moving the worst group.
\item \textbf{Cross-sectionally it is the only repair that works where the signal exists.} Electricity/iTransformer L3 $0.775\to0.301$ and L4big $0.775\to0.388$; ETTh2/PatchTST L3 $0.090\to0.071$ and ETTh2/iTransformer $0.106\to0.078$ --- while ETTh2/DLinear goes the other way (L3 $0.109\to0.133$, L4big $0.231\to0.201$). The direction again tracks the backbone, and the honest summary is that a scale-aware score repairs channel-heterogeneous configurations with a patch or multivariate backbone, not all of them. Winkler scores stay at static levels (ETTh2-D $25.1\to24.5$), so this is not bought with width, and bucket-level checks show no low-volatility collapse (the v1 artifact).
\end{itemize}

The distribution-level evidence survives the reframing: on L4big group sets, static $\to$ v2 gap statistics are (max / mean / p90) ETTm2-D $0.341$/$0.062$/$0.157\to0.341$/$0.054$/$0.103$; ETTm2-P $0.297$/$0.053$/$0.116\to0.138$/$0.036$/$0.067$; ETTm2-iT $0.372$/$0.055$/$0.119\to0.134$/$0.035$/$0.063$; Elec-D $0.493$/$0.041$/$0.094\to0.493$/$0.032$/$0.068$. Mean and p90 improve in the same direction on all backbones ($-13\%$ to $-47\%$) while the max diverges --- a \emph{max-identity effect}: v2 rewrites the gap distribution but not always the identity of the worst group, so we report the row as an observation, not a mechanism. The identity of the residual worst group is nevertheless structured: against the block-384 L4big null bands (ETTh2 $0.128$/$0.147$/$0.167$; ETTm2 $0.234$/$0.207$/$0.211$ for DLinear/PatchTST/iTransformer), v2 brings the worst group inside its band on all four attention-backbone cases (ETTh2/PatchTST $0.225\to0.126$; ETTh2/iTransformer $0.285\to0.156$; ETTm2/PatchTST $0.297\to0.142$; ETTm2/iTransformer $0.372\to0.134$) and on neither DLinear case (ETTh2/DLinear $0.231\to0.201$ against $0.128$; ETTm2/DLinear $0.341\to0.341$). The max-identity effect is therefore not random --- it tracks the backbone --- and we record it as a candidate mechanism rather than an explanation.

\subsection{Wide and wrong}\label{sec:waw}

The defense ``failures must come from too-narrow intervals'' fails in both directions (\texttt{width\_gap.csv}, half-width convention, ratio = per-cell oracle / static): the median ratio is $\mathbf{0.666}$--$\mathbf{0.779}$ on the conservative datasets (ETTh1, ETTm1 --- the static interval is 28--50\% \emph{wider} than an oracle interval that would have hit nominal), $\mathbf{1.08}$--$\mathbf{1.28}$ on the under-covering ones (8--28\% too narrow), while at the p90 of cells the oracle needs $\mathbf{1.09}$--$\mathbf{1.63\times}$ the static width everywhere. On ETTh1 --- the most conservative configuration --- intervals are 41--50\% too wide \emph{and} 44--52\% of cells are FDR-significant. Coverage failure is a shape error: wide where width is wasted, narrow where it was needed. The correction does not repair this either: at $g=0.20$ the mean width improves, but the within-cell p99/p50 of the half-width is $2.5$--$2.9$ (Table~\ref{tab:depth}), i.e.\ the width is now right on average and wrong window by window.

\subsection{Closing proposition}\label{sec:proposition}

Table~\ref{tab:what} collates the four corrections across the layers the audit measures.

\begin{table}[t]
\caption{What each correction closes, and what it costs (95\%, all 16 combinations; v2 is measured on a subset). L4block = worst 384-window contiguous block of a cell. $^{\dagger}$L4block was computed on the three ETT/DLinear series only, the rows it is quoted for; stability columns are the within-cell variation of the half-width over the test stream (Table~\ref{tab:depth}).}\label{tab:what}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{p{2.0cm}p{1.65cm}p{2.05cm}p{2.05cm}p{2.05cm}p{2.05cm}}
\toprule
Correction & Marginal (L0) & Cell level (L3) & Band (L4big) & Block-384 (L4block) & Shipped-width stability \\
\midrule
none --- static & $0.911$--$0.972$ & $0.047$--$0.775$ & $0.059$--$0.802$ & $0.109$--$0.656^{\dagger}$ & fixed \\
ACI, $\gamma\in\{0.01,0.05,0.2\}$ & no: $0.882$--$0.948$ & non-convergent: $0.044$--$0.756$ & $0.058$--$0.756$ & worse: $0.299$--$0.497$ & near-static \\
QT / PI, $g=0.05$ & yes: $0.947$--$0.953$ & yes on 13/16: $0.002$--$0.009$ & $0.046$--$0.219$; in band 15/16 & $-55$ to $-85\%$ & CV $0.32$--$0.40$; p99/p50 $1.8$--$2.4$ \\
QT, $g=0.20$ & yes: $0.949$--$0.952$ & $\leq0.02$ on 14/16 (max $0.124$) & $0.032$--$0.188$; in band 16/16 & $0.014$--$0.034$ & CV $0.42$--$0.51$; p99/p50 $2.5$--$2.9$ \\
v2 score & $0.914$--$0.970$ & unchanged on ETT & $-50\%$ where $\sigma_{\mathrm{in}}$ carries signal & not measured & scale-driven \\
\bottomrule
\end{tabular}
\end{table}

The pattern is not ``corrections relocate failure''. It is that \textbf{every layer the ladder measures is an aggregate over at least 200 windows, and a correction can pin an aggregate} --- with the marginal as the trivial case, the cell level as the case that needs a cell-relative gain, and the band and block layers as the case that additionally needs a fast one. What no correction in this paper pins is the object that is \emph{not} an aggregate:

\begin{quote}
\textbf{The audit's layers bound how wrong a static interval is, and a correction can move all of them. What it cannot move is the interval shipped in a given window: at the gain that closes the conditional gaps, the half-width swings by a factor of $2.5$--$3$ within a cell (p99/p50 $=2.5$--$2.9$, p1/p50 $=0.20$--$0.37$), and no statistic the ladder computes --- and no statistic a pipeline monitors --- reports it.}
\end{quote}

That is the sharpest form of this study's thesis, and it is also a warning about the audit itself: the 384-window null band that makes the verdicts in Section~\ref{sec:verdict} defensible presumes a stationarity that a corrected interval does not have. An audit of a \emph{corrected} pipeline would need a null band built on the corrected interval's own variability, which we have not done and flag as the main open problem (Section~\ref{sec:limitations}).

This replaces the closing proposition of the earlier version of this paper --- ``the correction decides where the failure moves to, but the worst cell stays where it is''. That statement was an artefact of testing a single online method: with a cell-relative gain the worst cell moves to nominal on every ETT combination, and with a fast gain so do the band and block layers. We state the retraction explicitly rather than silently, because the error is instructive: the invariance we thought we had found was a property of ACI's parametrisation, and a one-method study cannot tell a property of a method from a property of a family.

"""


def main():
    path = os.path.join(BASE, "main.tex")
    s = io.open(path, encoding="utf-8").read()
    head = s.index(r"\section{Corrections~$\times$~failure types")
    tail = s.index(r"\section{Discussion")
    new = SEC5.replace("{TABLE3}", table3())
    s = s[:head] + new + "\n" + s[tail:]
    io.open(path, "w", encoding="utf-8", newline="").write(s)
    print("spliced section 5; new length", len(s))


if __name__ == "__main__":
    main()
