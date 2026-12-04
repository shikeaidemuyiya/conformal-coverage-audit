"""把 manuscript.md 的新 §6（Discussion）与 §7（Limitations）同步成 LaTeX（一次性脚本）。

替换范围：\section{Discussion ... 到 \section{Data availability ... 之前。
（§5 由 _sync_sec5.py 负责，两者互不重叠。）
"""
from __future__ import annotations

import io
import os

BASE = os.path.dirname(os.path.abspath(__file__))

SEC6 = r"""\section{Discussion: everything a statistic sees improves; the interval shipped does not}\label{sec:discussion}

Five results in this study point at the same sentence:

\begin{quote}
\textbf{Everything that a monitored statistic sees improves under correction; the object that no statistic sees --- the interval shipped for the next window --- does not.}
\end{quote}

\begin{itemize}
\item \textbf{Marginal coverage} (the deployed statistic) looks perfect --- $0.968$ on ETTh1/DLinear --- while $44\%$ of the same configuration's cells are FDR-significant at block 384 (Sections~\ref{sec:intro} and~\ref{sec:verdict}).
\item \textbf{Every layer of the ladder is an average over $\geq200$ windows, and cell-relative online control closes all of them}: L3 to $0.002$--$0.009$, the band layer to $0.035$--$0.149$, the 384-window block layer to $0.014$--$0.093$, on every ETT combination (Section~\ref{sec:depth}). A correction that sees the average wins the averages --- completely, and at smaller mean width.
\item \textbf{The shipped interval is not an average.} At the gain that closes those layers the within-cell half-width has a coefficient of variation of $0.42$--$0.51$ and a p99/p50 ratio of $2.5$--$2.9$ (Section~\ref{sec:depth}), and no column of Tables~\ref{tab:grid}--\ref{tab:what} can express that.
\item \textbf{Joint coverage is not an average over cells} either: it stays at $0.024$--$0.154$ under every method in the paper, because per-cell box intervals cannot be made jointly valid by any per-cell scalar (Section~\ref{sec:highdim}).
\item \textbf{Median interval width} is already within a factor of $1.5$ of the per-cell oracle, while the tail of cells needs $1.1$--$1.6\times$ (Section~\ref{sec:waw}) --- the static interval is inefficient and wrong at the same time, and correction fixes neither the tail nor the joint structure.
\end{itemize}

We state this as a consistency, not a mechanism: a statistic that is fed back into a controller becomes a statistic that looks good, because the controller's objective \emph{is} that statistic. What the audit adds is the enumeration of what the statistic does not span --- and, in Section~\ref{sec:depth}, the demonstration that closing one more layer costs a factor of $2.5$--$3$ in the only object a deployment actually ships. The operational reading is unchanged from the first draft and is now better supported: \textbf{practitioners monitor marginal coverage, and improvements land precisely where they are not looking.}

\subsection{What is deployable before deployment}\label{sec:deploy}

Selection among (dataset, backbone, method) candidates using only calibration-segment statistics (cal split A/B, \texttt{selection\_deployable.csv}), rank-transfered to test behavior over 27 (ds, backbone, level) groups $\times$ 4 methods (Table~\ref{tab:deploy}):

\begin{table}[t]
\caption{Deployable selection keys: rank-transfer to test behavior (27 groups; positive = cal ranking agrees with test ranking).}\label{tab:deploy}
\scriptsize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{p{3.6cm}rrrp{2.9cm}}
\toprule
Selection key & Transfer mean & median & share positive & verdict \\
\midrule
Width (efficiency) & $+0.889$ & $+1.000$ & \textbf{100\%} & reliable pillar \\
Marginal gap & $+0.607$ & $+0.600$ & \textbf{89\%} & reliable pillar \\
Conditional gap (cal\_L4 $\to$ test\_L4big) & $+0.071$ & $+0.400$ & 63\% & \textbf{not decidable at this scale} --- supporting role only \\
\bottomrule
\end{tabular}
\end{table}

Width and marginal keys transfer; the conditional key fails for identifiable reasons (it compares a worst-small-group quantity to a worst-large-group quantity --- different populations; 27 groups $\times$ 4 methods is underpowered; and it half-agrees with the oracle-best count, 4/9 hits vs.\ 2.25/9 expected, which would otherwise be double-counted as signal). The practical reading matches the discussion's thesis: \textbf{you can select for efficiency and marginal health before deployment; conditional health can only be audited.}

"""

SEC7 = r"""\section{Limitations}\label{sec:limitations}

\begin{enumerate}
\item \textbf{The null band is built for static intervals, not corrected ones.} Every verdict in Section~\ref{sec:verdict} is a verdict about a frozen set of intervals whose covered-indicator sequence is (under $H_0$) stationary within a block. A corrected interval is not: its half-width moves, so its covered sequence is non-stationary by construction, and the same block-bootstrap null would be too wide for it. We therefore make \textbf{no significance claims in Section~\ref{sec:corrections}} --- all comparisons there are raw-gap comparisons against the same frozen baseline. Building a null band for adaptively-controlled intervals (bootstrap the score stream, replay the controller inside each replicate) is the main open problem this paper leaves, and we flag it rather than paper over it.
\item \textbf{The PI rule is the P+I core, not full PID.} The D term of Conformal PID is a \emph{scorecaster} --- an auxiliary forecaster of the score --- which breaks the ``predict once'' budget that makes our five-way comparison possible on one backbone. We implement the paper's tan-saturating integrator in its small-argument (linearized) regime; the saturation never engages (windup rate $0.000$) so this is not the operating regime, but it does mean our PI is a lower bound on how aggressive PID can be. Gains are three fixed values per method, not tuned per dataset; Section~\ref{sec:depth} shows the gain matters a great deal, so ``the best a correction can do'' is a \emph{lower} bound on what a tuned controller achieves.
\item \textbf{The L4 band caliber is pooled across channels.} As a consequence the band index is close to a monotone function of channel scale (Spearman $+0.88$ to $+1.00$), most cells occupy 1--3 of four bands, and on Electricity the layer coincides with L3 by construction (Section~\ref{sec:ladder}). The per-channel-band sensitivity is computed for static only (\texttt{l4\_band\_sensitivity.csv}); a per-channel-band version of every number in Section~\ref{sec:corrections} is not run.
\item \textbf{L4block is descriptive.} The 384-window block layer of Section~\ref{sec:depth} is introduced to test whether the correction's gains are whole-stream artefacts; it has no null band and no FDR machinery behind it, and we make no significance claim on it.
\item \textbf{Score family scope.} The headline uses the absolute-residual score; v2 bounds what a scale-aware family can repair, but CQR and richer families are only argued to be same-family (Section~\ref{sec:normscore}), not exhaustively audited.
\item \textbf{Capacity attribution.} Backbone effects flip direction across datasets; a clean statement of \emph{why} requires same-architecture $\pm$channel-mixing ablations we have not run.
\item \textbf{Criterion-dependence at the boundary.} ETTm2/DLinear's verdict is block- and granularity-borderline (Sections~\ref{sec:neff} and~\ref{sec:verdict}); we flag it wherever it appears and never use it as headline evidence.
\item \textbf{ETTh1's conditional evidence decays with block length} (44--52\% FDR at block 384 vs.\ 80--89\% at block 48; L4big max in-band) --- the monitoring-visibility argument survives, but ETTh1 must not be cited as an out-of-band headline.
\item \textbf{Block length is a premise.} The self-check shows mis-set block lengths can inflate FWER to 0.20; the IACT table operationalizes the remedy, but streams with persistence beyond all tested blocks would need longer blocks and correspondingly lower power.
\item \textbf{Selection pillars.} The conditional selection key is undecidable at 27 groups; the width/marginal pillars transfer ranks, not guarantees.
\item \textbf{Single seed per configuration.} All 16 combinations use seed 0. Coverage-level conclusions are averages over $\geq1{,}600$ windows and we do not expect them to be seed-sensitive, but the point-accuracy comparison in Section~\ref{sec:highdim} (RMSE 0.0306 vs.\ 0.0358) is a single-seed number and should not be read as a precision claim; multi-seed replications are left to future work.
\item \textbf{One claim from the earlier version of this study is withdrawn.} See Section~\ref{sec:proposition}: ``the worst cell stays where it is'' was a property of ACI's parametrisation, not of online correction, and a single-method comparison could not have detected the difference.
\end{enumerate}

"""


def main():
    path = os.path.join(BASE, "main.tex")
    s = io.open(path, encoding="utf-8").read()
    head = s.index(r"\section{Discussion")
    tail = s.index(r"\section{Data availability")
    s = s[:head] + SEC6 + SEC7 + s[tail:]
    io.open(path, "w", encoding="utf-8", newline="").write(s)
    print("spliced sections 6-7; new length", len(s))


if __name__ == "__main__":
    main()
