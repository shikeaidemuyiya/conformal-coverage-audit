4 December 2026

The Editor-in-Chief
Applied Intelligence

Dear Editor,

We submit the manuscript "Monitoring Marginal Coverage Is Not Enough: A Layered Conditional-Coverage Audit of Conformal Interval Forecasts for Time Series" for consideration as an original research article in Applied Intelligence.

Conformal prediction is now the default route to distribution-free intervals in forecasting pipelines, and those pipelines monitor a single number: marginal coverage. Our starting point is that this number is nearly uninformative about where the intervals fail. Across 16 dataset–backbone combinations at the 95% level, marginal coverage is close to nominal almost everywhere — 0.968 on ETTh1/DLinear, for instance — yet on that same configuration 44% of (channel, horizon) cells reject the conditional-coverage null at FDR 0.05, nine times the nominal false-discovery rate. The failure is broad rather than confined to a single worst group: the (channel, horizon) layer leaves the null band in 12 of 16 combinations and the large-group layer in 13 of 16, and the two sets differ only at the ETTm1 edge.

The paper's contribution is an audit instrument, not another interval method. It combines a block-bootstrap null band that accounts for temporal dependence and multiplicity with a layer-by-layer read-out (marginal, cell, large-group, temporal), and then uses that read-out to price the standard repairs. Four post-hoc corrections are compared against a static baseline; a fast cell-relative quantile tracker brings the group layer below the static reference band on all 16 combinations while reducing mean width by 1.6–25.9% and improving the Winkler score by 22.6–43.0% on the ETT series (Electricity and Traffic pay 6–24% more width across the swept gains), whereas adaptive conformal inference, whose gain acts on the nominal level, closes only the marginal layer. The cost is measured too: the half-width random-walks within a cell (p99/p50 = 2.5–3.0), and stabilizing it with decaying gains (width CV from 0.46 to 0.15) is paid for at the conditional layers. Main results are reported at a fixed 95% level, with 80% and 90% as sensitivity checks, and are reproducible from the released code and result tables. To our knowledge, no prior work reports, for the same forecasts, both which layers fail and what each correction does to each of them at the price of the shipped interval.

We believe the work fits Applied Intelligence's readership because it sits at the intersection of uncertainty quantification, time-series learning and deployable AI systems: the audit is model-agnostic, runs on standard backbones (DLinear, PatchTST, iTransformer), and speaks directly to practitioners who ship prediction intervals and need to know which guarantee they actually hold.

The manuscript is original, has not been published elsewhere and is not under consideration by another journal. All authors have read and approved the submission and declare no competing interests. The datasets are public benchmarks; the audit code, all result tables and the scripts that regenerate every table and figure are archived at https://doi.org/10.5281/zenodo.24808403. The use of AI tools for language editing and code assistance is disclosed in the manuscript.

Thank you for your consideration.

Sincerely,

Peng Wei
(on behalf of all authors)
Harbin Institute of Information Technology, Harbin 150025, China
weipeng@hrbiit.edu.cn
