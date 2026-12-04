"""cp_audit: 时序 conformal 覆盖率审计工具包（v4）。

修订记录（相对《实验设计v4_覆盖率审计》复核意见）：
- Fix1: CopulaCPTS 不进 post-hoc 主表（本包只承载 post-hoc 类 A 方法）。
- Fix2: "预测只算一次"仅适用于真正的 post-hoc 方法；EnbPI 类需自带集成训练预算，
        由 protocol.METHOD_BUDGETS 声明；漂移注入默认 data 级 + 骨干按档重估，
        residual 级合成仅作生态有效性对照。
- Fix4: ACI 的 gamma 扫描 3 档（0.01/0.05/0.2），防"单 gamma 下结论"。
"""

__version__ = "4.1.0"
