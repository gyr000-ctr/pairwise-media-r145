# windfield

## 题面（可直接粘贴）

风场（多层噪声 + 散度修正 + 轨迹步进）。约束：必须由多层噪声合成风场并做散度修正，修正后散度与解析式 ≤1e-9；风场必须无散（散度绝对值有上界，可测）；层数增加时湍流强度单调增（可测）；轨迹步进必须保守（不得越界，可测）；1 万次求值不超过 600 ms；非法层数与非法散度容差可区分报错。 工作目录为仓库内的 windfield/。 验收：cd windfield && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd windfield && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

## 实现与自检

仅使用 Python 标准库（`math`、`numbers`），实现位于 `windfield/core.py`；
题面自带的 `tests/test_core.py`（15 条冒烟用例）未改动，另新增
`tests/test_windfield_constraints.py`（137 条约束复核用例），
`cd windfield && python -m pytest tests -q` 共 **152 passed**。

| 题面约束 | 实现与可测口径 |
| --- | --- |
| 多层噪声合成 | `WindField(octaves, tol)` 按 octave 结构叠加多层确定性谱噪声：第 `i` 层波数 `κ_i = 0.4·2π·2^i`，每层 2 个平面波模态，波矢/极化/相位/频率/振幅由 64 位整数哈希从固定盐值派生；同参数跨实例、跨进程逐位一致，无全局随机状态 |
| 散度修正 | 对每个未修正模态做二维 Helmholtz 横向投影 `e_corr = (e_raw·k̂_⊥)·k̂_⊥`（`k̂_⊥ = (-k_y/κ, k_x/κ)`），修正后 `k·e_corr = 0`；`correction_info()` 显示修正前散度系数标尺约 1e1，修正后约 3e-16 |
| 修正后散度与解析式 ≤1e-9 | `divergence(p, t)` 直接求解析导数和 `−Σ A sinθ (k·e_corr)`；13×13 网格 + 固定种子随机点、octaves 1..12、多个 t 下最大绝对残差约 3e-16；测试侧另用中心差分（eps=1e-6）独立对照，最大偏差约 5e-10 |
| 无散且有上界 | `divergence_bound(grid=25)` 给出确定性网格上的 `max|∇·v|`，恒 ≤ 1e-9（实测机器精度量级） |
| 层数增加湍流强度单调增 | `turbulence() = sqrt(Σ ½ A²|e_corr|²)` 为解析 RMS 速度；新增层加入严格正能量项，`WindField(n, tol)` 对 n=1..10 严格递增；独立 32/48 网格 RMS 统计在 n=1..6 同样严格递增 |
| 轨迹步进保守不越界 | `trace(start, steps, dt=0.1)` 返回含起点的 `steps+1` 个点；按最大微位移 0.02 自动子步进（每步硬上限 512，位移溢出时退化为单步钳制），每个微步后钳制到闭区间 `[0,1]²`；9 个边界/内部起点 × 5 种步数、3000 步压力、dt 至 50、dt=1e6/1e300/1e308 极端值、域外出起点均逐点断言 `0≤x,y≤1` 且极端 dt 毫秒级返回 |
| 1 万次求值 ≤ 600 ms | 固定种子 10000 个混合点（含变化 t 与完整入参校验）实测 sample 约 12 ms、divergence 约 12 ms（同机），余量约 50 倍；1000 步 trace 约 1.6 ms |
| 非法层数 / 非法容差可区分报错 | `InvalidOctavesError` 与 `InvalidToleranceError` 是互不隶属的 `ValueError` 子类（共同基类 `WindFieldError`），消息含参数名与中文语义，均从 `windfield` 包导出；`WindField(0,1e-3)`、`WindField(3,0.0)` 仍按题面冒烟口径抛 `ValueError` |

其他输入校验：坐标点必须是恰好两个有限实数的序列（拒绝长度错误、
NaN/Inf、字符串、`None` 等，抛 `InvalidPointError`）；时间必须有限
（`InvalidTimeError`）；步数为非负整数、步长为有限正数
（`InvalidStepError`）；整数值浮点层数（如 `3.0`）与 `bool` 按整数接受。
