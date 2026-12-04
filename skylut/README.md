# skylut

## 题面（可直接粘贴）

天空 LUT（非均匀仰角采样 + 量化位深 + 多 LUT 混合）。约束：必须构建（仰角, 方位）二维 LUT 并双线性插值，查表与逐点解析 ≤1e-6；仰角必须非均匀采样（天顶加密）且区间端点与解析式 ≤1e-12；方位边界必须环绕而非钳制（可测）；LUT 必须支持量化位深并给出量化误差上界（可测）；多个 LUT 必须按权重混合且权重和为 1（≤1e-12）；1 万次查表不超过 500 ms；非法 LUT 尺寸与非法仰角可区分报错。 工作目录为仓库内的 skylut/。 验收：cd skylut && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd skylut && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

## 实现与自测

实现只依赖标准库（`math`、`bisect`），核心在 `skylut/core.py`，包公开 API 由 `skylut/__init__.py` 的 `from .core import *` 导出。

- `SkyLut(w, h, bits=None, ...)`：`w` 为方位列数（均匀环形采样），`h` 为仰角行数（解析 warp 非均匀采样、天顶加密，默认 `elev_power=1.8`）；`size()` 返回 `(w, h)`，`bake()` 返回 `[仰角][方位][RGB]` 嵌套列表，`sample(elev, azim)` 做二维双线性查表并返回新的 `[r,g,b]`。
- 坐标约定：仰角弧度，域 `[0, π/2]`，有限越界值钳到端点，`NaN/±Inf/非数值` 抛 `InvalidElevationError`；方位弧度、周期 `2π`，边界环绕（`0` 与 `2π` 结果严格相等）。
- 量化：`SkyLut(..., bits=n)` 或 `lut.quantize(n)`，`[0,1]` 上 `2**n-1` 级，步长 `1/(2**n-1)`，误差上界 `1/(2*(2**n-1))`，可用 `lut.quantization_error_bound()` / `lut.quant_info()` / `lut.codes()` 核对。
- 混合：`SkyLutBlend([lut1, lut2, ...], [w1, w2, ...])`（或 `blend_skyluts`）对各 LUT 独立查表后加权，权重非负、归一化且和为 1（`weight_sum()` 与 1 的差 ≤ 1e-12）；非法尺寸、非法仰角、非法位深、非法权重分别抛 `InvalidLutSizeError`、`InvalidElevationError`、`InvalidBitDepthError`、`InvalidWeightError`（均继承 `ValueError` 且互为独立类型）。
- 逐点解析参照为模块级 `sky_analytic(elev, azim, ...)`，LUT 即由它烘焙；`SkyLut.analytic` 用同一模型参数。

除题面原始 15 个冒烟用例（`tests/test_core.py`，未改动）外，`tests/test_constraints.py` 用独立重算的参照路径覆盖全部硬约束。本机实测（Python 3.14 + pytest 9）：`python -m pytest tests -q` 为 66 passed；`SkyLut(2048,32)` 查表与解析最大偏差约 `1.7e-7`（≤1e-6）；量化实测误差不超过报告上界；1 万次查表约 6–18 ms（限额 500 ms）。

