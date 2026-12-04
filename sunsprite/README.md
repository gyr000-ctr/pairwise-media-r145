# sunsprite

## 题面（可直接粘贴）

太阳精灵（角直径 + 光晕衰减 + 遮挡淡出）。约束：必须按角直径投影太阳盘面并按晕半径做衰减，盘面边界与解析式 ≤1e-9；光晕衰减必须单调且能量有限（可测）；遮挡比例提高时亮度单调下降（可测）；完全遮挡时必须为 0（可测）；1 万次求值不超过 400 ms；非法角直径与非法遮挡比可区分报错。 工作目录为仓库内的 sunsprite/。 验收：cd sunsprite && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd sunsprite && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
