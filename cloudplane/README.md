# cloudplane

## 题面（可直接粘贴）

云平面（多层平面求交 + 密度积分 + 光照步进）。约束：必须按视线与多层平面求交并做密度积分，交点与解析求交 ≤1e-9；密度积分必须与逐样本暴力累加 ≤1e-9；层数增加时透射率单调下降（可测）；密度为 0 时透射率为 1（≤1e-12）；1 万条射线不超过 800 ms；非法层高与非法步数可区分报错。 工作目录为仓库内的 cloudplane/。 验收：cd cloudplane && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd cloudplane && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
