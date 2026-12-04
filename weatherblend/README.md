# weatherblend

## 题面（可直接粘贴）

天气混合（状态机 + 参数插值 + 互斥规则）。约束：必须用天气状态机按过渡时长插值参数，参数插值与解析式 ≤1e-9；过渡期间不得跳变（相邻帧差有上界，可测）；互斥天气不得同时生效（可测）；同天气重复切换必须幂等（可测）；10 万次推进不超过 500 ms；非法天气名与非法过渡时长可区分报错。 工作目录为仓库内的 weatherblend/。 验收：cd weatherblend && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd weatherblend && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
