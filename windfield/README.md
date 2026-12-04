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
