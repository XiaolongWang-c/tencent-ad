# TAAC2026 Recommendation Starter

> A practical, model-pluggable training framework for the Tencent Ads Algorithm Competition 2026.

![status](https://img.shields.io/badge/status-WIP-orange)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![focus](https://img.shields.io/badge/focus-TAAC2026%20CVR-green)

本项目面向 **腾讯广告算法大赛 2026** 的赛题准备，目标不是一开始就押注某一个最终模型，而是先把最容易反复推翻、最耗时间的基础设施固定下来：

- 统一数据读取与样本组织方式
- 固定输入输出规范
- 固定标签映射入口
- 固定训练入口与实验产物格式
- 支持后续快速替换模型与特征工程

如果你也准备做这场比赛，这个仓库的定位就是：

**先把工程地基打稳，再围绕官方任务不断迭代 baseline、特征、序列建模和统一架构。**

## Why This Repo

TAAC2026 这题的难点不只是模型本身，还包括：

- 数据结构复杂：同一条样本同时包含 `user/item/context/cross` 与 `multi-domain sequences`
- 标签语义可能后续才完全明确：需要预留可配置标签映射
- 训练流程容易反复重构：如果没有统一接口，后面换模型会非常痛苦
- 比赛节奏紧：真正开始后，时间应该花在实验而不是重写脚手架

所以这个项目优先解决的是：

**让“换模型”成为一个局部动作，而不是一次重构。**

## Features

- `DuckDB + Parquet` 读取，直接面向官方 demo 数据
- 按比赛语义自动拆分字段组
- 对齐官方 `2026-04-10` 版 120 列 flat parquet schema，并在实验 metadata 中记录 schema 校验摘要
- 统一的 `Sample` 数据结构
- 可插拔模型接口：只需实现 `fit / predict_one / to_artifact`
- 内置轻量 baseline：`constant_prior`、`item_prior`
- 自动产出验证集预测与实验元数据
- 已整理比赛分析、数据结构理解、论文资料

## Project Structure

```text
.
├── README.md
├── train.py
├── Framework_README.md
├── configs/
│   └── experiment_template.json
├── taac_framework/
│   ├── config.py
│   ├── data.py
│   ├── labeling.py
│   ├── schema.py
│   ├── trainer.py
│   ├── types.py
│   └── models/
│       ├── base.py
│       ├── constant.py
│       └── item_prior.py
├── document/
│   ├── TAAC2026_比赛分析与问题拆解.md
│   ├── TAAC2026_demo数据分析.md
│   ├── TAAC2026_数据结构理解说明.md
│   ├── first_row_view_guide.md
│   └── paper/
└── artifacts/
```

## Task View

当前我们对任务的工程化抽象是：

```text
(user, item, timestamp, user_features, item_features, history_sequences) -> score
```

其中：

- 输入是一个 `user-item-time` 样本
- 标签来自 `label_type`
- 输出是一个连续分数 `score`
- 离线验证阶段以 `ROC-AUC` 为核心指标

注意：

- 本仓库目前是比赛准备框架，不是官方 baseline
- `label_type` 的正负含义需要根据官方后续 starter kit / 规则进一步确认

## Fixed Data Contract

每一条 parquet 样本都会被转换为统一的 `Sample` 结构：

```python
Sample(
    sample_index=...,
    sample_identity={
        "user_id": ...,
        "item_id": ...,
        "timestamp": ...,
        "label_time": ...,
        "label_type": ...,
    },
    user_features={...},      # user_int_feats_* + user_dense_feats_*
    item_features={...},      # item_int_feats_*
    domain_sequences={...},   # domain_a/b/c/d_seq_*
    raw_label=...,
    target=...,               # configured by positive_labels
)
```

这样做的好处是：

- 换 LightGBM、MLP、DIN、Transformer 时不用改主流程
- 特征工程、序列编码和模型实现可以并行演进
- 训练脚本和实验输出格式保持稳定

## Quick Start

### 1. Install

```powershell
pip install duckdb
```

### 2. Prepare data

把 parquet 数据放到本地，并修改配置文件中的路径：

```json
{
  "data": {
    "parquet_path": "demo_1000.parquet"
  }
}
```

如果你的数据在别的位置，直接改成对应相对路径或绝对路径即可。

### 3. Configure label mapping

当前官方公开数据页仍没有明确写死 `label_type=1/2` 的正负业务含义。本仓库保留可配置入口：

```json
"label": {
  "column": "label_type",
  "positive_labels": [1]
}
```

当前 `configs/experiment_template.json` 和 `configs/local_item_prior_label1.json` 使用 `[1]` 只是为了跑通本地 smoke test 的临时假设。等官方 baseline / 规则进一步明确后，再改成对应标签，例如：

```json
"positive_labels": [2]
```

如果不配置，训练入口会直接报错提醒，避免静默训练错标签。

### 4. Run

```powershell
python train.py --config configs/experiment_template.json
```

## Output Artifacts

每次实验会在 `artifacts/<run_name>/` 下生成：

- `config.snapshot.json`
- `metadata.json`
- `validation_predictions.jsonl`

验证集预测文件示例：

```json
{
  "sample_index": 0,
  "user_id": 3864676,
  "item_id": 103989760,
  "timestamp": 1772725140,
  "raw_label": 1,
  "target": 0,
  "score": 0.42
}
```

## Model Interface

后续新增模型时，只需要遵循统一接口：

```python
class BaseModel:
    def fit(self, samples): ...
    def predict_one(self, sample): ...
    def to_artifact(self): ...
```

当前已实现的占位 baseline：

- `constant_prior`
- `item_prior`

它们不是冲榜模型，而是用来验证：

- 数据读取是否正确
- 标签映射是否正确
- 训练闭环是否跑通
- 实验产物是否完整

## Documentation

仓库内已经整理了一批比赛准备文档，建议按这个顺序阅读：

| 文档 | 作用 |
|---|---|
| [Framework_README.md](./Framework_README.md) | 训练框架的详细说明 |
| [document/TAAC2026_比赛分析与问题拆解.md](./document/TAAC2026_比赛分析与问题拆解.md) | 从比赛要求到问题拆解的整体分析 |
| [document/TAAC2026_官方数据说明变更对比.md](./document/TAAC2026_官方数据说明变更对比.md) | 官方 2026-04-10 数据说明变化与项目同步记录 |
| [document/TAAC2026_公开代码筛选与官网测试方案.md](./document/TAAC2026_公开代码筛选与官网测试方案.md) | 公开仓库筛选、推荐方案和官网测试 Bundle 说明 |
| [document/TAAC2026_demo数据分析.md](./document/TAAC2026_demo数据分析.md) | 官方 demo 数据的结构化分析 |
| [document/TAAC2026_数据结构理解说明.md](./document/TAAC2026_数据结构理解说明.md) | 数据字段、序列结构、任务目标的理解说明 |
| [document/first_row_view_guide.md](./document/first_row_view_guide.md) | 用第一条样本理解数据结构 |
| [document/paper/README.md](./document/paper/README.md) | 官网引用论文整理与下载说明 |

## Roadmap

接下来推荐按下面的节奏推进：

1. 固化 `features/` 层，把当前特征与序列特征张量化
2. 增加正式 baseline，例如 `MLP`、`Wide&Deep`、`DIN`
3. 为 `domain_sequences` 增加 pooling / target-aware encoder
4. 引入统一 backbone，探索 sequence + multi-field 的联合建模
5. 增加更可靠的本地验证切分与实验日志管理
6. 为正式比赛补充官方提交格式导出与 latency profiling

## Current Status

当前仓库适合：

- 读懂比赛数据结构
- 跑通一个最小训练闭环
- 固定实验输入输出规范
- 快速接入新模型做迭代

当前仓库还不包含：

- 官方提交适配器
- 完整深度学习训练栈
- 最终冲榜模型
- 严格对齐官方评测环境的 latency 工具

## Disclaimer

- 本项目是个人/团队备赛工程，不代表官方实现
- 数据与任务解释基于公开资料和 demo 样本，后续应以官方最新公告为准
- 如果官网规则、字段或标签定义更新，建议同步更新本仓库配置与文档

---

如果这个仓库对你有帮助，欢迎继续在它上面扩展自己的 baseline、特征工程和统一推荐模型实验。
