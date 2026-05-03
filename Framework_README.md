# TAAC2026 训练框架说明

这份框架的目标不是现在就押某个最终模型，而是先把下面这些稳定下来：

- 样本输入结构
- 官方 2026-04-10 版 flat parquet schema 对齐检查
- 标签映射位置
- 模型接口
- 训练入口
- 预测输出格式
- 实验产物目录

这样后续比赛开始后，只需要更换 `model` 实现或特征处理逻辑，而不需要重搭整个工程。

## 1. 当前框架结构

```text
train.py
configs/
  experiment_template.json
taac_framework/
  config.py
  data.py
  labeling.py
  schema.py
  trainer.py
  types.py
  models/
    base.py
    constant.py
    item_prior.py
```

## 2. 固定下来的输入规范

框架把每一行 parquet 统一组织成一个 `Sample`：

- `sample_identity`
  - `user_id`
  - `item_id`
  - `timestamp`
  - `label_time`
  - `label_type`
- `user_features`
  - `user_int_feats_*`
  - `user_dense_feats_*`
- `item_features`
  - `item_int_feats_*`
- `domain_sequences`
  - `domain_a_seq_*`
  - `domain_b_seq_*`
  - `domain_c_seq_*`
  - `domain_d_seq_*`
- `raw_label`
  - 原始 `label_type`
- `target`
  - 由 `positive_labels` 映射后的二分类标签

后续无论你换 LightGBM、MLP、DIN、Transformer 还是 unified model，建议都吃这个统一的 `Sample` 结构。

## 3. 固定下来的输出规范

模型对每条样本输出一个 `score`：

```text
score = model.predict_one(sample)
```

验证集预测文件为：

`artifacts/<run_name>/validation_predictions.jsonl`

每行格式：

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

这就把后续的“提交格式适配”问题隔离开了。到比赛开始后，只需要再做一层官方提交文件导出。

实验 metadata 中还会写入 `schema_report`，用于检查当前 parquet 是否匹配官方 2026-04-10 样例布局：

- 5 列 `ID & Label`
- 46 列 `user_int_feats_*`
- 10 列 `user_dense_feats_*`
- 14 列 `item_int_feats_*`
- 45 列 `domain_*_seq_*`

## 4. 模型接口

所有模型都遵循 `BaseModel`：

- `fit(samples)`
- `predict_one(sample)`
- `to_artifact()`

当前给了两个占位 baseline：

- `constant_prior`
  - 输出全局正样本先验
- `item_prior`
  - 按 `item_id` 统计平滑先验

它们不是最终模型，只是为了验证：

- 数据读取流程
- 标签映射流程
- 训练/验证闭环
- 实验产物目录

## 5. 标签映射说明

配置文件里：

```json
"label": {
  "column": "label_type",
  "positive_labels": [1]
}
```

当前公开 demo 文档没有把 `label_type=1/2` 的精确业务语义写死，所以这里保留为配置项。现有 `local_item_prior_label1` 使用 `[1]` 只是本地 smoke test 假设。

等官方 starter kit / baseline / 正式规则明确后，再把它改成例如：

```json
"positive_labels": [1]
```

或

```json
"positive_labels": [2]
```

如果这里不填，训练会直接报错提醒你先确认标签映射。

## 6. 如何运行

```powershell
python train.py --config configs/experiment_template.json
```

如果已经确认正标签映射，请先修改配置里的 `positive_labels`。

## 7. 后续扩展建议

建议按这个顺序扩展：

1. 先新增 `features/` 模块，做统一特征抽取
2. 再新增更正式的 baseline：
   - MLP
   - wide&deep
   - DIN
   - Transformer / unified model
3. 再增加：
   - 官方提交格式导出
   - 本地验证切分策略
   - 更细的实验日志
   - latency profiling

## 8. 这个框架解决了什么

它先把最耗时间、最容易反复推翻的部分固定住了：

- 数据怎么读
- 样本怎么组织
- 标签在哪一层映射
- 模型如何接入
- 输出长什么样

后面你们就可以在不动主流程的前提下，专注替换模型与特征工程。
