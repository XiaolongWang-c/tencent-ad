# First Row 查看说明

生成了两个文件：

- `first_row_raw.json`：第 1 条样本的原始扁平字段
- `first_row_grouped.json`：按 sample / user / item / domain sequences 重组后的结构

重点看法：

- `sample_identity`：当前这一行样本本身
- `user_features`：当前用户侧非序列特征
- `item_features`：当前候选 item 特征
- `domain_sequences`：用户过去的多域历史行为序列
- `sequence_preview`：我把每个 domain 前 8 个位置按“同一事件位置对齐”展开，便于观察

阅读顺序建议：

1. 先看 `first_row_grouped.json` 里的 `sample_identity`
2. 再看 `item_features` 和 `user_features`
3. 最后看 `sequence_preview`，理解“同一个位置就是同一个历史事件”