# HyFormer 在当前 TAAC 数据集上的复现技术设计

更新时间：2026-04-16

参考资料：
- 本地论文：[document/paper/HyFormer_2601.12681.pdf](/c:/Users/Admin/wangbei/Project/tengcent-ad/document/paper/HyFormer_2601.12681.pdf)
- arXiv 摘要页：https://arxiv.org/abs/2601.12681

## 1. 目标与范围

本文档的目标不是立即开始编码，而是先回答三个问题：

1. `HyFormer` 论文到底提出了什么，哪些部分是核心创新，哪些部分是工业化增强。
2. 当前仓库和 TAAC demo 数据，能否承载该方法，差距在哪里。
3. 如果在当前工程中复现，应该怎样做成一个“可跑、可验、可迭代”的版本。

本次讨论后的**首个复现目标**定义为：

- 在当前仓库中实现一个 `HyFormer-TAAC` 模型版本。
- 保留论文最核心的“`Query Decoding + Query Boosting` 交替堆叠”思想。
- 支持当前匿名多域序列数据与非序列特征联合建模。
- 能在本地数据上完成训练、验证、导出结果。

本次讨论后的**非目标**定义为：

- 不追求 1:1 复刻论文中的字节工业训练系统。
- 不在第一版中复刻 GPU Pooling、Async AllReduce、在线 Serving 优化。
- 不承诺在 `demo_1000.parquet` 上得到论文量级收益；第一版更重视“结构正确、训练闭环正确、接口正确”。

## 2. 论文核心理解

## 2.1 论文要解决的问题

HyFormer 的出发点是批评工业推荐里常见的两阶段范式：

`长序列建模 -> 压缩成少量序列 token -> 再与非序列特征做交互`

论文认为这个范式有三个根本问题：

1. 序列压缩时使用的 query 太弱，通常只来自候选 item 或极少量全局信息。
2. 序列 token 与异构非序列特征只在后面做晚融合，交互太浅。
3. 模型扩深、扩参后，计算主要加在“分离模块”上，而不是加在“联合表示”上，导致 scaling 效率不高。

HyFormer 的核心思路是：

- 不再把“序列建模”和“特征交互”看成两个串行阶段。
- 而是把它们组织成一个交替迭代过程：
  - 先用全局 query 去解码长序列。
  - 再用轻量 token mixing 强化 query 之间以及 query 与异构特征之间的交互。
  - 然后把增强后的 query 再送回下一层继续解码序列。

换句话说，论文把原来的单向信息流：

`sequence -> compressed token -> feature interaction`

改成了双向共演化的信息流：

`global queries <-> long sequences`

## 2.2 HyFormer 的结构拆解

基于论文正文，可将 HyFormer 拆成 5 个关键模块。

### A. 输入 tokenization

论文沿用 RankMixer 一类方法的 token 化思路，但强调在业务特征语义清晰时更适合按语义分组，而不是无脑 flatten 后均匀切块。

对我们当前数据，最自然的分组就是：

- 非序列特征：
  - `user_int_feats_*`
  - `user_dense_feats_*`
  - `item_int_feats_*`
  - 派生时间特征
- 序列特征：
  - `domain_a_seq_*`
  - `domain_b_seq_*`
  - `domain_c_seq_*`
  - `domain_d_seq_*`

### B. Query Generation

论文的 query 不是只从候选 item 来，而是来自更丰富的全局上下文。正文公式给出的主干是：

- 所有非序列特征 embedding
- 序列的 pooling summary
- 论文消融文字还提到原始 target features 也是 query 来源之一

然后通过轻量 MLP 生成多个 `global tokens / semantic queries`。

核心不是“生成 1 个 query”，而是“生成多个 query”，并让它们在后续层里不断被更新。

### C. Query Decoding

这是 HyFormer 的第一根主干。

每一层中，query 通过 cross-attention 去读取长序列的 layer-wise key/value 表示：

- `Q`：当前层 query tokens
- `K/V`：该层序列编码器输出的 key/value

论文支持三类序列编码方式：

1. Full Transformer
2. LONGER-style efficient encoding
3. 更轻量的 decoder-style feed-forward encoding

对工业长序列场景，论文重点强调 LONGER 风格的高效方案。

### D. Query Boosting

这是 HyFormer 的第二根主干，也是论文区别于“只是 unified transformer”的关键。

在一层 query 读完序列后，论文不会直接把这些 query 丢给下一层，而是先做一层轻量的 token mixing：

- 输入是 `[decoded queries + non-sequential tokens]`
- 操作是 RankMixer/MLP-Mixer 风格的 token mixing
- 输出是增强后的 query

这个模块的本质是：

- 让 query 之间能交互
- 让 query 与静态异构特征做更深交互
- 再把增强后的 query 用作下一层的序列解码器输入

### E. Multi-Sequence Modeling

论文没有把所有序列粗暴 merge 成一个大序列，而是：

- 每个行为序列独立解码
- 每个序列有各自的一组 query
- 跨序列交互延后到 query-level mixing 完成

论文消融表明，直接 merge sequence 会比独立建模更差。

这点和我们当前 TAAC 数据非常匹配，因为我们天然就有 4 个匿名行为域。

## 2.3 论文中最值得复现的部分

如果只保留最核心创新，优先级应为：

1. 多 query 的生成方式，而不是单 query 序列压缩。
2. `Query Decoding -> Query Boosting` 交替堆叠。
3. 多序列分开编码、在 query 层交互，而不是先 merge。
4. 轻量 interaction branch，而不是把所有 token 统一塞进标准 self-attention。

第一版可以不复刻的部分：

1. GPU Pooling
2. Async AllReduce
3. 论文中的超大规模工业训练技巧
4. 在线 A/B 指标与部署侧优化

## 3. 当前仓库与数据集现状

## 3.1 当前工程接口

当前仓库是一个很轻量的训练框架，核心约束如下：

- 统一样本结构：`Sample`
- 统一模型接口：`fit / predict_one / to_artifact`
- 统一训练入口：`python train.py --config ...`

当前已有模型是：

- `constant_prior`
- `item_prior`

也就是说，仓库现在更像“可插拔基座”，还没有真正的深度学习训练栈。

## 3.2 当前 demo 数据结构

对 `data/demo_1000.parquet` 的检查结果如下：

- 样本数：1000
- 列数：120
- 列分组：
  - identity：5
  - `user_int`：46
  - `user_dense`：10
  - `item_int`：14
  - sequence：45
- 4 个序列域：
  - `domain_a`：9 列
  - `domain_b`：14 列
  - `domain_c`：12 列
  - `domain_d`：10 列

标签分布：

- `label_type = 1`：876
- `label_type = 2`：124

当前仓库已有一次烟雾测试产物使用了：

- `positive_labels = [1]`

但这仍然只能算“暂时假设”，不是比赛语义上的最终确认。

## 3.3 与 HyFormer 相关的重要数据特征

### A. 当前样本就是“多域序列 + 异构非序列特征”

这和 HyFormer 的适用场景高度一致。

### B. 序列很长，而且不同域长度差异大

在 1000 条 demo 样本上的观察：

- `domain_a` 某时间列平均长度约 `701`
- `domain_b` 某时间列平均长度约 `571`
- `domain_c` 某时间列平均长度约 `449`
- `domain_d` 某时间列平均长度约 `1100`

最大长度分别可达：

- `domain_a`：1888
- `domain_b`：1952
- `domain_c`：3894
- `domain_d`：3951

这意味着：

- 全量 self-attention 不现实
- 必须有截断、压缩或高效 cross-attention 机制

### C. 非序列特征并不全是简单标量

当前数据中存在：

- 标量离散特征
- 变长离散列表特征，例如 `user_int_feats_15`
- 高维 dense 向量，例如 `user_dense_feats_61` 长度约 256，`user_dense_feats_87` 长度约 320
- 一些较短 dense 列表，例如长度约 2 到 10 的浮点向量

这意味着：

- 必须先构建一层“统一特征编码器”
- 不能直接把原始 `Sample` 生硬喂给 HyFormer 模型

### D. 序列内部看起来已经按时间倒序组织

例如：

- `domain_a_seq_39`
- `domain_b_seq_67`
- `domain_c_seq_27`
- `domain_d_seq_26`

这些列的前几个值呈现明显递减时间戳模式，说明每个域内部大概率已经按“最近到最远”排列。

这对第一版复现很有帮助：

- 我们可以默认从序列头部截取最近 `K` 个行为
- 不需要先做复杂重排

### E. demo 数据本身不足以代表最终训练场景

当前 `demo_1000.parquet` 中：

- `unique_users = 1000`
- `rows = 1000`

也就是说，demo 里基本接近“一行一个用户”的观察粒度。这对深度推荐模型非常不友好，原因是：

- 用户级重复样本太少
- 很难稳定学习 user embedding 泛化能力
- 离线 AUC 只适合做功能验证，不适合做最终效果判断

因此，第一版复现的目标应该是：

- 在 demo 上打通训练闭环与模型结构
- 在更大数据上再做真实效果评估

## 4. 复现策略总览

## 4.1 总体思路

建议实现一个面向当前仓库的 `HyFormer-TAAC`，而不是直接照搬论文工业版。

核心原则：

1. 论文结构尽量保真。
2. 对当前匿名数据做必要适配。
3. 对现有轻量框架做最小侵入式改造。

建议的总体结构如下：

```text
Sample
  -> Feature Encoder
     -> Non-seq tokens
     -> Domain-specific sequence event tokens
     -> Candidate token / time features
  -> Query Generator
     -> per-domain global queries
  -> Stacked HyFormer Blocks
     -> Query Decoding (per-domain cross attention)
     -> Query Boosting (token mixer)
  -> Prediction Head
     -> score
```

## 4.2 第一版复现边界

第一版默认采用“论文思想保真 + 工程复杂度受控”的路线：

- 保留：
  - 多 query
  - per-domain sequence encoding
  - cross-attention query decoding
  - query boosting
  - 多层交替堆叠
- 简化：
  - 不做工业级 GPU pooling
  - 不做异步梯度聚合
  - 不做上千维超大 embedding 宽度
  - 不做严格线上 serving 约束

## 5. 模型设计

## 5.1 特征编码层设计

这部分是当前仓库复现成功与否的关键。

### 5.1.1 非序列特征编码

建议把非序列特征拆成 4 类处理：

1. 标量离散特征
   - 如大多数 `user_int_feats_*`、`item_int_feats_*`
   - 方案：`field-wise embedding`

2. 多值离散列表特征
   - 如 `user_int_feats_15`
   - 方案：对列表内 ID embedding 后做 `mean/sum pooling`

3. 高维 dense 向量
   - 如 `user_dense_feats_61`、`user_dense_feats_87`
   - 方案：`LayerNorm + Linear projection -> d_model`

4. 时间特征
   - `timestamp`
   - `label_time`
   - 以及后续可派生的 hour/day/age-delta
   - 方案：连续值归一化 + bucket embedding + MLP

输出形式建议统一成 `non_seq_tokens: [T_ns, d_model]`。

### 5.1.2 候选 item / target token

论文里 query 和原始 target feature 有强关系。

因此建议显式构造一个 `candidate token`，由以下部分组成：

- `item_id`
- `item_int_feats_*`
- 当前样本时间特征

这个 token 将参与：

- query generation
- query boosting
- 最终 prediction head

### 5.1.3 序列事件编码

对每个 `domain_x`，将同位置的多个 `domain_x_seq_*[i]` 视作一个事件的多字段描述。

单个事件 token 的构成建议为：

- 该位置所有离散字段 embedding 的求和/拼接后投影
- 时间型字段转为相对时间特征再编码
- 可选加入 position encoding

输出形式：

- `domain_a_events: [L_a, d_model]`
- `domain_b_events: [L_b, d_model]`
- `domain_c_events: [L_c, d_model]`
- `domain_d_events: [L_d, d_model]`

### 5.1.4 时间字段识别策略

由于字段匿名，第一版不能依赖人工语义字典，建议采用启发式规则识别时间列：

- 若序列列值接近 Unix 时间戳范围，且整体近似单调递减，则视为时间列
- 时间列不走普通 ID embedding
- 改为：
  - `delta = sample.timestamp - seq_ts`
  - `log1p(delta)` 或 bucketize

这是必要适配。否则把时间戳当作离散 ID embedding，会明显浪费表达能力。

## 5.2 序列编码器设计

论文支持多种序列编码方式。考虑当前数据与工程复杂度，建议第一版提供两档：

### 档位 A：`light` 调试版

- 不对序列做完整 self-attention
- 仅做：
  - event projection
  - position / time encoding
  - 轻量 FFN

作用：

- 先验证整个 HyFormer 框架是否跑通
- 适合 `demo_1000` 和 CPU/小显存调试

### 档位 B：`longer_like` 主复现版

- 参考论文的 LONGER-style efficient encoding
- 使用一小组短 query / latent tokens 与长序列做 cross-attention
- 输出层级化的 `K_l / V_l`

作用：

- 在不做 full self-attention 的前提下，尽量贴近论文主设定
- 更适合后续真实训练

默认建议：

- 第一轮联调先用 `light`
- 结构验证完成后切到 `longer_like`

## 5.3 Query Generation 设计

针对当前数据，建议 query 的输入来源为：

1. `candidate token`
2. 全部非序列 token 的 pooled summary
3. 每个 domain 序列的 pooled summary
4. 可选的关键非序列 token 直连

建议为每个域生成独立 query：

```text
global_context
  -> query_mlp_domain_a -> N_a queries
  -> query_mlp_domain_b -> N_b queries
  -> query_mlp_domain_c -> N_c queries
  -> query_mlp_domain_d -> N_d queries
```

这样可以与论文的 multi-sequence 设计保持一致。

默认超参数建议：

- 每个域 `num_queries = 2~4`
- `d_model = 64/128`
- `num_layers = 2~4`

## 5.4 Query Decoding 设计

每一层对每个域单独做 cross-attention：

```text
Q_domain^(l-1) x K_domain^(l), V_domain^(l)
  -> decoded_Q_domain^(l)
```

这样做的好处：

- 每个域保留自己的序列语义
- 不强迫 4 个域共享完全一致的 side information 对齐方式
- 更符合论文“先各自读序列，后在 query 层交互”的思想

## 5.5 Query Boosting 设计

建议把所有域的 decoded queries 与关键非序列 token 拼接起来做 token mixing：

```text
[Q_a, Q_b, Q_c, Q_d, candidate_token, selected_nonseq_tokens]
  -> token mixer
  -> boosted queries
```

第一版建议使用轻量 MLP-Mixer / RankMixer 风格结构：

- token-mixing MLP
- per-token FFN
- residual + layernorm

而不建议第一版直接改成 full self-attention，因为那会偏离论文的主要设计判断。

## 5.6 最终预测头

建议从以下信息中汇聚：

- 各域最终 query 的 mean/max/attention pooling
- `candidate token`
- 全局非序列 summary

然后接一个小型 MLP 输出二分类分数。

loss 采用：

- `BCEWithLogitsLoss`

离线指标：

- 当前框架已有 `AUC`

## 6. 与现有仓库的集成方案

## 6.1 最小侵入式改造路线

建议保留现有训练入口和模型注册机制，只在 `taac_framework` 内新增深度模型所需模块。

建议新增文件：

```text
taac_framework/
  models/
    hyformer.py
  nn/
    hyformer_modules.py
    token_mixer.py
    sequence_encoder.py
  features/
    tensorizer.py
    batching.py
```

其中职责建议如下：

- `models/hyformer.py`
  - 对接 `BaseModel`
  - 管理训练、预测、artifact 导出

- `features/tensorizer.py`
  - `Sample -> tensor dict`
  - 处理 padding、mask、truncation、time feature

- `features/batching.py`
  - `collate_fn`
  - 组 batch 与 mask

- `nn/sequence_encoder.py`
  - `light`
  - `longer_like`

- `nn/token_mixer.py`
  - query boosting

- `nn/hyformer_modules.py`
  - query generator
  - hyformer block
  - prediction head

## 6.2 训练接口设计

当前框架只有 `fit(samples)` 与 `predict_one(sample)`，因此建议：

- `fit(samples)` 内部自行完成：
  - train/val tensorization
  - DataLoader
  - PyTorch 训练循环
  - best checkpoint 保留

- `predict_one(sample)`：
  - 调用同一套 tensorizer
  - 单样本前向推理

这样可以最大程度兼容现有框架，而不用先重写整个 trainer。

## 6.3 配置设计

建议直接沿用现有 `model.params` 作为深度模型参数入口，避免大改 config schema。

建议新增类似配置：

```json
{
  "model": {
    "name": "hyformer",
    "params": {
      "seed": 42,
      "positive_label_hint": 1,
      "d_model": 128,
      "num_heads": 4,
      "num_layers": 3,
      "dropout": 0.1,
      "num_queries_per_domain": 3,
      "seq_encoder_type": "light",
      "domain_max_len": {
        "domain_a": 256,
        "domain_b": 256,
        "domain_c": 256,
        "domain_d": 512
      },
      "training": {
        "batch_size": 16,
        "epochs": 3,
        "lr": 0.001,
        "weight_decay": 0.0001
      }
    }
  }
}
```

说明：

- 第一版不强制修改 `ExperimentConfig`
- 深度模型专属参数都放在 `model.params`

## 7. 分阶段实施计划

## Phase 0：确认前置假设

目标：

- 确认正类标签映射
- 确认是否只基于 demo 联调，还是同时准备真实大数据路径

输出：

- 最终版设计文档

## Phase 1：数据编码层

目标：

- 完成 `Sample -> batch tensor` 的统一转换
- 解决变长列表、padding、mask、时间列编码

验收标准：

- 单 batch 能稳定输出
- 4 个域序列长度、mask、非序列 token 维度都正确

## Phase 2：HyFormer 主体前向

目标：

- 完成 query generation
- 完成 per-domain query decoding
- 完成 query boosting
- 完成 prediction head

验收标准：

- 前向不报错
- 在小 batch 上 loss 能正常下降

## Phase 3：训练闭环接入当前框架

目标：

- 模型注册到 `MODEL_REGISTRY`
- `train.py` 可直接运行
- 导出 metadata / predictions

验收标准：

- `python train.py --config ...` 可成功执行
- 产出完整 artifact

## Phase 4：最小可用验证

目标：

- 在 `demo_1000` 上完成训练
- 检查模型是否具备过拟合能力

验收标准：

- 小样本可明显过拟合
- 整体训练与验证 AUC 有合理数值输出

## Phase 5：增强到更贴近论文

目标：

- 接入 `longer_like` 序列编码器
- 做 query 数量、截断长度、domain 独立/merge 的消融

验收标准：

- 至少完成 2 到 3 组结构消融
- 能验证设计选择是否符合论文趋势

## 8. 关键风险与应对

## 风险 1：标签映射不确定

现状：

- 当前 demo 中 `1/2` 哪个是正类没有比赛级最终确认
- 现有烟雾测试采用了 `positive_labels=[1]`

应对：

- 第一版代码允许配置切换
- 训练前先跑两版 smoke test，对比 AUC 与先验分布

## 风险 2：demo 数据太小，不适合判断深度模型优劣

现状：

- 只有 1000 条
- 基本接近一行一个用户

应对：

- 用 demo 做结构联调
- 用更大数据再做效果判断

## 风险 3：匿名字段语义不完整

现状：

- 不知道每个 `seq_*` 的真实业务语义

应对：

- 采用结构化建模而不是业务反解建模
- 时间列用启发式识别
- 其他匿名离散列按 field-wise embedding 处理

## 风险 4：当前切分方式不严谨

现状：

- 当前 trainer 按行号切 train/val/test
- demo 的 `timestamp` 并不全局单调

应对：

- 第一版先沿用现有切分打通闭环
- 第二版增加显式 split 策略：
  - random split
  - timestamp split
  - group/user-aware split

## 风险 5：长序列显存压力

现状：

- 某些域最长接近 4k

应对：

- 第一版默认截断
- 第二版上 `longer_like`
- 只在确实需要时再继续做缓存或稀疏优化

## 9. 建议的讨论确认项

开始正式复现前，建议先确认以下 4 项：

1. 第一版是否接受以 `positive_labels = [1]` 作为临时默认假设。
2. 第一版是否只在 `demo_1000.parquet` 上完成结构联调。
3. 第一版序列编码器是否采用 `light`，待跑通后再升级到 `longer_like`。
4. 是否接受第一版先保留现有 trainer 切分方式，把更严格的时间切分放到第二轮。

## 10. 结论

HyFormer 非常适合当前 TAAC 数据的结构特征，因为这份数据天然就是：

- 异构非序列特征
- 多域长行为序列
- 需要统一建模而不是简单晚融合

但要把它落到当前仓库里，真正的难点不是“写一个 Transformer”，而是：

1. 先做好统一的特征编码层。
2. 用可控复杂度实现 `Query Decoding + Query Boosting` 主干。
3. 在当前轻量框架下接出一个完整训练闭环。

因此，推荐的执行顺序是：

- 先确认本文档中的边界与取舍。
- 确认后按 `Phase 1 -> Phase 5` 逐步推进。
- 第一轮以“可跑通、可验证、结构正确”为核心。
- 第二轮再追求更贴近论文的高效序列编码与更严谨评估。
