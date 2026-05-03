# TAAC2026 Demo 数据分析

更新时间：2026-05-03  
数据文件：`demo_1000.parquet`

> 官方样例页在 `2026-04-10` 更新为 120 列 flat column layout。本文以下分析以新版 `TAAC2026/data_sample_1000` parquet 为准，不再沿用旧版嵌套 `feature struct` 读取方式。

## 1. 分析依据

本分析基于两类信息：

- 官方对数据的解释
- 本地 `demo_1000.parquet` 的实际统计结果

官方给出的核心说明是：

- 数据来源于真实广告日志，但已经完全匿名化
- 数据由两大部分组成：
  - 用户行为序列
  - 非序列多字段特征
- 行为序列包含事件及其 side information，例如：
  - `item_id`
  - `action_type`
  - `timestamp`
- 非序列多字段特征包含：
  - user features
  - item features
  - context features
  - cross features
- 所有稀疏特征都用匿名整数 ID 表示
- dense 特征用固定长度 float 向量表示
- 不提供原始文本、图片、URL 或任何 PII

需要特别注意：

- 官方也明确说，示例 JSON 只是参考
- 正式比赛数据可能对格式和内容做调整

因此，下文中我会区分：

- `官方确定信息`
- `基于 demo 数值模式的推断`

## 2. Demo 文件整体结构

### 2.1 基本规模

本地 demo 文件统计结果：

- 行数：`1000`
- 用户数：`1000`
- item 数：`837`
- 列数：`120`

说明：

- 在这份 demo 中，`1000` 行对应 `1000` 个不同用户
- 这意味着 demo 子集里“每个用户恰好出现一行”
- 但这不应被当成正式比赛全集的规律，只能视为 demo 样本特征

### 2.2 字段分组

根据实际 schema，可将 120 列分为：

- `5` 列 ID/标签字段
- `46` 列 `user_int_feats_*`
- `10` 列 `user_dense_feats_*`
- `14` 列 `item_int_feats_*`
- `45` 列 `domain_*_seq_*`

与官方解释的对应关系如下：

| Demo 结构 | 对应官方概念 |
|---|---|
| `domain_*_seq_*` | user behavior sequences |
| `user_int_feats_*` | user/context/cross 中的匿名稀疏特征 |
| `user_dense_feats_*` | dense user/cross embeddings |
| `item_int_feats_*` | item features 及部分匿名多字段特征 |
| `user_id/item_id/timestamp/label_*` | 样本主键与监督信息 |

注意：

- demo 里没有显式命名为 `context_features` 或 `cross_features` 的列
- 这不代表它们不存在
- 更合理的解释是：它们已经被吸收进匿名的 `user_int_feats_* / user_dense_feats_* / item_int_feats_*` 体系里

## 3. 一条样本在 demo 里代表什么

从字段结构上看，一条样本可以理解为：

- 当前用户：`user_id`
- 当前候选 item：`item_id`
- 当前时刻：`timestamp`
- 标签观测时刻：`label_time`
- 标签编码：`label_type`
- 用户静态和多字段特征：`user_int_feats_*`
- 用户 dense/cross 表示：`user_dense_feats_*`
- 当前候选 item 特征：`item_int_feats_*`
- 用户在多个行为域中的历史行为序列：`domain_*_seq_*`

因此，一条样本本质上是一个：

`(user, item, time)` 的监督样本

模型需要利用这个样本中的静态特征、dense 特征和长行为序列，去判断该 `user-item` 对在当前时刻的转化倾向。

## 4. 标签与时间字段分析

### 4.1 核心字段

ID/标签字段有：

- `user_id`
- `item_id`
- `label_type`
- `label_time`
- `timestamp`

### 4.2 标签分布

demo 统计结果：

- `label_type = 1`：`876`
- `label_type = 2`：`124`

结论：

- 标签明显不平衡
- 但公开资料没有明确写出 `1` 和 `2` 的业务含义
- 因此目前不能把 `1/2` 直接武断解释为“转化/未转化”

更稳妥的说法是：

- `label_type` 是样本监督标签编码
- 正式评测目标仍然是 conversion vs. non-conversion
- 但 demo 公开材料没有给出 `label_type` 的编码字典

### 4.3 时间关系

统计结果：

- `label_time - timestamp` 最小值：`2`
- 平均值：`228.458`
- 最大值：`832`

解释：

- 所有样本都满足 `label_time > timestamp`
- 说明样本先发生，再在之后某个时间点观测标签
- 这种结构与广告转化任务相符：先有候选曝光/决策时刻，再根据后续行为打标签

## 5. 非序列特征分析

## 5.1 `user_int_feats_*`

共有 `46` 列，类型包括：

- 标量 `BIGINT`
- 列表 `BIGINT[]`

这些列对应官方所说的匿名多字段稀疏特征，可能混合承载：

- 用户属性
- 上下文属性
- 部分 cross 特征

由于数据完全匿名化，无法恢复真实业务语义，例如：

- 年龄
- 性别
- 设备品牌
- 婚姻状态

这些都只能理解为“匿名 feature_id 的取值空间”，而不能直接映射回真实字段名。

### 5.2 `item_int_feats_*`

共有 `14` 列：

- `13` 列标量
- `1` 列列表

它们与官方给出的 item feature 示例一致，合理对应于：

- item 类别
- 广告主类型
- item 类型
- 其他匿名广告属性

但同样不能从数值上反推真实语义。

### 5.3 `user_dense_feats_*`

共有 `10` 列，均为 `FLOAT[]`。

维度统计如下：

- `user_dense_feats_61`：固定 `256`
- `user_dense_feats_62`：长度 `1~5`，均值 `2.27`
- `user_dense_feats_63`：长度 `1~11`，均值 `2.75`
- `user_dense_feats_64`：长度 `1~18`，均值 `4.11`
- `user_dense_feats_65`：长度 `1~49`，均值 `6.21`
- `user_dense_feats_66`：长度 `1~66`，均值 `7.81`
- `user_dense_feats_87`：固定 `320`
- `user_dense_feats_89`：固定 `10`
- `user_dense_feats_90`：固定 `10`
- `user_dense_feats_91`：固定 `10`

这说明 demo 中同时存在两类 dense 特征：

- 固定维度 embedding
- 与多值离散特征配对的 list 形式 dense 表示

### 5.4 同号 int/dense 配对关系

官方说明中提到：

> 当 `user_int_feats_{fid}` 与 `user_dense_feats_{fid}` 共享相同 fid 时，它们会对齐并共同描述同一实体或信号。

本地统计支持这一点。

例如：

- `user_int_feats_62` 与 `user_dense_feats_62`
- `user_int_feats_63` 与 `user_dense_feats_63`
- `user_int_feats_64` 与 `user_dense_feats_64`
- `user_int_feats_65` 与 `user_dense_feats_65`
- `user_int_feats_66` 与 `user_dense_feats_66`
- `user_int_feats_89` 与 `user_dense_feats_89`
- `user_int_feats_90` 与 `user_dense_feats_90`
- `user_int_feats_91` 与 `user_dense_feats_91`

这些配对字段的观察结论：

- 它们的空值位置一致
- 非空时长度通常一致
- 例如 `89/90/91` 都是长度固定为 `10`

这很像：

- 一组匿名 ID 序列
- 对应的一组 dense 向量表示

从官方示例来看，这类特征很可能对应：

- user embedding
- cross embedding
- 其他已预编码的 dense 表示

## 6. 行为序列分析

### 6.1 序列域划分

demo 中的行为序列共有 `45` 列，分成四个域：

- `domain_a_seq_{38-46}`：`9` 列
- `domain_b_seq_{67-79,88}`：`14` 列
- `domain_c_seq_{27-37,47}`：`12` 列
- `domain_d_seq_{17-26}`：`10` 列

这与官方描述完全一致：

- 行为序列不是单列
- 而是“事件流 + side information”并行展开成多列

### 6.2 序列长度

对各域首列做统计：

- `domain_a_seq_38`：平均长度 `704.6`，最大 `1888`
- `domain_b_seq_67`：平均长度 `577.7`，最大 `1952`
- `domain_c_seq_27`：平均长度 `450.3`，最大 `3894`
- `domain_d_seq_17`：平均长度 `1195.5`，最大 `3951`

结论：

- 序列普遍很长
- 这不是简单 tabular 任务，而是显著的长序列推荐问题
- 长序列压缩与高效建模一定是关键问题

### 6.3 同域列之间的长度对齐

对同一 domain 内不同列做长度一致性检查后发现：

- `domain_c` 内几乎 `100%` 对齐
- `domain_a`、`domain_b` 内约 `99%` 对齐
- `domain_d` 内约 `92%` 对齐

这说明：

- 同一 domain 内多列大概率描述的是同一事件序列的不同侧信息
- 这与官方的 `item_id + action_type + timestamp + side information` 结构高度一致

换句话说：

一个 domain 更像是一张“按时间排序的事件表”，只是被展开成多列 list。

### 6.4 可较可靠识别出的序列字段类型

虽然所有字段匿名化，但某些列可以依据数值分布做相对可靠的模式识别。

#### 6.4.1 很像时间戳的列

下列列的元素值都在 `17xxxxxxxx` 附近，明显是 Unix 时间戳：

- `domain_a_seq_39`
- `domain_b_seq_67`
- `domain_c_seq_27`
- `domain_d_seq_26`

这与官方序列示例中的 `timestamp` 一致。

#### 6.4.2 很像行为类型的列

下列列的取值范围很小，像离散行为编码：

- `domain_d_seq_17`：范围 `1~4`
- `domain_c_seq_32`：范围 `1~6`
- `domain_c_seq_33`：范围 `1~3`
- `domain_d_seq_25`：范围 `0~14`
- `domain_a_seq_40`：范围 `0~18`

其中：

- `domain_d_seq_17` 最像官方示例中的 `action_type`
- 因为官方示例里行为类型就是一个小范围整数，并且示例中出现了 `1/2/3/4`

但需要强调：

- 这仍然是基于值域的推断
- 不是官方明确公布的字段语义

#### 6.4.3 很像 item_id 或事件实体 ID 的列

某些序列列包含大范围匿名整数，明显像 item 或事件实体 ID：

- `domain_b_seq_69`
- `domain_c_seq_47`
- `domain_d_seq_23`
- `domain_a_seq_38`

其中：

- `domain_b_seq_69` 和 `domain_c_seq_47` 的数值范围最大
- 很像事件中的匿名对象 ID

这些列非常可能承担类似官方示例中 `item_id` 的角色，或者是与 item 强相关的匿名实体 ID。

### 6.5 对四个 domain 的合理解释

基于官方说明和数值模式，最合理的解释是：

- 每个 `domain_x` 代表一个行为域
- 每个域中都包含：
  - 事件主对象 ID
  - 事件时间戳
  - 行为类型
  - 若干 side information

但目前不能知道：

- `domain_a/b/c/d` 分别对应什么业务域
- 哪个域是曝光、点击、转化还是其他业务行为域

因此更稳妥的写法是：

- `domain_a/b/c/d` 是四类匿名行为域
- 域内多列共同表示用户历史行为事件流

## 7. 缺失值与数据质量观察

### 7.1 各组空值情况

总空值单元统计：

- `id_label`：`0`
- `user_int`：`13006`
- `user_dense`：`989`
- `item_int`：`2955`
- `domain_seq`：`1037`

说明：

- ID 与标签字段完整无缺失
- 非序列匿名特征存在一定空值
- 序列列整体缺失不算重，但部分列存在整列式缺失模式

### 7.2 对建模的启发

这意味着后续建模时必须考虑：

- null bucket
- missing embedding
- 非空对齐规则
- list 列为空时的默认处理

## 8. 从官网说明回看 demo 数据

结合官网解释后，demo 数据可以被理解成如下结构：

### 8.1 用户行为序列部分

官方说：

- 行为序列由事件组成
- 每个事件带有 `item_id / action_type / timestamp / side info`

demo 中对应表现为：

- `domain_a/b/c/d_seq_*`
- 同域列大多长度对齐
- 其中已能明确识别出时间戳列和疑似行为类型列

因此可以认为：

demo 已经把官方 JSON 风格的事件序列，压平成了多列并行 list 表示。

### 8.2 非序列多字段特征部分

官方说：

- 多字段特征包括 user/item/context/cross

demo 中对应表现为：

- `user_int_feats_*`
- `user_dense_feats_*`
- `item_int_feats_*`

虽然没有显式 `context_*` 和 `cross_*` 命名，但从结构上看，它们大概率已被并入匿名特征组。

### 8.3 Dense 向量部分

官方说：

- dense 特征以 fixed-length float vectors 提供

demo 中对应表现为：

- `user_dense_feats_61 = 256 维`
- `user_dense_feats_87 = 320 维`
- `user_dense_feats_89/90/91 = 10 维`

这与官方描述高度一致。

## 9. 对后续建模的启发

从 demo 角度看，这份数据对模型提出了几个非常明确的要求。

### 9.1 这是“序列 + 多字段”的统一建模问题

不能只把它当成：

- 序列模型题
- 或 tabular 模型题

更准确地说，它是：

- 多域长序列
- 多字段匿名稀疏特征
- dense embedding
- 候选 item 特征

共同组成的统一推荐建模问题。

### 9.2 长序列压缩一定重要

因为：

- 平均序列长度非常长
- 最大长度接近 `4000`

如果直接全量做高复杂度交互：

- 训练成本高
- 推理时延很难满足比赛约束

因此后续一定需要：

- 截断
- 采样
- 分层池化
- item-aware 历史聚合

### 9.3 同域列应该联合编码

由于同域内多列高度对齐，它们不应被独立看作无关特征，而更应该被理解为：

- 同一事件序列的不同字段

所以合理处理方式更像：

- 先按事件组装
- 再做序列建模

而不是逐列各自 pooling 后简单拼接。

### 9.4 非序列特征里可能混有上下文和 cross 信号

即使 demo 没有直接写出 `context_features` 或 `cross_features`，也不能忽略这部分信息。

更合理的做法是：

- 将所有非序列匿名特征统一纳入多字段输入层
- 再由模型自行学习哪些是用户属性、哪些更像上下文、哪些更像 cross signal

## 10. 当前能得出的结论

基于官网解释和本地 demo 实际统计，可以得出以下较稳妥的结论：

1. `demo_1000.parquet` 已经是对官方“事件序列 + 多字段特征”结构的扁平化实现。
2. `domain_a/b/c/d_seq_*` 是四类匿名行为域，每个域内部大概率由“事件主 ID + timestamp + action_type + side info”构成。
3. `user_int_feats_* / item_int_feats_* / user_dense_feats_*` 共同承载了 user/item/context/cross 等非序列多字段特征。
4. 数据匿名化程度很高，不能也不应该尝试把每个 `fid` 反解成真实业务字段。
5. 从数值模式上，demo 已经足够说明正式比赛是一个典型的：
   - 长序列推荐
   - 多字段统一建模
   - 稀疏 ID 与 dense embedding 混合输入
   的工业转化预测问题。

## 11. 分析边界

本报告中以下内容是明确不能下结论的：

- `label_type = 1/2` 的精确业务定义
- `domain_a/b/c/d` 的真实业务含义
- 每个 `feature_id` 的真实中文字段名
- 哪个匿名列一定对应曝光、点击、转化

这些都超出了公开资料所能支持的范围。

因此，后续实验应建立在：

- 结构理解
- 统计规律
- 序列对齐关系

而不是建立在对匿名字段的人为业务猜测之上。
