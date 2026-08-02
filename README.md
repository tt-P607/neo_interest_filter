# Neo-Interest-Filter (NIF)

为 [Neo-Default-Chatter (NDFC)](../neo_default_chatter) 提供语义兴趣值消息过滤能力的独立插件。通过订阅 NDFC 的 `neo_default_chatter:preprocess` 事件接入，不修改 NDFC 任何代码。

## 功能

- **兴趣值初筛**：订阅 `neo_default_chatter:preprocess` 事件，在概率直通门之后、sub_agent 判定之前执行兴趣值过滤。
- **二维兴趣值计算**：`总分 = 语义分 × semantic_weight + 提及分 × mentioned_weight`，上限 1.0。
  - 语义分：由本地语义兴趣度模型（TF-IDF + 逻辑回归）对消息文本评分，仅纯文本消息计算，非文本消息返回中立值 0.5。
  - 提及分：私聊 / 被 @ / 被回复为强提及；文本命中昵称或别名为弱提及。
- **阈值动态调整**：连续不回复时逐步降低回复阈值；回复后激活连续对话 boost，阈值降低并随时间衰减。
- **语义模型自训练**：内置完整训练管线（LLM 标注 + TF-IDF + 逻辑回归），支持保存、后台自动训练、运行时热加载。
- **回复后 boost 标记**：订阅框架 `AFTER_ACTION_CALL` 事件，`send_text` 成功后标记已回复，供下一轮兴趣值计算重置 boost 状态。

## 决策流程

NIF 在 NDFC 的 `:preprocess` 事件链中位于概率直通门（weight=1）之后、sub_agent 判定（weight=0）之前。决策逻辑：

| 场景 | NIF 行为 |
|------|---------|
| 兴趣值未达标 | 拦截（`proceed=False` + STOP），主会话进入等待，不回复本轮 |
| 兴趣值达标 + NDFC sub_agent 开启 | 放行（`proceed=False` + SUCCESS），交给 sub_agent 二次判定 |
| 兴趣值达标 + NDFC sub_agent 关闭 | 直接放行（`proceed=True` + STOP）给主会话 |
| 私聊 | 直接放行（`proceed=True` + STOP） |
| 兴趣值过滤未启用 | 放行（SUCCESS），不干预 |

> NDFC sub_agent 是否启用由 NDFC 自身配置 `[plugin.preprocess_sub_agent] enabled` 控制；NIF 从事件参数中读取该状态以决定兴趣值达标后的去向。

## 组件清单

| 组件 | 类型 | 说明 |
|------|------|------|
| `neo_interest_filter:event_handler:interest_filter` | EventHandler | 订阅 `neo_default_chatter:preprocess`，执行兴趣值初筛 |
| `neo_interest_filter:event_handler:reply_boost` | EventHandler | 订阅 `EventType.AFTER_ACTION_CALL`，`send_text` 成功后标记已回复 |

## 安装与启用

1. 确认 `neo_default_chatter` 已启用（本插件 `dependencies.plugins` 声明依赖）。
2. 启用本插件：

```toml
# config/plugins/neo_interest_filter/config.toml
[plugin]
enabled = true
enable_interest_filter = true
```

3. 首次启动时，若 `data/neo_interest_filter/models/` 下没有模型，插件会在后台自动训练（需要 LLM 标注，消耗 token，配置见 `[plugin.semantic_training]`）。

## 配置说明

```toml
[plugin]
enabled = true                       # 是否启用本插件
enable_interest_filter = true        # 是否启用兴趣值过滤
enable_post_reply_boost = true       # 回复后连续对话阈值降低

[plugin.interest]
reply_threshold = 0.72               # 回复阈值
action_threshold = 0.55              # 非回复动作阈值
semantic_weight = 0.6                # 语义分权重
mentioned_weight = 0.4               # 提及分权重
strong_mention_score = 2.0           # 强提及分
weak_mention_score = 0.8             # 弱提及分
no_reply_threshold_adjustment = 0.02 # 连续不回复时每次阈值降低量
max_no_reply_count = 5               # 不回复计数上限
reply_cooldown_reduction = 2         # 回复后不回复计数减少量
post_reply_threshold_reduction = 0.2 # 回复后初始阈值降低值
post_reply_boost_max_count = 5       # 回复后 boost 持续轮数
post_reply_boost_decay_rate = 0.8    # 回复后 boost 衰减率

[plugin.semantic_training]
training_model_name = "utils"        # LLM 标注用模型任务名
training_days = 7                    # 采样最近 N 天消息
training_max_samples = 1000          # 最大采样数
training_batch_size = 50             # LLM 批量标注每批条数
keyword_iterations = 3               # 关键词生成迭代次数
min_train_interval_hours = 720       # 最小训练间隔（小时）

[plugin.storage]
data_dir = "data/neo_interest_filter"  # 独立数据目录（模型 + 数据集）
```

## 数据目录

```
data/neo_interest_filter/
├── datasets/        # 训练数据集（LLM 标注产物）
└── models/          # 训练模型（semantic_interest_latest.pkl 为最新）
```

模型为 joblib 序列化，包含 TF-IDF 向量化器与逻辑回归分类器；运行时优先使用 FastScorer（token→weight 融合）加速推理。模型文件由本插件自训自用，数据与模型均存放在插件独立目录中。

## 验证方法

1. 启动应用，观察日志出现 `neo_interest_filter` 相关输出：
   - `[语义训练] 已启动后台自动训练任务`（首次无模型时）
   - `[兴趣值过滤] 拦截/放行 stream=...`（收到群聊消息时）
2. 群聊中发一条与 bot 无关的闲聊（不 @、不含昵称）→ 预期 bot 不回复，日志显示 `兴趣值未达标`。
3. 群聊中发一条 @bot 或含昵称的消息 → 预期 bot 回复，日志显示 `兴趣值达标`（若 NDFC sub_agent 开启，会继续显示 `子代理判定`）。

## 测试

```bash
pytest test/plugins/neo_interest_filter
```
