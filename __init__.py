"""Neo-Interest-Filter (NIF) 插件。

为 Neo-Default-Chatter (NDFC) 提供语义兴趣值消息过滤能力。

- 通过订阅 ``neo_default_chatter:preprocess`` 事件，在概率直通门之后、sub_agent 判定之前
  执行兴趣值初筛：未达标拦截；达标后视 NDFC sub_agent 是否启用，交给其二次判定或直接放行。
- 通过订阅框架 ``AFTER_ACTION_CALL`` 事件，在 ``send_text`` 成功后标记已回复，
  供兴趣值计算器在下一轮重置连续对话 boost 状态。
- 自包含语义兴趣模型：训练（LLM 标注 + TF-IDF + 逻辑回归）、保存、后台自动训练、
  运行时热加载全部内置，数据与模型存放在插件独立目录。
"""
