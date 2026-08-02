"""Neo-Interest-Filter 事件处理器集合。

- :class:`InterestFilterHandler`：订阅 NDFC ``:preprocess`` 事件，执行兴趣值初筛。
- :class:`ReplyBoostHandler`：订阅框架 ``AFTER_ACTION_CALL`` 事件，在 ``send_text``
  成功后标记「已回复」，供兴趣值计算器在下一轮重置 boost 状态。
"""

from __future__ import annotations

from typing import Any

from src.app.plugin_system.api import stream_api
from src.app.plugin_system.api.log_api import get_logger
from src.app.plugin_system.base import BaseEventHandler
from src.app.plugin_system.types import ChatStream, Message
from src.core.components.types import EventType
from src.kernel.event import EventDecision

from .config import NeoInterestFilterConfig

logger = get_logger("neo_interest_filter.handlers")

#: NDFC 预处理事件名（StrEnum 的 str() 即完整事件名）。
_PREPROCESS_EVENT = "neo_default_chatter:preprocess"

#: 本插件在 preprocess 事件链中的权重。NDFC 内置：private=2、probability=1、sub_agent=0。
#: 使用 weight=1 与 probability 同级；本插件在 NDFC 之后注册，EventBus 按 order 升序，
#: 因此 interest_filter 总是排在 probability 之后、sub_agent（weight=0）之前。
_INTEREST_WEIGHT = 1


class InterestFilterHandler(BaseEventHandler):
    """兴趣值初筛处理器。

    订阅 ``neo_default_chatter:preprocess`` 事件。位于 NDFC 概率直通门之后、
    sub_agent 判定之前（weight=1，后注册）：

    - 上游（私聊 / 概率直通）已放行（``proceed=True``）→ 不再拦截，直接放行；
    - 兴趣值未达标 → 拦截（``proceed=False`` + STOP），主会话进入等待；
    - 兴趣值达标 → 视 NDFC sub_agent 是否启用：启用则保持 ``proceed=False``
      交其二次判定，关闭则 ``proceed=True`` 直接放行给 actor；
    - 私聊 → 直接放行（``proceed=True`` + STOP）；
    - 兴趣值过滤未启用 → 放行，不干预。
    """

    name = "interest_filter"
    description = "兴趣值初筛处理器 - 在概率门之后、sub_agent 之前按兴趣值拦截或放行"
    weight = _INTEREST_WEIGHT
    init_subscribe = [_PREPROCESS_EVENT]

    def __init__(self, plugin: Any) -> None:
        """初始化处理器。"""
        super().__init__(plugin)
        # 延迟导入避免 components/__init__ -> event_handlers -> interest_gate -> config 的循环依赖
        from ..utils.interest_gate import InterestGate

        self._gate = InterestGate(plugin)

    async def execute(
        self, event_name: str, params: dict[str, Any]
    ) -> tuple[EventDecision, dict[str, Any]]:
        """执行兴趣值初筛。

        本插件负责兴趣值环节，并感知 NDFC 的 sub_agent 是否启用（从事件
        ``params["config"]`` 读取 NDFC 的 ``NeoChatterConfig``）以决定达标后的去向：

        - 兴趣值未达标 → 拦截（``proceed=False`` + STOP）。
        - 兴趣值达标：
          - NDFC sub_agent 开启 → 保持 ``proceed=False`` 并 SUCCESS，交给 sub_agent
            二次判断（可再拦截）；
          - NDFC sub_agent 关闭 → 直接放行（``proceed=True`` + STOP）给 actor。
        - 兴趣值关 → 直接放行，不干预。

        Args:
            event_name: 事件名称
            params: 事件参数字典（含 ``chat_stream`` / ``unreads`` 及决策字段）。
                ``params["config"]`` 是 NDFC 的 ``NeoChatterConfig``。

        Returns:
            ``(EventDecision, params)``
        """
        plugin_cfg = self._get_plugin_config()
        if plugin_cfg is None or not plugin_cfg.enable_interest_filter:
            return EventDecision.SUCCESS, params

        # 上游（NDFC 概率直通 / 私聊）已放行 → 不干预，直接交给 actor
        if params.get("proceed") is True:
            return EventDecision.SUCCESS, params

        chat_stream = params.get("chat_stream")
        if not isinstance(chat_stream, ChatStream):
            return EventDecision.SUCCESS, params

        unreads = [m for m in (params.get("unreads") or []) if isinstance(m, Message)]
        if not unreads:
            return EventDecision.SUCCESS, params

        try:
            decision = await self._gate.decide(chat_stream=chat_stream, unreads=unreads)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[兴趣值] 决策异常，按放行处理: {e}", exc_info=True)
            return EventDecision.SUCCESS, params

        if not decision.should_respond:
            params["proceed"] = False
            params["reason"] = decision.reason
            logger.info(
                f"[cyan]兴趣值过滤[/]: 拦截 stream={chat_stream.stream_id[:8]} "
                f"({decision.reason})"
            )
            return EventDecision.STOP, params

        # 私聊：直接放行 actor（NDFC private_chat_bypass 已优先处理，这里防御性兜底）
        if decision.source == "private":
            params["proceed"] = True
            params["reason"] = decision.reason
            logger.info(
                f"[cyan]兴趣值过滤[/]: 私聊→直接放行 stream={chat_stream.stream_id[:8]}"
            )
            return EventDecision.STOP, params

        # 兴趣值达标：根据 NDFC sub_agent 是否启用决定去留
        if self._is_sub_agent_enabled(params):
            # sub_agent 开启：保持 proceed=False，交给 sub_agent 二次判断
            params["proceed"] = False
            params["reason"] = decision.reason
            logger.info(
                f"[cyan]兴趣值过滤[/]: 达标→交 sub_agent stream={chat_stream.stream_id[:8]} "
                f"({decision.reason})"
            )
            return EventDecision.SUCCESS, params

        # sub_agent 关闭：直接放行 actor
        params["proceed"] = True
        params["reason"] = decision.reason
        logger.info(
            f"[cyan]兴趣值过滤[/]: 达标→直接放行 stream={chat_stream.stream_id[:8]} "
            f"({decision.reason})"
        )
        return EventDecision.STOP, params

    @staticmethod
    def _is_sub_agent_enabled(params: dict[str, Any]) -> bool:
        """从 NDFC 配置读取 sub_agent 判定处理器是否启用。

        Args:
            params: 事件参数字典（``params["config"]`` 为 NDFC 的 ``NeoChatterConfig``）

        Returns:
            NDFC sub_agent 处理器启用时为 True；配置缺失时默认 False（直接放行）
        """
        config = params.get("config")
        section = getattr(config, "plugin", None)
        if section is None:
            return False
        sub_agent_section = getattr(section, "preprocess_sub_agent", None)
        if sub_agent_section is None:
            return False
        return bool(getattr(sub_agent_section, "enabled", False))

    def _get_plugin_config(self) -> "NeoInterestFilterConfig.PluginSection | None":
        """从本插件实例读取配置节。

        NDFC 发布的 preprocess 事件里 ``params["config"]`` 是 NDFC 自己的配置，
        第三方插件必须从 ``self.plugin.config`` 读取自身配置。

        Returns:
            配置节实例；缺失或类型不匹配时返回 None
        """
        config = getattr(self.plugin, "config", None)
        if not isinstance(config, NeoInterestFilterConfig):
            return None
        return config.plugin


class ReplyBoostHandler(BaseEventHandler):
    """回复成功标记处理器。

    订阅框架 ``AFTER_ACTION_CALL`` 事件。当 ``send_text`` 动作执行成功后，
    通过消息携带的 ``stream_id`` 定位聊天流，把 ``_interest_reply_sent`` 标记置为 True；
    下一次 :class:`InterestFilterHandler` 处理时会检测该标记并重置兴趣值 boost 状态，
    保证「回复后连续对话阈值降低」行为一致。
    """

    name = "reply_boost"
    description = "回复成功标记处理器 - send_text 成功后标记已回复，供兴趣值重置 boost"
    weight = 0
    init_subscribe = [EventType.AFTER_ACTION_CALL]

    async def execute(
        self, event_name: str, params: dict[str, Any]
    ) -> tuple[EventDecision, dict[str, Any]]:
        """处理动作执行后事件。

        Args:
            event_name: 事件名称
            params: 事件参数字典（含 ``action_name`` / ``success`` / ``message``）

        Returns:
            ``(SUCCESS, params)``，不修改事件参数。
        """
        action_name = params.get("action_name")
        success = params.get("success")
        if action_name != "send_text" or success is not True:
            return EventDecision.SUCCESS, params

        message = params.get("message")
        stream_id = str(getattr(message, "stream_id", "") or "")
        if not stream_id:
            return EventDecision.SUCCESS, params

        try:
            from ..utils.interest_gate import mark_reply_sent

            chat_stream = await stream_api.get_stream(stream_id)
            if chat_stream is not None:
                mark_reply_sent(chat_stream)
                logger.debug(
                    f"[回复boost] send_text 成功，标记已回复 stream={stream_id[:8]}"
                )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[回复boost] 标记失败: {e}")
        return EventDecision.SUCCESS, params
