"""Neo-Interest-Filter 兴趣值决策门。

在 NDFC 的 ``:preprocess`` 事件链中执行兴趣值初筛：未达标拦截、达标放行
（是否继续交给 sub_agent 由配置决定）。同时维护 per-stream 状态与语义模型热加载。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.app.plugin_system.api.log_api import get_logger
from src.app.plugin_system.types import ChatStream, Message

from ..components.config import NeoInterestFilterConfig
from ..semantic_interest.runtime_scorer import (
    SemanticInterestScorer,
    get_semantic_scorer,
)
from .interest_calculator import InterestCalculator, InterestConfig, InterestResult

logger = get_logger("neo_interest_filter.interest_gate")

#: chat_stream.context 上用于跨轮标记「上次已回复」的属性名。
_REPLY_SENT_ATTR = "_neo_interest_filter_reply_sent"


@dataclass(slots=True)
class InterestDecision:
    """兴趣值决策结果。"""

    should_respond: bool
    reason: str
    source: str = "interest"
    stats: str = ""


class InterestGate:
    """根据配置执行兴趣值响应决策。"""

    def __init__(self, plugin: Any) -> None:
        """初始化响应决策组件。

        Args:
            plugin: 插件实例（用于读取配置）
        """
        self._plugin = plugin
        self._interest_calculator_instance: InterestCalculator | None = None
        self._loaded_model_path: Path | None = None

    async def decide(
        self,
        *,
        chat_stream: ChatStream,
        unreads: list[Message],
    ) -> InterestDecision:
        """判断当前未读消息是否需要响应。

        决策流程（NDFC 事件链中位于概率门之后、sub_agent 之前）：

        1. 私聊：直接放行（防御性分支，正常由 NDFC private handler 先处理）。
        2. 兴趣值过滤未启用：直接放行。
        3. 兴趣值初筛：未达标 → 拦截；达标 → 放行（是否交给 sub_agent 由调用方决定）。

        Args:
            chat_stream: 当前会话流
            unreads: 未读消息列表

        Returns:
            兴趣值决策结果
        """
        # 1) 检测上一次是否回复成功（由 ReplyBoostHandler 在 send_text 成功后标记），
        #    重置 boost 状态，保证连续对话期间阈值降低行为一致。
        if getattr(chat_stream.context, _REPLY_SENT_ATTR, False):
            setattr(chat_stream.context, _REPLY_SENT_ATTR, False)
            calculator = await self._get_interest_calculator()
            if calculator is not None:
                calculator.on_message_processed(chat_stream.stream_id, replied=True)
                logger.debug("[兴趣值] 检测到上次回复成功，已重置 boost 状态")

        # 2) 私聊直接响应
        if str(chat_stream.chat_type).lower() == "private":
            return InterestDecision(
                should_respond=True,
                reason="私聊场景跳过兴趣值过滤，直接响应",
                source="private",
            )

        plugin_config = self._get_plugin_config()
        if plugin_config is None or not plugin_config.plugin.enable_interest_filter:
            return InterestDecision(
                should_respond=True,
                reason="兴趣值过滤未启用，直接响应",
                source="disabled",
            )

        # 3) 兴趣值初筛（无语义模型时语义分=0，仍按提及分判断）
        calculator = await self._get_interest_calculator()
        interest_result, stats = await self._interest_filter(
            calculator, unreads, chat_stream
        )
        if not interest_result:
            calculator = await self._get_interest_calculator()
            if calculator is not None:
                calculator.on_message_processed(chat_stream.stream_id, replied=False)
            return InterestDecision(
                should_respond=False,
                reason=f"兴趣值未达标，{stats}",
                source="interest",
                stats=stats,
            )

        # 达标/未达标的最终决策由 handler 统一打印一行 INFO；此处仅 debug 汇总
        logger.debug(f"[cyan]兴趣值过滤[/]: 兴趣值达标，{stats}")
        return InterestDecision(
            should_respond=True,
            reason=f"兴趣值达标，{stats}",
            source="interest",
            stats=stats,
        )

    def _get_plugin_config(self) -> NeoInterestFilterConfig | None:
        """获取插件配置，类型不匹配时返回 None。"""
        plugin_config = self._plugin.config
        if isinstance(plugin_config, NeoInterestFilterConfig):
            return plugin_config
        return None

    async def _interest_filter(
        self,
        calculator: InterestCalculator | None,
        unread_msgs: list[Message],
        chat_stream: ChatStream,
    ) -> tuple[InterestResult | None, str]:
        """兴趣值初筛：检查是否有消息达到回复阈值。

        Args:
            calculator: 兴趣值计算器；配置不可用时为 None
            unread_msgs: 未读消息列表
            chat_stream: 当前会话流

        Returns:
            (达标的 InterestResult 或 None, 批次统计摘要字符串)
        """
        if calculator is None:
            logger.debug("[兴趣值] 计算器未初始化，跳过兴趣值筛选")
            return None, ""
        thresholds = calculator.get_adjusted_thresholds(chat_stream.stream_id)

        max_result: InterestResult | None = None
        all_results: list[InterestResult] = []
        for msg in unread_msgs:
            try:
                result = await calculator.calculate(
                    msg, chat_stream, precomputed_thresholds=thresholds
                )
                logger.debug(
                    f"[兴趣值] 消息 {msg.message_id}: {result.interest_value:.3f} "
                    f"(语义={result.semantic_score:.3f} 提及={result.mentioned_score:.3f} "
                    f"阈值={result.should_reply})"
                )
                all_results.append(result)
                if max_result is None or result.interest_value > max_result.interest_value:
                    max_result = result
                if result.should_reply:
                    stats = self._build_interest_stats(
                        all_results, max_result, thresholds[0]
                    )
                    return result, stats
            except Exception as e:
                logger.warning(f"[兴趣值] 计算异常: {e}")

        stats = self._build_interest_stats(
            all_results, max_result, thresholds[0]
        )

        if max_result is not None:
            logger.debug(f"[cyan]兴趣值批次汇总[/] {stats}")

        return None, stats

    @staticmethod
    def _build_interest_stats(
        results: list[InterestResult],
        max_result: InterestResult | None,
        reply_threshold: float,
    ) -> str:
        """构建兴趣值批次统计摘要字符串。

        Args:
            results: 本批所有计算结果
            max_result: 最高兴趣值结果
            reply_threshold: 回复阈值

        Returns:
            统计摘要字符串
        """
        if not results:
            return "无有效消息"

        avg_value = sum(r.interest_value for r in results) / len(results)

        if max_result is not None:
            return (
                f"{len(results)}条 "
                f"max={max_result.interest_value:.2f}"
                f"(语义={max_result.semantic_score:.2f} 提及={max_result.mentioned_score:.2f}) "
                f"avg={avg_value:.2f} "
                f"阈值={reply_threshold:.2f}"
            )

        return f"{len(results)}条 avg={avg_value:.2f} 阈值={reply_threshold:.2f}"

    async def _get_interest_calculator(self) -> InterestCalculator | None:
        """获取兴趣值计算器实例（惰性初始化，带模型热加载）。"""
        plugin_config = self._get_plugin_config()
        if plugin_config is None:
            return None

        model_path = self._resolve_model_path(plugin_config)
        model_changed = (
            self._loaded_model_path is not None
            and model_path is not None
            and self._loaded_model_path != model_path
        )

        if self._interest_calculator_instance is not None:
            # 已有实例：若模型文件未变化则直接复用
            if not model_changed:
                return self._interest_calculator_instance
            logger.info("[兴趣值] 检测到新模型，重新加载语义评分器")
            self._interest_calculator_instance = None

        interest_cfg = plugin_config.plugin.interest
        config = InterestConfig(
            reply_threshold=interest_cfg.reply_threshold,
            action_threshold=interest_cfg.action_threshold,
            semantic_weight=interest_cfg.semantic_weight,
            mentioned_weight=interest_cfg.mentioned_weight,
            strong_mention_score=interest_cfg.strong_mention_score,
            weak_mention_score=interest_cfg.weak_mention_score,
            no_reply_threshold_adjustment=interest_cfg.no_reply_threshold_adjustment,
            max_no_reply_count=interest_cfg.max_no_reply_count,
            reply_cooldown_reduction=interest_cfg.reply_cooldown_reduction,
            enable_post_reply_boost=plugin_config.plugin.enable_post_reply_boost,
            post_reply_threshold_reduction=interest_cfg.post_reply_threshold_reduction,
            post_reply_boost_max_count=interest_cfg.post_reply_boost_max_count,
            post_reply_boost_decay_rate=interest_cfg.post_reply_boost_decay_rate,
        )

        semantic_scorer = await self._try_load_semantic_scorer(model_path)
        self._loaded_model_path = model_path

        self._interest_calculator_instance = InterestCalculator(
            config=config,
            semantic_scorer=semantic_scorer,
        )
        return self._interest_calculator_instance

    @staticmethod
    def _resolve_model_path(plugin_config: NeoInterestFilterConfig) -> Path | None:
        """解析当前模型文件路径。

        Args:
            plugin_config: 插件配置

        Returns:
            模型文件路径，若目录未初始化返回 None
        """
        data_dir = str(plugin_config.plugin.storage.data_dir or "").strip()
        if not data_dir:
            return None
        latest = Path(data_dir) / "models" / "semantic_interest_latest.pkl"
        if not latest.exists():
            return None
        return latest

    async def _try_load_semantic_scorer(
        self, model_path: Path | None
    ) -> SemanticInterestScorer | None:
        """异步加载语义兴趣度评分器。

        当模型文件存在时通过全局单例异步加载；不存在时返回 None，
        由插件级后台训练任务负责生成模型。

        Args:
            model_path: 模型文件路径

        Returns:
            评分器实例，模型不可用时返回 None
        """
        if model_path is None:
            logger.info("[语义评分] 未找到模型文件，语义评分将返回 0.0")
            return None
        try:
            scorer = await get_semantic_scorer(model_path)
            logger.info(f"[语义评分] 模型异步加载完成: {model_path.name}")
            return scorer
        except Exception as e:
            logger.warning(f"[语义评分] 加载失败: {e}")
            return None


def mark_reply_sent(chat_stream: ChatStream) -> None:
    """标记当前流最近一轮已成功回复。

    供 ReplyBoostHandler 在 ``send_text`` 成功后调用；下一次
    :meth:`InterestGate.decide` 检测到该标记后重置 boost 状态。

    Args:
        chat_stream: 当前会话流
    """
    setattr(chat_stream.context, _REPLY_SENT_ATTR, True)
