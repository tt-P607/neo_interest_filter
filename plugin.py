"""Neo-Interest-Filter 插件类与生命周期实现。

在插件加载时启动语义模型后台自动训练任务（数据写入插件独立目录），
并把两个事件处理器注册给框架。
"""

from __future__ import annotations

from typing import Any

from src.app.plugin_system.api.log_api import get_logger
from src.app.plugin_system.base import BasePlugin, register_plugin
from src.core.config import get_core_config

from .components.config import NeoInterestFilterConfig
from .components.event_handlers import InterestFilterHandler, ReplyBoostHandler
from .semantic_interest.auto_trainer import get_auto_trainer

logger = get_logger("neo_interest_filter")


@register_plugin
class NeoInterestFilterPlugin(BasePlugin):
    """Neo-Interest-Filter 插件。"""

    plugin_name = "neo_interest_filter"
    plugin_author = "言柒"
    plugin_description = "为 Neo-Default-Chatter 提供语义兴趣值消息过滤"
    configs = [NeoInterestFilterConfig]

    async def on_plugin_loaded(self) -> None:
        """插件加载时启动语义模型自动训练后台任务。"""
        await self._maybe_start_semantic_training()

    async def _maybe_start_semantic_training(self) -> None:
        """在启用兴趣值过滤时启动语义模型自动训练后台任务。"""
        plugin_config = self.config
        if not isinstance(plugin_config, NeoInterestFilterConfig):
            logger.warning("[语义训练] 插件配置不可用，跳过自动训练")
            return
        if not plugin_config.plugin.enable_interest_filter:
            logger.debug("[语义训练] 兴趣值过滤未启用，跳过自动训练")
            return

        try:
            from src.kernel.concurrency import get_task_manager

            personality = get_core_config().personality
            persona_info: dict[str, Any] = {
                "name": personality.nickname,
                "personality_core": personality.personality_core,
                "personality_side": personality.personality_side,
                "identity": personality.identity,
            }

            task_manager = get_task_manager()
            task_manager.create_task(
                self._background_auto_train(persona_info),
                name="neo_interest_filter_auto_train",
            )
            logger.info("[语义训练] 已启动后台自动训练任务")
        except Exception as e:
            logger.warning(f"[语义训练] 启动后台训练失败: {e}")

    async def _background_auto_train(self, persona_info: dict[str, Any]) -> None:
        """后台自动训练语义兴趣度模型。

        训练完成后模型文件写入 ``{data_dir}/models/``，各 InterestFilterHandler 实例
        会在下次调用时通过缓存失效逻辑自动加载新模型。
        """
        try:
            plugin_config = self.config
            if not isinstance(plugin_config, NeoInterestFilterConfig):
                logger.warning("[语义训练] 插件配置不可用，取消后台训练")
                return
            train_cfg = plugin_config.plugin.semantic_training
            data_dir = plugin_config.plugin.storage.data_dir

            trainer = get_auto_trainer(
                data_dir=f"{data_dir}/datasets",
                model_dir=f"{data_dir}/models",
                min_train_interval_hours=train_cfg.min_train_interval_hours,
            )
            trained, model_path = await trainer.auto_train_if_needed(
                persona_info=persona_info,
                days=train_cfg.training_days,
                max_samples=train_cfg.training_max_samples,
                llm_model_name=train_cfg.training_model_name,
                max_samples_per_batch=train_cfg.training_batch_size,
                keyword_iterations=train_cfg.keyword_iterations,
            )

            if trained and model_path:
                logger.info(f"[语义训练] 训练完成，模型: {model_path.name}")
            else:
                logger.debug("[语义训练] 无需训练或训练未完成")
        except Exception as e:
            logger.error(f"[语义训练] 后台训练失败: {e}")

    def get_components(self) -> list[type]:
        """返回插件注册的组件类。"""
        return [InterestFilterHandler, ReplyBoostHandler]
