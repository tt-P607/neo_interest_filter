"""Neo-Interest-Filter 配置定义。"""

from __future__ import annotations

from typing import ClassVar

from src.app.plugin_system.base import BaseConfig, Field, SectionBase, config_section


class NeoInterestFilterConfig(BaseConfig):
    """Neo-Interest-Filter 配置。"""

    name: ClassVar[str] = "config"
    description: ClassVar[str] = "Neo-Interest-Filter 配置"

    @config_section("plugin", title="插件设置", tag="plugin")
    class PluginSection(SectionBase):
        """插件基础配置。"""

        enabled: bool = Field(
            default=True,
            description="是否启用 Neo-Interest-Filter",
            label="启用插件",
            tag="plugin",
        )
        enable_interest_filter: bool = Field(
            default=True,
            description="是否启用兴趣值消息过滤。",
            label="启用兴趣值过滤",
            tag="ai",
            hint="关闭后本插件的 preprocess handler 直接放行，不拦截任何消息。",
        )
        enable_post_reply_boost: bool = Field(
            default=True,
            description="是否启用回复后阈值降低机制",
            label="回复后阈值降低",
            tag="ai",
            hint="开启后回复后若干轮降低阈值，增强连续对话",
        )

        # ---- 兴趣值计算参数 ----
        @config_section("interest", title="兴趣值配置", tag="ai")
        class InterestSection(SectionBase):
            """兴趣值计算参数。"""

            reply_threshold: float = Field(
                default=0.72,
                description="回复动作兴趣阈值，兴趣值达到此值则触发回复",
                label="回复阈值",
                tag="ai",
                hint="有效范围 0.0-1.0",
            )
            action_threshold: float = Field(
                default=0.55,
                description="非回复动作兴趣阈值，达到此值则执行非回复动作",
                label="动作阈值",
                tag="ai",
                hint="有效范围 0.0-1.0",
            )
            semantic_weight: float = Field(
                default=0.6,
                description="语义兴趣度权重",
                label="语义权重",
                tag="ai",
                hint="语义兴趣度在总分中的权重",
            )
            mentioned_weight: float = Field(
                default=0.4,
                description="提及分权重",
                label="提及权重",
                tag="ai",
                hint="提及分在总分中的权重",
            )
            strong_mention_score: float = Field(
                default=2.0,
                description="强提及的兴趣分（被@、被回复、私聊）",
                label="强提及分",
                tag="ai",
                hint="强提及时的提及分",
            )
            weak_mention_score: float = Field(
                default=0.8,
                description="弱提及的兴趣分（文本匹配名字/别名）",
                label="弱提及分",
                tag="ai",
                hint="弱提及时的提及分",
            )
            no_reply_threshold_adjustment: float = Field(
                default=0.02,
                description="每次不回复降低的阈值",
                label="不回复阈值降低",
                tag="ai",
                hint="连续不回复时每次降低的回复阈值",
            )
            max_no_reply_count: int = Field(
                default=5,
                description="最大不回复计数",
                label="最大不回复计数",
                tag="ai",
                hint="不回复计数上限",
            )
            reply_cooldown_reduction: int = Field(
                default=2,
                description="回复后减少的不回复计数",
                label="回复冷却减少",
                tag="ai",
                hint="回复后不回复计数的减少量",
            )
            post_reply_threshold_reduction: float = Field(
                default=0.2,
                description="回复后初始阈值降低值",
                label="回复后初始降低",
                tag="ai",
                hint="回复后第一轮降低的阈值",
            )
            post_reply_boost_max_count: int = Field(
                default=5,
                description="回复后阈值降低的最大持续次数",
                label="回复后持续次数",
                tag="ai",
                hint="阈值降低持续的轮数",
            )
            post_reply_boost_decay_rate: float = Field(
                default=0.8,
                description="每次回复后阈值降低的衰减率",
                label="回复后衰减率",
                tag="ai",
                hint="每轮衰减因子，1.0=不衰减，0.8=每轮衰减20%",
            )

        # ---- 语义模型训练配置 ----
        @config_section("semantic_training", title="语义模型训练配置", tag="ai")
        class SemanticTrainingSection(SectionBase):
            """语义兴趣度模型训练参数。"""

            training_model_name: str = Field(
                default="utils",
                description="训练阶段使用的 LLM 模型任务名，对应 config/model.toml 中的 task key",
                label="训练模型任务名",
                tag="ai",
                hint="用更强的模型（如 actor）标注可提升训练数据质量",
            )
            training_days: int = Field(
                default=7,
                description="采样最近 N 天的消息用于训练",
                label="采样天数",
                tag="ai",
                hint="越大覆盖越多历史话题，但训练时间增加",
            )
            training_max_samples: int = Field(
                default=1000,
                description="训练时从数据库采样的最大消息条数",
                label="最大采样数",
                tag="ai",
                hint="2000-3000 性价比最高，越多标注 token 成本越高",
            )
            training_batch_size: int = Field(
                default=50,
                description="LLM 批量标注时每批的消息条数",
                label="标注批次大小",
                tag="ai",
                hint="每批 50 条平衡速度和质量",
            )
            keyword_iterations: int = Field(
                default=3,
                description="关键词生成的迭代次数",
                label="关键词迭代次数",
                tag="ai",
                hint="每次生成约 100 条关键词，多次迭代可增加覆盖",
            )
            min_train_interval_hours: int = Field(
                default=720,
                description="最小训练间隔（小时），避免频繁重训",
                label="最小训练间隔",
                tag="ai",
                hint="默认 720 小时（30天），人设变化时不受此限制",
            )

        # ---- 数据目录 ----
        @config_section("storage", title="存储配置", tag="plugin")
        class StorageSection(SectionBase):
            """模型与数据集存储目录。"""

            data_dir: str = Field(
                default="data/neo_interest_filter",
                description="本插件独立的数据根目录（模型与数据集）",
                label="数据目录",
                tag="plugin",
                hint="插件独立的数据与模型存放目录",
            )

        interest: InterestSection = Field(
            default_factory=InterestSection,
            description="兴趣值计算参数",
            label="兴趣值配置",
        )
        semantic_training: SemanticTrainingSection = Field(
            default_factory=SemanticTrainingSection,
            description="语义模型训练参数",
            label="语义训练配置",
        )
        storage: StorageSection = Field(
            default_factory=StorageSection,
            description="存储目录配置",
            label="存储配置",
        )

    plugin: PluginSection = Field(default_factory=PluginSection)
