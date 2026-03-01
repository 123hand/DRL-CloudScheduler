"""
调度算法基类

定义所有调度算法必须实现的接口
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Union
import numpy as np


class BaseScheduler(ABC):
    """调度算法基类"""

    def __init__(
        self,
        env: Any = None,
        config: Optional[Union[Dict, Any]] = None,
        **kwargs
    ):
        """初始化调度器

        Args:
            env: 环境实例
            config: 配置对象
            **kwargs: 其他参数
        """
        self.env = env
        self.config = config or {}
        self._is_trained = False

    @abstractmethod
    def select_action(
        self,
        observation: np.ndarray,
        deterministic: bool = False
    ) -> np.ndarray:
        """根据当前状态选择动作

        Args:
            observation: 环境状态观察
            deterministic: 是否确定性选择

        Returns:
            action: 调度决策
        """
        pass

    def predict(
        self,
        observation: np.ndarray,
        deterministic: bool = True
    ) -> tuple:
        """预测动作（兼容stable-baselines3接口）

        Args:
            observation: 环境状态
            deterministic: 是否确定性

        Returns:
            (action, state): 动作和状态
        """
        action = self.select_action(observation, deterministic)
        return action, None

    def train(
        self,
        total_timesteps: int,
        **kwargs
    ) -> None:
        """训练调度器

        Args:
            total_timesteps: 总训练步数
            **kwargs: 其他参数
        """
        raise NotImplementedError("Training not implemented for this scheduler")

    def update(
        self,
        rollout_buffer: Any,
        progress: float = 0.0
    ) -> Dict[str, float]:
        """更新策略

        Args:
            rollout_buffer: 经验缓冲区
            progress: 训练进度

        Returns:
            losses: 损失值字典
        """
        raise NotImplementedError("Update not implemented for this scheduler")

    @abstractmethod
    def save(self, path: str) -> None:
        """保存模型

        Args:
            path: 保存路径
        """
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """加载模型

        Args:
            path: 模型路径
        """
        pass

    def get_config(self) -> Dict[str, Any]:
        """获取算法配置

        Returns:
            配置字典
        """
        return {
            "algorithm": self.__class__.__name__,
            "config": self.config,
        }

    def set_env(self, env: Any) -> None:
        """设置环境

        Args:
            env: 环境实例
        """
        self.env = env

    @property
    def is_trained(self) -> bool:
        """是否已训练"""
        return self._is_trained

    def __repr__(self) -> str:
        """字符串表示"""
        return f"{self.__class__.__name__}()"
