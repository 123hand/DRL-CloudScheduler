"""
A3C调度算法

基于Asynchronous Advantage Actor-Critic的调度智能体
"""

from src.algorithms.base import BaseScheduler
from typing import Any, Dict, Optional, Union
import numpy as np


class A3CScheduler(BaseScheduler):
    """A3C调度智能体

    注意：A3C需要异步训练，这里提供基础框架
    实际使用时建议使用stable-baselines3的A2C
    """

    def __init__(
        self,
        env: Any = None,
        config: Optional[Union[Dict, Any]] = None,
        **kwargs
    ):
        """初始化A3C调度器"""
        super().__init__(env, config, **kwargs)

        # A3C实现需要多进程，这里简化为A2C
        try:
            from stable_baselines3 import A2C
            self._a2c_class = A2C
            self.model = None
        except ImportError:
            raise ImportError(
                "stable-baselines3 is required. "
                "Install it with: pip install stable-baselines3"
            )

    def select_action(
        self,
        observation: np.ndarray,
        deterministic: bool = False
    ) -> np.ndarray:
        """选择动作"""
        if self.model is None:
            raise RuntimeError("Model not initialized.")

        action, _ = self.model.predict(observation, deterministic=deterministic)
        return action

    def train(self, total_timesteps: int, **kwargs) -> None:
        """训练模型"""
        if self.model is None:
            self.model = self._a2c_class("MlpPolicy", self.env, verbose=1)

        self.model.learn(total_timesteps=total_timesteps, **kwargs)
        self._is_trained = True

    def save(self, path: str) -> None:
        """保存模型"""
        if self.model is not None:
            self.model.save(path)

    def load(self, path: str) -> None:
        """加载模型"""
        self.model = self._a2c_class.load(path, env=self.env)
        self._is_trained = True
