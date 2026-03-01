"""
DQN调度算法

基于Deep Q-Network的调度智能体
"""

from typing import Any, Dict, Optional, Union
import os
import numpy as np

try:
    from stable_baselines3 import DQN as SB3_DQN
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False

from src.algorithms.base import BaseScheduler


class DQNScheduler(BaseScheduler):
    """DQN调度智能体

    使用Deep Q-Network算法进行资源调度决策
    """

    def __init__(
        self,
        env: Any = None,
        config: Optional[Union[Dict, Any]] = None,
        policy: str = "MlpPolicy",
        learning_rate: float = 1e-4,
        buffer_size: int = 100000,
        learning_starts: int = 1000,
        batch_size: int = 64,
        tau: float = 1.0,
        gamma: float = 0.99,
        train_freq: int = 4,
        gradient_steps: int = 1,
        exploration_fraction: float = 0.1,
        exploration_initial_eps: float = 1.0,
        exploration_final_eps: float = 0.05,
        verbose: int = 1,
        tensorboard_log: Optional[str] = None,
        **kwargs
    ):
        """初始化DQN调度器

        Args:
            env: 环境实例
            config: 配置对象
            policy: 策略网络类型
            learning_rate: 学习率
            buffer_size: 经验回放缓冲区大小
            learning_starts: 开始学习的步数
            batch_size: 批大小
            tau: 软更新系数
            gamma: 折扣因子
            train_freq: 训练频率
            gradient_steps: 梯度步数
            exploration_fraction: 探索比例
            exploration_initial_eps: 初始探索率
            exploration_final_eps: 最终探索率
            verbose: 日志详细程度
            tensorboard_log: TensorBoard日志目录
            **kwargs: 其他参数
        """
        super().__init__(env, config, **kwargs)

        if not SB3_AVAILABLE:
            raise ImportError(
                "stable-baselines3 is required for DQNScheduler. "
                "Install it with: pip install stable-baselines3"
            )

        self.policy = policy
        self.learning_rate = learning_rate
        self.buffer_size = buffer_size
        self.learning_starts = learning_starts
        self.batch_size = batch_size
        self.tau = tau
        self.gamma = gamma
        self.train_freq = train_freq
        self.gradient_steps = gradient_steps
        self.exploration_fraction = exploration_fraction
        self.exploration_initial_eps = exploration_initial_eps
        self.exploration_final_eps = exploration_final_eps
        self.verbose = verbose
        self.tensorboard_log = tensorboard_log

        # 从配置加载参数
        if config is not None:
            self._load_from_config(config)

        # 创建模型
        self.model: Optional[SB3_DQN] = None
        if env is not None:
            self._create_model()

    def _load_from_config(self, config: Any) -> None:
        """从配置加载参数"""
        if hasattr(config, "training"):
            self.learning_rate = config.training.get("learning_rate", self.learning_rate)
            self.buffer_size = config.training.get("buffer_size", self.buffer_size)
            self.learning_starts = config.training.get("learning_starts", self.learning_starts)
            self.batch_size = config.training.get("batch_size", self.batch_size)
            self.gamma = config.training.get("gamma", self.gamma)

    def _create_model(self) -> None:
        """创建DQN模型"""
        self.model = SB3_DQN(
            policy=self.policy,
            env=self.env,
            learning_rate=self.learning_rate,
            buffer_size=self.buffer_size,
            learning_starts=self.learning_starts,
            batch_size=self.batch_size,
            tau=self.tau,
            gamma=self.gamma,
            train_freq=self.train_freq,
            gradient_steps=self.gradient_steps,
            exploration_fraction=self.exploration_fraction,
            exploration_initial_eps=self.exploration_initial_eps,
            exploration_final_eps=self.exploration_final_eps,
            verbose=self.verbose,
            tensorboard_log=self.tensorboard_log,
        )

    def set_env(self, env: Any) -> None:
        """设置环境"""
        self.env = env
        if self.model is not None:
            self.model.set_env(env)
        else:
            self._create_model()

    def select_action(
        self,
        observation: np.ndarray,
        deterministic: bool = False
    ) -> np.ndarray:
        """选择动作

        Args:
            observation: 状态观察
            deterministic: 是否确定性选择

        Returns:
            action: 调度动作
        """
        if self.model is None:
            raise RuntimeError("Model not initialized. Call set_env() first.")

        action, _ = self.model.predict(observation, deterministic=deterministic)
        return action

    def train(
        self,
        total_timesteps: int,
        callback: Optional[Any] = None,
        log_interval: int = 100,
        **kwargs
    ) -> None:
        """训练模型"""
        if self.model is None:
            raise RuntimeError("Model not initialized. Call set_env() first.")

        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            **kwargs
        )

        self._is_trained = True

    def save(self, path: str) -> None:
        """保存模型"""
        if self.model is None:
            raise RuntimeError("No model to save.")

        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        self.model.save(path)
        print(f"Model saved to {path}")

    def load(self, path: str) -> None:
        """加载模型"""
        self.model = SB3_DQN.load(path, env=self.env)
        self._is_trained = True
        print(f"Model loaded from {path}")

    @classmethod
    def load_from_path(cls, path: str, env: Any = None) -> "DQNScheduler":
        """从路径加载模型"""
        scheduler = cls(env=env)
        scheduler.load(path)
        return scheduler
