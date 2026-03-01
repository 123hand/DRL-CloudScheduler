"""
PPO调度算法

基于Proximal Policy Optimization的调度智能体
"""

from typing import Any, Dict, Optional, Union, Type
import os
import numpy as np

try:
    from stable_baselines3 import PPO as SB3_PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv
    SB3_AVAILABLE = True
except ImportError:
    SB3_AVAILABLE = False

from src.algorithms.base import BaseScheduler


class PPOScheduler(BaseScheduler):
    """PPO调度智能体

    使用Proximal Policy Optimization算法进行资源调度决策
    """

    def __init__(
        self,
        env: Any = None,
        config: Optional[Union[Dict, Any]] = None,
        policy: str = "MlpPolicy",
        learning_rate: float = 3e-4,
        n_steps: int = 2048,
        batch_size: int = 64,
        n_epochs: int = 10,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_range: float = 0.2,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        verbose: int = 1,
        tensorboard_log: Optional[str] = None,
        **kwargs
    ):
        """初始化PPO调度器

        Args:
            env: 环境实例
            config: 配置对象
            policy: 策略网络类型
            learning_rate: 学习率
            n_steps: 每次更新的步数
            batch_size: 批大小
            n_epochs: PPO epoch数
            gamma: 折扣因子
            gae_lambda: GAE参数
            clip_range: PPO裁剪范围
            ent_coef: 熵系数
            vf_coef: 价值函数系数
            max_grad_norm: 最大梯度范数
            verbose: 日志详细程度
            tensorboard_log: TensorBoard日志目录
            **kwargs: 其他参数
        """
        super().__init__(env, config, **kwargs)

        if not SB3_AVAILABLE:
            raise ImportError(
                "stable-baselines3 is required for PPOScheduler. "
                "Install it with: pip install stable-baselines3"
            )

        self.policy = policy
        self.learning_rate = learning_rate
        self.n_steps = n_steps
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_range = clip_range
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef
        self.max_grad_norm = max_grad_norm
        self.verbose = verbose
        self.tensorboard_log = tensorboard_log

        # 从配置加载参数
        if config is not None:
            self._load_from_config(config)

        # 创建模型
        self.model: Optional[SB3_PPO] = None
        if env is not None:
            self._create_model()

    def _load_from_config(self, config: Any) -> None:
        """从配置加载参数"""
        if hasattr(config, "training"):
            self.learning_rate = config.training.get("learning_rate", self.learning_rate)
            self.n_steps = config.training.get("n_steps", self.n_steps)
            self.batch_size = config.training.get("batch_size", self.batch_size)
            self.n_epochs = config.training.get("n_epochs", self.n_epochs)
            self.gamma = config.training.get("gamma", self.gamma)
            self.gae_lambda = config.training.get("gae_lambda", self.gae_lambda)
            self.clip_range = config.training.get("clip_range", self.clip_range)
            self.ent_coef = config.training.get("ent_coef", self.ent_coef)
            self.vf_coef = config.training.get("vf_coef", self.vf_coef)
            self.max_grad_norm = config.training.get("max_grad_norm", self.max_grad_norm)

    def _create_model(self) -> None:
        """创建PPO模型"""
        self.model = SB3_PPO(
            policy=self.policy,
            env=self.env,
            learning_rate=self.learning_rate,
            n_steps=self.n_steps,
            batch_size=self.batch_size,
            n_epochs=self.n_epochs,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            clip_range=self.clip_range,
            ent_coef=self.ent_coef,
            vf_coef=self.vf_coef,
            max_grad_norm=self.max_grad_norm,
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
        eval_env: Optional[Any] = None,
        eval_freq: int = -1,
        n_eval_episodes: int = 5,
        **kwargs
    ) -> None:
        """训练模型

        Args:
            total_timesteps: 总训练步数
            callback: 回调函数
            log_interval: 日志间隔
            eval_env: 评估环境
            eval_freq: 评估频率
            n_eval_episodes: 评估回合数
            **kwargs: 其他参数
        """
        if self.model is None:
            raise RuntimeError("Model not initialized. Call set_env() first.")

        # 创建评估回调
        if eval_env is not None and eval_freq > 0:
            from stable_baselines3.common.callbacks import EvalCallback
            eval_callback = EvalCallback(
                eval_env,
                best_model_save_path="./models/",
                log_path="./logs/",
                eval_freq=eval_freq,
                n_eval_episodes=n_eval_episodes,
            )
            callback = [callback, eval_callback] if callback else eval_callback

        # 开始训练
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=log_interval,
            **kwargs
        )

        self._is_trained = True

    def update(
        self,
        rollout_buffer: Any,
        progress: float = 0.0
    ) -> Dict[str, float]:
        """更新策略（PPO内部处理）"""
        # PPO的训练通过train()方法完成，这里返回空字典
        return {}

    def save(self, path: str) -> None:
        """保存模型

        Args:
            path: 保存路径
        """
        if self.model is None:
            raise RuntimeError("No model to save.")

        # 确保目录存在
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)

        self.model.save(path)
        print(f"Model saved to {path}")

    def load(self, path: str) -> None:
        """加载模型

        Args:
            path: 模型路径
        """
        self.model = SB3_PPO.load(path, env=self.env)
        self._is_trained = True
        print(f"Model loaded from {path}")

    @classmethod
    def load_from_path(cls, path: str, env: Any = None) -> "PPOScheduler":
        """从路径加载模型（类方法）

        Args:
            path: 模型路径
            env: 环境实例

        Returns:
            PPOScheduler实例
        """
        scheduler = cls(env=env)
        scheduler.load(path)
        return scheduler

    def get_config(self) -> Dict[str, Any]:
        """获取配置"""
        config = super().get_config()
        config.update({
            "policy": self.policy,
            "learning_rate": self.learning_rate,
            "n_steps": self.n_steps,
            "batch_size": self.batch_size,
            "n_epochs": self.n_epochs,
            "gamma": self.gamma,
            "gae_lambda": self.gae_lambda,
            "clip_range": self.clip_range,
            "ent_coef": self.ent_coef,
            "vf_coef": self.vf_coef,
            "max_grad_norm": self.max_grad_norm,
        })
        return config
