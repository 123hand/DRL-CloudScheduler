"""
DRL-CloudScheduler 算法模块

提供多种调度算法实现：
- PPO: 主要研究的深度强化学习算法
- DQN: 对比实验的值函数方法
- A3C: 对比实验的Actor-Critic方法
- Baselines: 传统调度算法（First-Fit, Best-Fit, Genetic等）
"""

from src.algorithms.base import BaseScheduler
from src.algorithms.ppo import PPOScheduler
from src.algorithms.dqn import DQNScheduler
from src.algorithms.baselines import (
    FirstFitScheduler,
    BestFitScheduler,
    GeneticScheduler,
)

# 算法注册表
ALGORITHM_REGISTRY = {
    "PPO": PPOScheduler,
    "DQN": DQNScheduler,
    "FirstFit": FirstFitScheduler,
    "BestFit": BestFitScheduler,
    "Genetic": GeneticScheduler,
}


def get_algorithm(name: str, **kwargs):
    """获取算法实例

    Args:
        name: 算法名称
        **kwargs: 算法参数

    Returns:
        算法实例
    """
    if name not in ALGORITHM_REGISTRY:
        raise ValueError(f"Unknown algorithm: {name}. "
                        f"Available: {list(ALGORITHM_REGISTRY.keys())}")
    return ALGORITHM_REGISTRY[name](**kwargs)


__all__ = [
    "BaseScheduler",
    "PPOScheduler",
    "DQNScheduler",
    "FirstFitScheduler",
    "BestFitScheduler",
    "GeneticScheduler",
    "ALGORITHM_REGISTRY",
    "get_algorithm",
]
