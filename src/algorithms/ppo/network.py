"""
PPO网络结构定义
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Type

from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class CustomFeaturesExtractor(BaseFeaturesExtractor):
    """自定义特征提取器

    用于从云调度环境状态中提取特征
    """

    def __init__(
        self,
        observation_space,
        features_dim: int = 128,
        hidden_sizes: List[int] = [128, 128],
        activation: Type[nn.Module] = nn.ReLU,
    ):
        """初始化特征提取器

        Args:
            observation_space: 观察空间
            features_dim: 输出特征维度
            hidden_sizes: 隐藏层大小列表
            activation: 激活函数类型
        """
        super().__init__(observation_space, features_dim)

        # 构建MLP网络
        layers = []
        input_dim = observation_space.shape[0]

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_dim, hidden_size))
            layers.append(activation())
            input_dim = hidden_size

        # 输出层
        layers.append(nn.Linear(input_dim, features_dim))
        layers.append(activation())

        self.network = nn.Sequential(*layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        """前向传播

        Args:
            observations: 观察张量

        Returns:
            特征张量
        """
        return self.network(observations)


class SchedulingNetwork(nn.Module):
    """调度网络

    包含策略网络和价值网络
    """

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_sizes: List[int] = [128, 128],
        activation: Type[nn.Module] = nn.ReLU,
    ):
        """初始化网络

        Args:
            observation_dim: 观察维度
            action_dim: 动作维度
            hidden_sizes: 隐藏层大小
            activation: 激活函数
        """
        super().__init__()

        # 共享特征提取层
        shared_layers = []
        input_dim = observation_dim

        for hidden_size in hidden_sizes:
            shared_layers.append(nn.Linear(input_dim, hidden_size))
            shared_layers.append(activation())
            input_dim = hidden_size

        self.shared = nn.Sequential(*shared_layers)

        # 策略头（Actor）
        self.policy_head = nn.Sequential(
            nn.Linear(input_dim, 64),
            activation(),
            nn.Linear(64, action_dim),
        )

        # 价值头（Critic）
        self.value_head = nn.Sequential(
            nn.Linear(input_dim, 64),
            activation(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        observation: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """前向传播

        Args:
            observation: 观察张量

        Returns:
            (policy_logits, value): 策略输出和价值估计
        """
        features = self.shared(observation)
        policy_logits = self.policy_head(features)
        value = self.value_head(features)
        return policy_logits, value
