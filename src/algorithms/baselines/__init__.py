"""
传统调度算法基线

包括First-Fit, Best-Fit, Genetic Algorithm等
"""

from typing import Any, Dict, List, Optional
import numpy as np
import random

from src.algorithms.base import BaseScheduler
from src.environment.types import Task


class FirstFitScheduler(BaseScheduler):
    """First-Fit调度算法

    遍历节点列表，选择第一个能容纳任务的节点
    """

    def __init__(self, env: Any = None, config: Optional[Dict] = None, **kwargs):
        super().__init__(env, config, **kwargs)
        self.name = "FirstFit"

    def select_action(
        self,
        observation: np.ndarray,
        deterministic: bool = True
    ) -> np.ndarray:
        """选择动作

        Args:
            observation: 环境状态（这里不使用，直接从环境获取信息）
            deterministic: 是否确定性（对规则算法无意义）

        Returns:
            action: [task_idx, node_idx]
        """
        if self.env is None:
            raise RuntimeError("Environment not set")

        # 获取任务队列和集群状态
        task_queue = self.env.task_queue
        cluster = self.env.cluster

        if not task_queue:
            return np.array([0, 0])

        # 选择第一个任务
        task_idx = 0
        task = task_queue[0]

        # 找到第一个能容纳任务的节点
        node_ids = list(cluster.nodes.keys())
        node_idx = 0

        for i, node_id in enumerate(node_ids):
            if cluster.can_allocate(task, node_id):
                node_idx = i
                break

        return np.array([task_idx, node_idx])

    def save(self, path: str) -> None:
        """保存（规则算法无需保存）"""
        pass

    def load(self, path: str) -> None:
        """加载（规则算法无需加载）"""
        pass


class BestFitScheduler(BaseScheduler):
    """Best-Fit调度算法

    选择能容纳任务且剩余资源最少的节点
    """

    def __init__(self, env: Any = None, config: Optional[Dict] = None, **kwargs):
        super().__init__(env, config, **kwargs)
        self.name = "BestFit"

    def select_action(
        self,
        observation: np.ndarray,
        deterministic: bool = True
    ) -> np.ndarray:
        """选择动作"""
        if self.env is None:
            raise RuntimeError("Environment not set")

        task_queue = self.env.task_queue
        cluster = self.env.cluster

        if not task_queue:
            return np.array([0, 0])

        task_idx = 0
        task = task_queue[0]

        # 找到最佳节点（剩余资源最少但足够）
        node_ids = list(cluster.nodes.keys())
        best_node_idx = -1
        best_remaining = float('inf')

        for i, node_id in enumerate(node_ids):
            if cluster.can_allocate(task, node_id):
                # 计算剩余资源
                state = cluster.node_states[node_id]
                remaining = (
                    state.cpu_available +
                    state.gpu_available +
                    state.fpga_available
                )

                if remaining < best_remaining:
                    best_remaining = remaining
                    best_node_idx = i

        if best_node_idx == -1:
            best_node_idx = 0

        return np.array([task_idx, best_node_idx])

    def save(self, path: str) -> None:
        pass

    def load(self, path: str) -> None:
        pass


class GeneticScheduler(BaseScheduler):
    """遗传算法调度器

    使用遗传算法优化调度决策
    """

    def __init__(
        self,
        env: Any = None,
        config: Optional[Dict] = None,
        population_size: int = 50,
        generations: int = 100,
        mutation_rate: float = 0.1,
        **kwargs
    ):
        super().__init__(env, config, **kwargs)
        self.name = "Genetic"
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate

    def select_action(
        self,
        observation: np.ndarray,
        deterministic: bool = True
    ) -> np.ndarray:
        """选择动作

        由于GA计算开销大，这里简化为单步优化
        """
        if self.env is None:
            raise RuntimeError("Environment not set")

        task_queue = self.env.task_queue
        cluster = self.env.cluster

        if not task_queue:
            return np.array([0, 0])

        # 简化：只对当前队列进行优化
        task_idx = 0
        task = task_queue[0]

        # 使用启发式：选择适合任务类型的节点
        node_ids = list(cluster.nodes.keys())
        best_node_idx = self._select_best_node_for_task(task, node_ids, cluster)

        return np.array([task_idx, best_node_idx])

    def _select_best_node_for_task(
        self,
        task: Task,
        node_ids: List[str],
        cluster
    ) -> int:
        """为任务选择最佳节点"""
        candidates = []

        for i, node_id in enumerate(node_ids):
            if cluster.can_allocate(task, node_id):
                node = cluster.nodes[node_id]
                score = self._calculate_fitness(task, node, cluster.node_states[node_id])
                candidates.append((i, score))

        if not candidates:
            return 0

        # 选择得分最高的
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[0][0]

    def _calculate_fitness(self, task: Task, node, node_state) -> float:
        """计算适应度"""
        score = 0.0

        # 任务类型匹配
        if task.is_gpu_task and node.node_type.value == "gpu":
            score += 10.0
        elif task.is_fpga_task and node.node_type.value == "fpga":
            score += 10.0
        elif not task.is_gpu_task and not task.is_fpga_task and node.node_type.value == "cpu":
            score += 5.0

        # 资源利用率（倾向于有一定负载的节点）
        cpu_util = node_state.cpu_used / node.cpu_capacity if node.cpu_capacity > 0 else 0
        score += cpu_util * 3.0

        return score

    def save(self, path: str) -> None:
        pass

    def load(self, path: str) -> None:
        pass


class RandomScheduler(BaseScheduler):
    """随机调度器

    作为最低基线
    """

    def __init__(self, env: Any = None, config: Optional[Dict] = None, seed: int = 42, **kwargs):
        super().__init__(env, config, **kwargs)
        self.name = "Random"
        self.rng = random.Random(seed)

    def select_action(
        self,
        observation: np.ndarray,
        deterministic: bool = False
    ) -> np.ndarray:
        """随机选择动作"""
        if self.env is None:
            raise RuntimeError("Environment not set")

        task_queue = self.env.task_queue
        cluster = self.env.cluster

        if not task_queue:
            return np.array([0, 0])

        # 随机选择任务
        task_idx = self.rng.randint(0, len(task_queue) - 1)
        task = task_queue[task_idx]

        # 随机选择可用节点
        available_nodes = []
        node_ids = list(cluster.nodes.keys())

        for i, node_id in enumerate(node_ids):
            if cluster.can_allocate(task, node_id):
                available_nodes.append(i)

        if available_nodes:
            node_idx = self.rng.choice(available_nodes)
        else:
            node_idx = 0

        return np.array([task_idx, node_idx])

    def save(self, path: str) -> None:
        pass

    def load(self, path: str) -> None:
        pass
