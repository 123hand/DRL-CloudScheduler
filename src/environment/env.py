"""
云调度强化学习环境

实现OpenAI Gym接口的云资源调度环境
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import gymnasium as gym
import numpy as np
from omegaconf import DictConfig, OmegaConf

from src.environment.cluster import HeterogeneousCluster
from src.environment.types import Node, NodeType, Task
from src.environment.workload import BaseWorkloadGenerator, SyntheticWorkloadGenerator


class CloudSchedulingEnv(gym.Env):
    """云调度强化学习环境

    状态空间:
        - 集群状态: 各节点资源使用率 [num_nodes, 5]
        - 任务队列: 等待任务特征 [max_queue_size, 6]
        - 全局特征: [avg_util, queue_length, time_elapsed]

    动作空间:
        - 离散模式: 选择任务-节点映射对
        - 连续模式: 资源分配权重

    奖励函数:
        - 多目标组合: 吞吐量 + 利用率 + SLA - 能耗 - 负载不均衡
    """

    metadata = {"render_modes": ["human", "rgb_array", "ansi"]}

    def __init__(
        self,
        config: Optional[Union[DictConfig, Dict, str]] = None,
        render_mode: Optional[str] = None
    ):
        """初始化环境

        Args:
            config: 环境配置，可以是DictConfig、dict或配置文件路径
            render_mode: 渲染模式
        """
        super().__init__()

        # 解析配置
        if config is None:
            config = self._default_config()
        elif isinstance(config, str):
            config = OmegaConf.load(config)
        elif isinstance(config, dict):
            config = DictConfig(config)

        self.config = config
        self.render_mode = render_mode

        # 初始化集群
        self.cluster = HeterogeneousCluster()
        self._init_cluster()

        # 初始化工作负载生成器
        self.workload_generator = self._init_workload_generator()

        # 环境参数
        self.time_limit = config.simulation.time_limit
        self.decision_interval = config.simulation.decision_interval
        self.max_queue_size = config.observation.max_queue_size
        self.current_time = 0.0
        self.seed_value = config.simulation.get("seed", 42)

        # 任务队列和已完成任务
        self.task_queue: List[Task] = []
        self.running_tasks: List[Task] = []
        self.completed_tasks: List[Task] = []
        self.sla_violations: List[Task] = []

        # 奖励配置
        self.reward_weights = DictConfig(config.reward.weights)
        self.reward_normalize = config.reward.normalize
        self.reward_clip = config.reward.clip_range

        # 定义状态空间和动作空间
        self._define_spaces()

        # 统计信息
        self.episode_stats = {
            "total_tasks": 0,
            "completed_tasks": 0,
            "sla_violations": 0,
            "total_wait_time": 0.0,
            "total_energy": 0.0,
        }

        # 设置随机种子
        self.reset(seed=self.seed_value)

    def _default_config(self) -> DictConfig:
        """默认配置"""
        return DictConfig({
            "cluster": {
                "num_cpu_nodes": 10,
                "num_gpu_nodes": 5,
                "num_fpga_nodes": 3,
                "cpu_node": {
                    "cpu_cores": 32,
                    "memory_gb": 128,
                    "power_idle_w": 100,
                    "power_max_w": 400,
                },
                "gpu_node": {
                    "cpu_cores": 16,
                    "gpu_count": 4,
                    "memory_gb": 256,
                    "power_idle_w": 150,
                    "power_max_w": 800,
                },
                "fpga_node": {
                    "cpu_cores": 8,
                    "fpga_count": 2,
                    "memory_gb": 64,
                    "power_idle_w": 50,
                    "power_max_w": 200,
                },
            },
            "workload": {
                "type": "synthetic",
                "arrival_rate": 10,
                "duration_range": [60, 3600],
            },
            "simulation": {
                "time_limit": 86400,
                "decision_interval": 1.0,
                "seed": 42,
            },
            "observation": {
                "max_queue_size": 50,
                "history_window": 10,
                "use_action_mask": True,
            },
            "reward": {
                "weights": {
                    "throughput": 1.0,
                    "utilization": 0.5,
                    "sla": 2.0,
                    "energy": -0.1,
                    "imbalance": -0.2,
                },
                "normalize": True,
                "clip_range": [-10.0, 10.0],
            },
        })

    def _init_cluster(self) -> None:
        """初始化集群节点"""
        cluster_config = self.config.cluster

        # 添加CPU节点
        for i in range(cluster_config.num_cpu_nodes):
            node = Node(
                node_id=f"cpu-{i:03d}",
                node_type=NodeType.CPU,
                cpu_capacity=cluster_config.cpu_node.cpu_cores,
                memory_capacity=cluster_config.cpu_node.memory_gb,
                power_idle=cluster_config.cpu_node.power_idle_w,
                power_max=cluster_config.cpu_node.power_max_w,
            )
            self.cluster.add_node(node)

        # 添加GPU节点
        for i in range(cluster_config.num_gpu_nodes):
            node = Node(
                node_id=f"gpu-{i:03d}",
                node_type=NodeType.GPU,
                cpu_capacity=cluster_config.gpu_node.cpu_cores,
                gpu_capacity=cluster_config.gpu_node.gpu_count,
                memory_capacity=cluster_config.gpu_node.memory_gb,
                power_idle=cluster_config.gpu_node.power_idle_w,
                power_max=cluster_config.gpu_node.power_max_w,
            )
            self.cluster.add_node(node)

        # 添加FPGA节点
        for i in range(cluster_config.num_fpga_nodes):
            node = Node(
                node_id=f"fpga-{i:03d}",
                node_type=NodeType.FPGA,
                cpu_capacity=cluster_config.fpga_node.cpu_cores,
                fpga_capacity=cluster_config.fpga_node.fpga_count,
                memory_capacity=cluster_config.fpga_node.memory_gb,
                power_idle=cluster_config.fpga_node.power_idle_w,
                power_max=cluster_config.fpga_node.power_max_w,
            )
            self.cluster.add_node(node)

    def _init_workload_generator(self) -> BaseWorkloadGenerator:
        """初始化工作负载生成器"""
        workload_config = self.config.workload

        if workload_config.type == "synthetic":
            return SyntheticWorkloadGenerator(
                task_types=dict(workload_config.get("task_types", {})),
                arrival_rate=workload_config.arrival_rate,
                duration_range=list(workload_config.duration_range),
                priority_distribution=dict(workload_config.get("priority_distribution", {})),
                seed=self.seed_value,
            )
        else:
            # 默认使用合成生成器
            return SyntheticWorkloadGenerator(
                arrival_rate=workload_config.arrival_rate,
                duration_range=list(workload_config.duration_range),
                seed=self.seed_value,
            )

    def _define_spaces(self) -> None:
        """定义状态空间和动作空间"""
        num_nodes = len(self.cluster)

        # 状态空间
        # 1. 节点状态: [num_nodes, 5] (cpu, gpu, fpga, memory, power)
        # 2. 节点类型: [num_nodes, 3] (is_cpu, is_gpu, is_fpga)
        # 3. 任务队列: [max_queue_size, 6] (cpu_req, gpu_req, fpga_req, mem_req, wait_time, priority)
        # 4. 全局特征: [4] (avg_util, queue_length, time_progress, num_running)

        node_state_dim = num_nodes * 5
        node_type_dim = num_nodes * 3
        task_queue_dim = self.max_queue_size * 6
        global_dim = 4

        total_dim = node_state_dim + node_type_dim + task_queue_dim + global_dim

        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=(total_dim,),
            dtype=np.float32
        )

        # 动作空间: 选择任务和节点
        # 使用MultiDiscrete: [task_index, node_index]
        self.action_space = gym.spaces.MultiDiscrete([
            self.max_queue_size,  # 任务选择
            num_nodes,            # 节点选择
        ])

        # 动作掩码空间（可选）
        if self.config.observation.use_action_mask:
            self.action_mask = np.zeros((self.max_queue_size, num_nodes), dtype=np.float32)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """重置环境

        Args:
            seed: 随机种子
            options: 可选配置

        Returns:
            observation: 初始状态
            info: 附加信息
        """
        super().reset(seed=seed)

        # 重置集群
        self.cluster.reset()

        # 重置任务队列
        self.task_queue = []
        self.running_tasks = []
        self.completed_tasks = []
        self.sla_violations = []

        # 重置时间
        self.current_time = 0.0

        # 重置统计
        self.episode_stats = {
            "total_tasks": 0,
            "completed_tasks": 0,
            "sla_violations": 0,
            "total_wait_time": 0.0,
            "total_energy": 0.0,
        }

        # 生成初始任务
        self._generate_initial_tasks()

        # 获取初始状态
        observation = self._get_observation()
        info = self._get_info()

        return observation, info

    def step(
        self,
        action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """执行一步调度

        Args:
            action: 调度动作 [task_idx, node_idx]

        Returns:
            observation: 新状态
            reward: 奖励
            terminated: 是否终止
            truncated: 是否截断
            info: 附加信息
        """
        task_idx, node_idx = action

        # 执行调度
        scheduled = False
        if task_idx < len(self.task_queue):
            task = self.task_queue[task_idx]
            node_id = list(self.cluster.nodes.keys())[node_idx]

            if self.cluster.can_allocate(task, node_id):
                if self.cluster.allocate(task, node_id, self.current_time):
                    self.task_queue.pop(task_idx)
                    self.running_tasks.append(task)
                    scheduled = True

        # 推进时间
        self._advance_time()

        # 更新运行中的任务
        self._update_running_tasks()

        # 生成新任务
        self._generate_new_tasks()

        # 计算奖励
        reward = self._compute_reward(scheduled)

        # 检查终止条件
        terminated = self.current_time >= self.time_limit
        truncated = False

        # 获取新状态
        observation = self._get_observation()
        info = self._get_info()
        info["scheduled"] = scheduled

        return observation, reward, terminated, truncated, info

    def _get_observation(self) -> np.ndarray:
        """获取当前状态观察"""
        # 节点状态
        node_state = self.cluster.get_state_vector().flatten()

        # 节点类型
        node_type = self.cluster.get_node_type_vector().flatten()

        # 任务队列
        task_queue_features = np.zeros((self.max_queue_size, 6), dtype=np.float32)
        for i, task in enumerate(self.task_queue[:self.max_queue_size]):
            task_queue_features[i] = [
                task.cpu_requirement / 32.0,  # 归一化
                task.gpu_requirement / 4.0,
                task.fpga_requirement / 2.0,
                task.memory_requirement / 128.0,
                (self.current_time - task.submit_time) / 3600.0,  # 等待时间(小时)
                task.priority / 10.0,
            ]
        task_queue_features = task_queue_features.flatten()

        # 全局特征
        utilization = self.cluster.get_utilization()
        global_features = np.array([
            utilization["cpu_utilization"],
            len(self.task_queue) / self.max_queue_size,
            self.current_time / self.time_limit,
            len(self.running_tasks) / len(self.cluster),
        ], dtype=np.float32)

        # 组合观察
        observation = np.concatenate([
            node_state,
            node_type,
            task_queue_features,
            global_features
        ])

        return observation.astype(np.float32)

    def _get_info(self) -> Dict[str, Any]:
        """获取附加信息"""
        utilization = self.cluster.get_utilization()
        return {
            "current_time": self.current_time,
            "queue_length": len(self.task_queue),
            "running_tasks": len(self.running_tasks),
            "completed_tasks": len(self.completed_tasks),
            "sla_violations": len(self.sla_violations),
            "cpu_utilization": utilization["cpu_utilization"],
            "gpu_utilization": utilization["gpu_utilization"],
            "fpga_utilization": utilization["fpga_utilization"],
            "total_power": self.cluster.get_total_power(),
        }

    def _compute_reward(self, scheduled: bool) -> float:
        """计算奖励

        Args:
            scheduled: 是否成功调度

        Returns:
            奖励值
        """
        # 吞吐量奖励
        throughput_reward = 1.0 if scheduled else 0.0

        # 利用率奖励
        utilization = self.cluster.get_utilization()
        utilization_reward = utilization["cpu_utilization"]

        # SLA奖励/惩罚
        sla_reward = 0.0
        for task in self.completed_tasks:
            if not task.is_sla_violated:
                sla_reward += 0.1
        for task in self.sla_violations:
            sla_reward -= 0.5

        # 能耗惩罚
        energy_penalty = -self.cluster.get_total_power() / 10000.0

        # 负载均衡惩罚
        utils = list(utilization.values())
        imbalance = np.std(utils) if len(utils) > 1 else 0.0
        imbalance_penalty = -imbalance

        # 组合奖励
        reward = (
            self.reward_weights.throughput * throughput_reward +
            self.reward_weights.utilization * utilization_reward +
            self.reward_weights.sla * sla_reward +
            self.reward_weights.energy * energy_penalty +
            self.reward_weights.imbalance * imbalance_penalty
        )

        # 归一化
        if self.reward_normalize:
            reward = reward / 10.0

        # 裁剪
        reward = np.clip(reward, self.reward_clip[0], self.reward_clip[1])

        return float(reward)

    def _advance_time(self) -> None:
        """推进时间"""
        self.current_time += self.decision_interval

    def _update_running_tasks(self) -> None:
        """更新运行中的任务，检查是否完成"""
        still_running = []
        for task in self.running_tasks:
            if task.end_time is not None and self.current_time >= task.end_time:
                # 任务完成
                self.cluster.deallocate(task)
                self.completed_tasks.append(task)
                self.episode_stats["completed_tasks"] += 1

                if task.is_sla_violated:
                    self.sla_violations.append(task)
                    self.episode_stats["sla_violations"] += 1

                if task.wait_time is not None:
                    self.episode_stats["total_wait_time"] += task.wait_time
            else:
                still_running.append(task)

        self.running_tasks = still_running

        # 更新能耗统计
        self.episode_stats["total_energy"] += (
            self.cluster.get_total_power() * self.decision_interval / 3600.0
        )

    def _generate_initial_tasks(self) -> None:
        """生成初始任务队列"""
        num_initial = np.random.randint(5, 15)
        for task in self.workload_generator.generate(num_initial, 100.0):
            self.task_queue.append(task)
            self.episode_stats["total_tasks"] += 1

    def _generate_new_tasks(self) -> None:
        """生成新到达的任务"""
        # 使用泊松过程生成新任务
        num_new = np.random.poisson(self.config.workload.arrival_rate / 60.0)
        for _ in range(num_new):
            task_type = "cpu_intensive"  # 默认类型
            task = self.workload_generator._create_task(
                task_type, self.current_time
            )
            self.task_queue.append(task)
            self.episode_stats["total_tasks"] += 1

    def render(self) -> Optional[Any]:
        """渲染环境"""
        if self.render_mode == "ansi":
            return self._render_text()
        elif self.render_mode == "human":
            print(self._render_text())
        return None

    def _render_text(self) -> str:
        """文本渲染"""
        utilization = self.cluster.get_utilization()
        return (
            f"Time: {self.current_time:.1f}s | "
            f"Queue: {len(self.task_queue)} | "
            f"Running: {len(self.running_tasks)} | "
            f"CPU: {utilization['cpu_utilization']:.1%} | "
            f"GPU: {utilization['gpu_utilization']:.1%} | "
            f"Power: {self.cluster.get_total_power():.0f}W"
        )

    def close(self) -> None:
        """关闭环境"""
        pass

    def get_cluster_state(self) -> Dict[str, Any]:
        """获取集群状态"""
        return {
            "nodes": {
                nid: {
                    "type": node.node_type.value,
                    "cpu_capacity": node.cpu_capacity,
                    "gpu_capacity": node.gpu_capacity,
                    "fpga_capacity": node.fpga_capacity,
                }
                for nid, node in self.cluster.nodes.items()
            },
            "states": {
                nid: {
                    "cpu_used": state.cpu_used,
                    "gpu_used": state.gpu_used,
                    "fpga_used": state.fpga_used,
                    "running_tasks": len(state.running_tasks),
                }
                for nid, state in self.cluster.node_states.items()
            },
        }

    def get_metrics(self) -> Dict[str, float]:
        """获取性能指标"""
        stats = self.episode_stats
        utilization = self.cluster.get_utilization()

        return {
            "resource_utilization": utilization["cpu_utilization"],
            "sla_violation_rate": (
                stats["sla_violations"] / max(1, stats["completed_tasks"])
            ),
            "avg_wait_time": (
                stats["total_wait_time"] / max(1, stats["completed_tasks"])
            ),
            "total_energy": stats["total_energy"],
            "throughput": stats["completed_tasks"] / max(1, self.current_time / 3600.0),
        }
