# 接口定义

本文档定义了DRL-CloudScheduler各模块之间的接口规范，确保模块间的解耦和可测试性。

## 核心接口

### 1. 环境接口 (Gym Environment Interface)

所有调度环境必须实现以下接口：

```python
from abc import ABC, abstractmethod
from typing import Tuple, Dict, Any
import gymnasium as gym
import numpy as np

class BaseSchedulingEnv(gym.Env, ABC):
    """调度环境基类"""

    @abstractmethod
    def reset(
        self,
        seed: int = None,
        options: Dict[str, Any] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        重置环境到初始状态

        Args:
            seed: 随机种子
            options: 可选配置
                - workload_type: 工作负载类型
                - cluster_config: 集群配置

        Returns:
            observation: 初始状态观察
            info: 附加信息字典
        """
        pass

    @abstractmethod
    def step(
        self,
        action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        执行一步调度动作

        Args:
            action: 调度决策
                - 离散模式: task_id, node_id
                - 连续模式: resource_allocation_vector

        Returns:
            observation: 新的状态观察
            reward: 即时奖励
            terminated: 是否达到终止状态
            truncated: 是否截断（超时等）
            info: 附加信息
                - scheduled_tasks: 本步调度的任务
                - resource_usage: 资源使用情况
                - violations: SLA违反记录
        """
        pass

    @abstractmethod
    def render(self, mode: str = "human") -> Any:
        """
        渲染当前环境状态

        Args:
            mode: 渲染模式
                - "human": 显示到屏幕
                - "rgb_array": 返回图像数组
                - "ansi": 返回文本描述

        Returns:
            渲染结果（取决于mode）
        """
        pass

    @abstractmethod
    def get_cluster_state(self) -> Dict[str, Any]:
        """
        获取集群当前状态

        Returns:
            nodes: 各节点资源使用情况
            tasks: 运行中任务列表
            queue: 等待队列
        """
        pass

    @abstractmethod
    def get_metrics(self) -> Dict[str, float]:
        """
        获取累积性能指标

        Returns:
            resource_utilization: 平均资源利用率
            sla_violation_rate: SLA违反率
            avg_wait_time: 平均等待时间
            total_energy: 总能耗
        """
        pass
```

### 2. 算法接口 (Algorithm Interface)

所有调度算法必须实现以下接口：

```python
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
import numpy as np

class BaseScheduler(ABC):
    """调度算法基类"""

    @abstractmethod
    def select_action(
        self,
        observation: np.ndarray,
        deterministic: bool = False
    ) -> np.ndarray:
        """
        根据当前状态选择动作

        Args:
            observation: 环境状态观察
            deterministic: 是否确定性选择（测试时为True）

        Returns:
            action: 调度决策
        """
        pass

    @abstractmethod
    def update(
        self,
        rollout_buffer: Any,
        progress: float = 0
    ) -> Dict[str, float]:
        """
        根据收集的经验更新策略

        Args:
            rollout_buffer: 经验回放缓冲区
            progress: 训练进度 [0, 1]

        Returns:
            losses: 各项损失值
                - policy_loss: 策略损失
                - value_loss: 价值损失
                - entropy: 熵（探索程度）
        """
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """
        保存模型到指定路径

        Args:
            path: 模型保存路径
        """
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """
        从指定路径加载模型

        Args:
            path: 模型文件路径
        """
        pass

    def get_config(self) -> Dict[str, Any]:
        """
        获取算法配置

        Returns:
            配置字典
        """
        return {}
```

### 3. 工作负载生成器接口 (Workload Generator Interface)

```python
from abc import ABC, abstractmethod
from typing import List, Iterator
from dataclasses import dataclass

@dataclass
class Task:
    """任务定义"""
    task_id: str
    cpu_requirement: float      # CPU核数
    gpu_requirement: float      # GPU数量
    fpga_requirement: float     # FPGA数量
    memory_requirement: float   # 内存(GB)
    duration: float             # 预期运行时间(s)
    submit_time: float          # 提交时间
    deadline: float             # 截止时间
    priority: int               # 优先级 [1-10]
    affinity: List[str]         # 节点亲和性约束

class BaseWorkloadGenerator(ABC):
    """工作负载生成器基类"""

    @abstractmethod
    def generate(
        self,
        num_tasks: int,
        time_span: float,
        **kwargs
    ) -> List[Task]:
        """
        生成一批任务

        Args:
            num_tasks: 任务数量
            time_span: 时间跨度
            **kwargs: 其他参数
                - cpu_range: CPU需求范围
                - gpu_ratio: GPU任务比例
                - urgency_ratio: 紧急任务比例

        Returns:
            tasks: 任务列表
        """
        pass

    @abstractmethod
    def stream(
        self,
        duration: float,
        **kwargs
    ) -> Iterator[Task]:
        """
        流式生成任务（按时间顺序）

        Args:
            duration: 生成时长
            **kwargs: 其他参数

        Yields:
            task: 单个任务
        """
        pass
```

### 4. 集群模型接口 (Cluster Model Interface)

```python
from abc import ABC, abstractmethod
from typing import List, Dict, Optional
from dataclasses import dataclass
from enum import Enum

class NodeType(Enum):
    """节点类型枚举"""
    CPU = "cpu"
    GPU = "gpu"
    FPGA = "fpga"

@dataclass
class Node:
    """节点定义"""
    node_id: str
    node_type: NodeType
    cpu_capacity: float
    gpu_capacity: float
    fpga_capacity: float
    memory_capacity: float
    power_idle: float          # 空闲功耗(W)
    power_max: float           # 满载功耗(W)
    location: tuple            # 机架位置 (rack, row)

@dataclass
class NodeState:
    """节点运行状态"""
    cpu_used: float
    gpu_used: float
    fpga_used: float
    memory_used: float
    running_tasks: List[str]
    power_consumption: float

class BaseCluster(ABC):
    """集群模型基类"""

    @abstractmethod
    def add_node(self, node: Node) -> None:
        """添加节点到集群"""
        pass

    @abstractmethod
    def remove_node(self, node_id: str) -> None:
        """从集群移除节点"""
        pass

    @abstractmethod
    def can_allocate(
        self,
        task: Task,
        node_id: str
    ) -> bool:
        """
        检查是否可以在指定节点分配任务

        Args:
            task: 待分配任务
            node_id: 目标节点ID

        Returns:
            是否可以分配
        """
        pass

    @abstractmethod
    def allocate(
        self,
        task: Task,
        node_id: str
    ) -> bool:
        """
        在指定节点分配任务

        Args:
            task: 待分配任务
            node_id: 目标节点ID

        Returns:
            是否分配成功
        """
        pass

    @abstractmethod
    def deallocate(self, task_id: str) -> None:
        """
        释放任务占用的资源

        Args:
            task_id: 任务ID
        """
        pass

    @abstractmethod
    def get_state(self) -> Dict[str, NodeState]:
        """获取集群当前状态"""
        pass

    @abstractmethod
    def get_utilization(self) -> Dict[str, float]:
        """
        获取资源利用率

        Returns:
            cpu_utilization: CPU利用率
            gpu_utilization: GPU利用率
            fpga_utilization: FPGA利用率
            memory_utilization: 内存利用率
        """
        pass
```

### 5. 评估器接口 (Evaluator Interface)

```python
from abc import ABC, abstractmethod
from typing import Dict, List, Any
from dataclasses import dataclass

@dataclass
class EvaluationResult:
    """评估结果"""
    algorithm_name: str
    scenario_name: str

    # 资源效率指标
    avg_cpu_utilization: float
    avg_gpu_utilization: float
    avg_fpga_utilization: float
    resource_fragmentation: float

    # 服务质量指标
    sla_violation_rate: float
    avg_wait_time: float
    avg_completion_time: float

    # 经济效益指标
    total_energy: float
    energy_per_task: float

    # 调度性能指标
    total_tasks: int
    completed_tasks: int
    avg_decision_time: float

    # 额外信息
    extra_metrics: Dict[str, float]

class BaseEvaluator(ABC):
    """评估器基类"""

    @abstractmethod
    def evaluate(
        self,
        scheduler: BaseScheduler,
        env: BaseSchedulingEnv,
        num_episodes: int = 10,
        **kwargs
    ) -> EvaluationResult:
        """
        评估调度算法性能

        Args:
            scheduler: 调度算法实例
            env: 环境实例
            num_episodes: 评估回合数
            **kwargs: 其他参数

        Returns:
            result: 评估结果
        """
        pass

    @abstractmethod
    def compare(
        self,
        schedulers: Dict[str, BaseScheduler],
        env: BaseSchedulingEnv,
        num_episodes: int = 10
    ) -> Dict[str, EvaluationResult]:
        """
        对比多个调度算法

        Args:
            schedulers: 算法名称到实例的映射
            env: 环境实例
            num_episodes: 评估回合数

        Returns:
            results: 各算法的评估结果
        """
        pass

    @abstractmethod
    def generate_report(
        self,
        results: List[EvaluationResult],
        output_path: str
    ) -> None:
        """
        生成评估报告

        Args:
            results: 评估结果列表
            output_path: 输出路径
        """
        pass
```

## 数据结构定义

### 状态空间定义

```python
from typing import TypedDict, List
import numpy as np

class ClusterObservation(TypedDict):
    """集群状态观察"""
    # 节点资源使用率 [num_nodes, 4]
    # 4列: CPU, GPU, FPGA, Memory
    node_resources: np.ndarray

    # 节点功耗 [num_nodes]
    node_power: np.ndarray

    # 节点类型编码 [num_nodes, 3]
    # one-hot: [is_cpu, is_gpu, is_fpga]
    node_types: np.ndarray


class TaskObservation(TypedDict):
    """任务状态观察"""
    # 等待队列中的任务 [queue_size, 6]
    # 6列: CPU_req, GPU_req, FPGA_req, Mem_req, wait_time, priority
    task_queue: np.ndarray

    # 任务类型编码 [queue_size, 3]
    task_types: np.ndarray


class Observation(TypedDict):
    """完整状态观察"""
    cluster: ClusterObservation
    tasks: TaskObservation

    # 全局信息
    global_features: np.ndarray  # [avg_util, queue_length, time_elapsed, ...]

    # 可选的掩码
    action_mask: np.ndarray  # [num_nodes], 标记可用节点
```

### 动作空间定义

```python
from typing import Union
import numpy as np

class DiscreteAction(TypedDict):
    """离散动作"""
    task_idx: int        # 任务在队列中的索引
    node_id: int         # 目标节点索引


class ContinuousAction(TypedDict):
    """连续动作"""
    # 资源分配比例 [num_tasks_in_queue]
    allocation_weights: np.ndarray

    # 节点选择概率 [num_nodes]
    node_probs: np.ndarray


Action = Union[DiscreteAction, ContinuousAction]
```

### 奖励函数定义

```python
from dataclasses import dataclass

@dataclass
class RewardComponents:
    """奖励组成部分"""
    # 正向奖励
    throughput_reward: float      # 吞吐量奖励
    utilization_reward: float     # 利用率奖励
    sla_reward: float             # SLA满足奖励

    # 负向惩罚
    energy_penalty: float         # 能耗惩罚
    violation_penalty: float      # SLA违反惩罚
    imbalance_penalty: float      # 负载不均衡惩罚

    # 总奖励
    total: float

    def compute_total(self) -> float:
        """计算总奖励"""
        self.total = (
            self.throughput_reward +
            self.utilization_reward +
            self.sla_reward -
            self.energy_penalty -
            self.violation_penalty -
            self.imbalance_penalty
        )
        return self.total
```

## 配置接口

### 环境配置

```yaml
# configs/environment/default.yaml

cluster:
  num_cpu_nodes: 10
  num_gpu_nodes: 5
  num_fpga_nodes: 3

  cpu_node:
    cpu_cores: 32
    memory_gb: 128
    power_idle_w: 100
    power_max_w: 400

  gpu_node:
    cpu_cores: 16
    gpu_count: 4
    memory_gb: 256
    power_idle_w: 150
    power_max_w: 800

  fpga_node:
    cpu_cores: 8
    fpga_count: 2
    memory_gb: 64
    power_idle_w: 50
    power_max_w: 200

workload:
  type: "mixed"  # google_trace, synthetic, mixed
  arrival_rate: 10  # 任务/分钟
  duration_range: [60, 3600]  # 秒

  task_types:
    cpu_intensive:
      ratio: 0.5
      cpu_range: [4, 16]
      gpu_requirement: 0

    gpu_intensive:
      ratio: 0.3
      cpu_range: [2, 8]
      gpu_range: [1, 4]

    fpga_intensive:
      ratio: 0.2
      cpu_range: [1, 4]
      fpga_range: [1, 2]

simulation:
  time_limit: 86400  # 24小时
  decision_interval: 1.0  # 秒
```

### 算法配置

```yaml
# configs/algorithms/ppo.yaml

algorithm: "PPO"

network:
  encoder:
    type: "gnn"  # mlp, gnn, transformer
    hidden_sizes: [128, 128]

  policy_head:
    hidden_sizes: [64]

  value_head:
    hidden_sizes: [64]

training:
  total_timesteps: 1000000
  learning_rate: 3e-4
  n_steps: 2048
  batch_size: 64
  n_epochs: 10
  gamma: 0.99
  gae_lambda: 0.95
  clip_range: 0.2
  ent_coef: 0.01
  vf_coef: 0.5

reward_weights:
  throughput: 1.0
  utilization: 0.5
  sla: 2.0
  energy: -0.1
  imbalance: -0.2

curriculum:
  enabled: true
  stages:
    - workload_factor: 0.5
      duration: 100000
    - workload_factor: 0.75
      duration: 200000
    - workload_factor: 1.0
      duration: 700000
```

## API示例

### 训练示例

```python
from src.environment import CloudSchedulingEnv
from src.algorithms import PPOScheduler
from src.evaluation import Evaluator

# 创建环境
env = CloudSchedulingEnv(
    config_path="configs/environment/default.yaml"
)

# 创建智能体
agent = PPOScheduler(
    env=env,
    config_path="configs/algorithms/ppo.yaml"
)

# 训练
agent.train(
    total_timesteps=1000000,
    log_dir="logs/ppo_train",
    eval_freq=10000,
    eval_episodes=10
)

# 保存模型
agent.save("models/ppo_scheduler.zip")
```

### 评估示例

```python
from src.environment import CloudSchedulingEnv
from src.algorithms import PPOScheduler, DQNScheduler
from src.algorithms.baselines import FirstFit, BestFit, GeneticAlgorithm
from src.evaluation import Evaluator

# 创建环境和评估器
env = CloudSchedulingEnv(config_path="configs/environment/default.yaml")
evaluator = Evaluator()

# 加载算法
algorithms = {
    "PPO": PPOScheduler.load("models/ppo_scheduler.zip"),
    "DQN": DQNScheduler.load("models/dqn_scheduler.zip"),
    "First-Fit": FirstFit(),
    "Best-Fit": BestFit(),
    "Genetic": GeneticAlgorithm(population_size=50),
}

# 对比评估
results = evaluator.compare(
    algorithms,
    env,
    num_episodes=20
)

# 生成报告
evaluator.generate_report(
    results,
    output_path="reports/comparison_report.pdf"
)
```

### 可视化示例

```python
from visualization.app import launch_dashboard

# 启动可视化面板
launch_dashboard(
    model_path="models/ppo_scheduler.zip",
    env_config="configs/environment/default.yaml",
    port=8501
)
```
