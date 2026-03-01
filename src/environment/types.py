"""
数据类型定义

定义任务、节点等核心数据结构
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class NodeType(Enum):
    """节点类型枚举"""

    CPU = "cpu"
    GPU = "gpu"
    FPGA = "fpga"


class TaskType(Enum):
    """任务类型枚举"""

    CPU_INTENSIVE = "cpu_intensive"
    GPU_INTENSIVE = "gpu_intensive"
    FPGA_INTENSIVE = "fpga_intensive"
    MIXED = "mixed"


@dataclass
class Node:
    """节点定义"""

    node_id: str
    node_type: NodeType
    cpu_capacity: float
    memory_capacity: float
    gpu_capacity: float = 0.0
    fpga_capacity: float = 0.0
    power_idle: float = 100.0
    power_max: float = 400.0
    location: tuple = (0, 0)

    def __post_init__(self):
        """初始化后验证"""
        if self.cpu_capacity <= 0:
            raise ValueError("CPU capacity must be positive")
        if self.memory_capacity <= 0:
            raise ValueError("Memory capacity must be positive")


@dataclass
class NodeState:
    """节点运行状态"""

    node_id: str
    cpu_used: float = 0.0
    gpu_used: float = 0.0
    fpga_used: float = 0.0
    memory_used: float = 0.0
    running_tasks: List[str] = field(default_factory=list)
    power_consumption: float = 0.0

    @property
    def cpu_available(self) -> float:
        """可用CPU资源"""
        return max(0, self.cpu_capacity - self.cpu_used)

    @property
    def gpu_available(self) -> float:
        """可用GPU资源"""
        return max(0, self.gpu_capacity - self.gpu_used)

    @property
    def fpga_available(self) -> float:
        """可用FPGA资源"""
        return max(0, self.fpga_capacity - self.fpga_used)

    @property
    def memory_available(self) -> float:
        """可用内存"""
        return max(0, self.memory_capacity - self.memory_used)

    # 需要在使用前设置这些属性
    cpu_capacity: float = field(init=False, default=0.0)
    gpu_capacity: float = field(init=False, default=0.0)
    fpga_capacity: float = field(init=False, default=0.0)
    memory_capacity: float = field(init=False, default=0.0)

    def set_capacities(
        self,
        cpu: float,
        memory: float,
        gpu: float = 0.0,
        fpga: float = 0.0
    ):
        """设置容量"""
        self.cpu_capacity = cpu
        self.memory_capacity = memory
        self.gpu_capacity = gpu
        self.fpga_capacity = fpga


@dataclass
class Task:
    """任务定义"""

    task_id: str
    cpu_requirement: float
    memory_requirement: float
    duration: float
    submit_time: float
    task_type: TaskType = TaskType.CPU_INTENSIVE
    gpu_requirement: float = 0.0
    fpga_requirement: float = 0.0
    deadline: Optional[float] = None
    priority: int = 5
    affinity: List[str] = field(default_factory=list)
    anti_affinity: List[str] = field(default_factory=list)

    # 运行时状态
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    assigned_node: Optional[str] = None
    is_completed: bool = False

    def __post_init__(self):
        """初始化后验证和设置默认值"""
        if self.cpu_requirement <= 0:
            raise ValueError("CPU requirement must be positive")
        if self.duration <= 0:
            raise ValueError("Duration must be positive")
        if self.priority < 1 or self.priority > 10:
            raise ValueError("Priority must be between 1 and 10")

        # 如果没有设置截止时间，设置为预期时长的2倍
        if self.deadline is None:
            self.deadline = self.submit_time + self.duration * 2.0

    @property
    def is_gpu_task(self) -> bool:
        """是否为GPU任务"""
        return self.gpu_requirement > 0

    @property
    def is_fpga_task(self) -> bool:
        """是否为FPGA任务"""
        return self.fpga_requirement > 0

    @property
    def wait_time(self) -> Optional[float]:
        """等待时间"""
        if self.start_time is None:
            return None
        return self.start_time - self.submit_time

    @property
    def is_sla_violated(self) -> bool:
        """是否违反SLA"""
        if self.end_time is None or self.deadline is None:
            return False
        return self.end_time > self.deadline
