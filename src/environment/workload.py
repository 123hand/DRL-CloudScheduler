"""
工作负载生成器

支持合成数据生成和Google Cloud Trace数据加载
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Iterator
import random
import numpy as np

from src.environment.types import Task, TaskType


class BaseWorkloadGenerator(ABC):
    """工作负载生成器基类"""

    @abstractmethod
    def generate(
        self,
        num_tasks: int,
        time_span: float,
        **kwargs
    ) -> List[Task]:
        """生成一批任务

        Args:
            num_tasks: 任务数量
            time_span: 时间跨度
            **kwargs: 其他参数

        Returns:
            任务列表
        """
        pass

    @abstractmethod
    def stream(
        self,
        duration: float,
        **kwargs
    ) -> Iterator[Task]:
        """流式生成任务

        Args:
            duration: 生成时长
            **kwargs: 其他参数

        Yields:
            任务对象
        """
        pass


class SyntheticWorkloadGenerator(BaseWorkloadGenerator):
    """合成工作负载生成器"""

    def __init__(
        self,
        task_types: Optional[Dict] = None,
        arrival_rate: float = 10.0,
        duration_range: tuple = (60, 3600),
        priority_distribution: Optional[Dict] = None,
        seed: Optional[int] = None
    ):
        """初始化生成器

        Args:
            task_types: 任务类型配置
            arrival_rate: 任务到达率 (任务/分钟)
            duration_range: 任务持续时间范围 (秒)
            priority_distribution: 优先级分布
            seed: 随机种子
        """
        self.task_types = task_types or self._default_task_types()
        self.arrival_rate = arrival_rate
        self.duration_range = duration_range
        self.priority_distribution = priority_distribution or self._default_priority()
        self.seed = seed
        self._task_counter = 0

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

    def _default_task_types(self) -> Dict:
        """默认任务类型配置"""
        return {
            "cpu_intensive": {
                "ratio": 0.5,
                "cpu_range": [4, 16],
                "gpu_requirement": 0,
                "fpga_requirement": 0,
                "memory_range": [4, 32],
            },
            "gpu_intensive": {
                "ratio": 0.3,
                "cpu_range": [2, 8],
                "gpu_range": [1, 4],
                "fpga_requirement": 0,
                "memory_range": [8, 64],
            },
            "fpga_intensive": {
                "ratio": 0.2,
                "cpu_range": [1, 4],
                "gpu_requirement": 0,
                "fpga_range": [1, 2],
                "memory_range": [2, 16],
            },
        }

    def _default_priority(self) -> Dict:
        """默认优先级分布"""
        return {
            "high": 0.2,
            "medium": 0.5,
            "low": 0.3,
        }

    def _sample_task_type(self) -> str:
        """随机采样任务类型"""
        r = random.random()
        cumsum = 0
        for type_name, config in self.task_types.items():
            cumsum += config["ratio"]
            if r <= cumsum:
                return type_name
        return list(self.task_types.keys())[-1]

    def _sample_priority(self) -> int:
        """随机采样优先级"""
        r = random.random()
        dist = self.priority_distribution

        if r <= dist["high"]:
            return random.randint(8, 10)
        elif r <= dist["high"] + dist["medium"]:
            return random.randint(4, 7)
        else:
            return random.randint(1, 3)

    def _sample_value(self, range_spec) -> float:
        """从范围规格中采样值"""
        if isinstance(range_spec, (list, tuple)):
            return random.uniform(range_spec[0], range_spec[1])
        return float(range_spec)

    def _create_task(
        self,
        task_type_name: str,
        submit_time: float,
        deadline_factor: float = 2.0
    ) -> Task:
        """创建单个任务

        Args:
            task_type_name: 任务类型名称
            submit_time: 提交时间
            deadline_factor: 截止时间因子

        Returns:
            任务对象
        """
        config = self.task_types[task_type_name]
        self._task_counter += 1

        # 生成任务属性
        cpu_req = self._sample_value(config["cpu_range"])
        memory_req = self._sample_value(config["memory_range"])
        duration = random.uniform(*self.duration_range)

        # GPU/FPGA需求
        gpu_req = 0.0
        fpga_req = 0.0
        if "gpu_range" in config:
            gpu_req = self._sample_value(config["gpu_range"])
        elif "gpu_requirement" in config:
            gpu_req = float(config["gpu_requirement"])

        if "fpga_range" in config:
            fpga_req = self._sample_value(config["fpga_range"])
        elif "fpga_requirement" in config:
            fpga_req = float(config["fpga_requirement"])

        # 确定任务类型枚举
        type_enum = {
            "cpu_intensive": TaskType.CPU_INTENSIVE,
            "gpu_intensive": TaskType.GPU_INTENSIVE,
            "fpga_intensive": TaskType.FPGA_INTENSIVE,
        }.get(task_type_name, TaskType.CPU_INTENSIVE)

        return Task(
            task_id=f"task_{self._task_counter:06d}",
            cpu_requirement=cpu_req,
            memory_requirement=memory_req,
            gpu_requirement=gpu_req,
            fpga_requirement=fpga_req,
            duration=duration,
            submit_time=submit_time,
            deadline=submit_time + duration * deadline_factor,
            priority=self._sample_priority(),
            task_type=type_enum,
        )

    def generate(
        self,
        num_tasks: int,
        time_span: float,
        deadline_factor: float = 2.0,
        **kwargs
    ) -> List[Task]:
        """生成一批任务

        Args:
            num_tasks: 任务数量
            time_span: 时间跨度
            deadline_factor: 截止时间因子
            **kwargs: 其他参数

        Returns:
            任务列表
        """
        tasks = []

        # 生成提交时间（泊松过程）
        intervals = np.random.exponential(
            60.0 / self.arrival_rate,  # 转换为秒
            num_tasks
        )
        submit_times = np.cumsum(intervals)

        # 缩放到时间跨度
        if submit_times[-1] > 0:
            submit_times = submit_times / submit_times[-1] * time_span

        for i, submit_time in enumerate(submit_times):
            task_type = self._sample_task_type()
            task = self._create_task(task_type, submit_time, deadline_factor)
            tasks.append(task)

        return tasks

    def stream(
        self,
        duration: float,
        deadline_factor: float = 2.0,
        **kwargs
    ) -> Iterator[Task]:
        """流式生成任务

        Args:
            duration: 生成时长
            deadline_factor: 截止时间因子
            **kwargs: 其他参数

        Yields:
            任务对象
        """
        current_time = 0.0

        while current_time < duration:
            # 生成下一个任务的到达间隔
            interval = np.random.exponential(60.0 / self.arrival_rate)
            current_time += interval

            if current_time > duration:
                break

            task_type = self._sample_task_type()
            task = self._create_task(task_type, current_time, deadline_factor)
            yield task


class GoogleTraceLoader(BaseWorkloadGenerator):
    """Google Cloud Trace数据加载器

    加载Google Cluster Data数据集
    """

    def __init__(
        self,
        data_path: str,
        normalize_resources: bool = True,
        time_scale: float = 1.0
    ):
        """初始化加载器

        Args:
            data_path: 数据文件路径
            normalize_resources: 是否归一化资源需求
            time_scale: 时间缩放因子
        """
        self.data_path = data_path
        self.normalize_resources = normalize_resources
        self.time_scale = time_scale
        self._data: List[Task] = []
        self._loaded = False

    def _load_data(self) -> None:
        """加载数据文件"""
        # TODO: 实现Google Trace数据加载
        # 这里提供框架，实际需要根据数据格式实现
        import os

        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found: {self.data_path}")

        # 模拟加载过程
        self._loaded = True

    def generate(
        self,
        num_tasks: int,
        time_span: float,
        **kwargs
    ) -> List[Task]:
        """从加载的数据中提取任务

        Args:
            num_tasks: 任务数量
            time_span: 时间跨度
            **kwargs: 其他参数

        Returns:
            任务列表
        """
        if not self._loaded:
            self._load_data()

        # TODO: 实现数据提取逻辑
        return self._data[:num_tasks]

    def stream(
        self,
        duration: float,
        **kwargs
    ) -> Iterator[Task]:
        """流式返回任务

        Args:
            duration: 时长
            **kwargs: 其他参数

        Yields:
            任务对象
        """
        if not self._loaded:
            self._load_data()

        for task in self._data:
            if task.submit_time > duration:
                break
            yield task
