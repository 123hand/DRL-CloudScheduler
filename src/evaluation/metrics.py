"""
性能指标计算

定义和计算各种调度性能指标
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np


@dataclass
class EvaluationResult:
    """评估结果数据类"""
    algorithm_name: str
    scenario_name: str

    # 资源效率指标
    avg_cpu_utilization: float = 0.0
    avg_gpu_utilization: float = 0.0
    avg_fpga_utilization: float = 0.0
    resource_fragmentation: float = 0.0

    # 服务质量指标
    sla_violation_rate: float = 0.0
    avg_wait_time: float = 0.0
    avg_completion_time: float = 0.0

    # 经济效益指标
    total_energy: float = 0.0
    energy_per_task: float = 0.0

    # 调度性能指标
    total_tasks: int = 0
    completed_tasks: int = 0
    avg_decision_time: float = 0.0

    # 额外指标
    throughput: float = 0.0
    extra_metrics: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            "algorithm": self.algorithm_name,
            "scenario": self.scenario_name,
            "cpu_util": self.avg_cpu_utilization,
            "gpu_util": self.avg_gpu_utilization,
            "fpga_util": self.avg_fpga_utilization,
            "fragmentation": self.resource_fragmentation,
            "sla_violation": self.sla_violation_rate,
            "avg_wait_time": self.avg_wait_time,
            "avg_completion_time": self.avg_completion_time,
            "total_energy": self.total_energy,
            "energy_per_task": self.energy_per_task,
            "throughput": self.throughput,
            "completed_tasks": self.completed_tasks,
        }


class MetricsCalculator:
    """指标计算器"""

    def __init__(self):
        """初始化"""
        self.reset()

    def reset(self) -> None:
        """重置统计"""
        self.utilization_history: List[Dict[str, float]] = []
        self.wait_times: List[float] = []
        self.completion_times: List[float] = []
        self.sla_violations: int = 0
        self.total_tasks: int = 0
        self.completed_tasks: int = 0
        self.energy_consumption: float = 0.0
        self.decision_times: List[float] = []

    def update_utilization(self, utilization: Dict[str, float]) -> None:
        """更新利用率记录

        Args:
            utilization: 资源利用率字典
        """
        self.utilization_history.append(utilization.copy())

    def record_task_completion(
        self,
        wait_time: float,
        completion_time: float,
        is_sla_violated: bool
    ) -> None:
        """记录任务完成

        Args:
            wait_time: 等待时间
            completion_time: 完成时间
            is_sla_violated: 是否违反SLA
        """
        self.wait_times.append(wait_time)
        self.completion_times.append(completion_time)
        self.completed_tasks += 1

        if is_sla_violated:
            self.sla_violations += 1

    def record_decision_time(self, decision_time: float) -> None:
        """记录决策时间"""
        self.decision_times.append(decision_time)

    def add_energy(self, energy: float) -> None:
        """累加能耗"""
        self.energy_consumption += energy

    def calculate_fragmentation(self, utilization: Dict[str, float]) -> float:
        """计算资源碎片率

        Args:
            utilization: 资源利用率

        Returns:
            碎片率
        """
        if not utilization:
            return 0.0

        # 计算各资源的标准差
        values = list(utilization.values())
        if len(values) < 2:
            return 0.0

        # 碎片率定义为利用率的不均衡程度
        mean_util = np.mean(values)
        if mean_util == 0:
            return 0.0

        fragmentation = np.std(values) / mean_util
        return float(fragmentation)

    def get_results(
        self,
        algorithm_name: str,
        scenario_name: str,
        total_time: float = 1.0
    ) -> EvaluationResult:
        """计算并返回评估结果

        Args:
            algorithm_name: 算法名称
            scenario_name: 场景名称
            total_time: 总运行时间

        Returns:
            EvaluationResult: 评估结果
        """
        # 计算平均利用率
        if self.utilization_history:
            avg_utils = {}
            for key in self.utilization_history[0].keys():
                values = [u.get(key, 0) for u in self.utilization_history]
                avg_utils[key] = np.mean(values)

            avg_cpu = avg_utils.get("cpu_utilization", 0)
            avg_gpu = avg_utils.get("gpu_utilization", 0)
            avg_fpga = avg_utils.get("fpga_utilization", 0)
            fragmentation = self.calculate_fragmentation(avg_utils)
        else:
            avg_cpu = avg_gpu = avg_fpga = fragmentation = 0.0

        # 计算服务质量指标
        avg_wait_time = np.mean(self.wait_times) if self.wait_times else 0.0
        avg_completion_time = np.mean(self.completion_times) if self.completion_times else 0.0
        sla_violation_rate = self.sla_violations / max(1, self.completed_tasks)

        # 计算能耗效率
        energy_per_task = self.energy_consumption / max(1, self.completed_tasks)

        # 计算吞吐量
        throughput = self.completed_tasks / max(1, total_time / 3600.0)  # 任务/小时

        # 平均决策时间
        avg_decision_time = np.mean(self.decision_times) if self.decision_times else 0.0

        return EvaluationResult(
            algorithm_name=algorithm_name,
            scenario_name=scenario_name,
            avg_cpu_utilization=float(avg_cpu),
            avg_gpu_utilization=float(avg_gpu),
            avg_fpga_utilization=float(avg_fpga),
            resource_fragmentation=float(fragmentation),
            sla_violation_rate=float(sla_violation_rate),
            avg_wait_time=float(avg_wait_time),
            avg_completion_time=float(avg_completion_time),
            total_energy=float(self.energy_consumption),
            energy_per_task=float(energy_per_task),
            total_tasks=self.total_tasks,
            completed_tasks=self.completed_tasks,
            avg_decision_time=float(avg_decision_time),
            throughput=float(throughput),
        )
