"""
算法对比器

提供多算法对比分析和可视化
"""

from typing import Any, Dict, List, Optional
import numpy as np

from src.algorithms.base import BaseScheduler
from src.evaluation.metrics import EvaluationResult
from src.evaluation.evaluator import Evaluator


class AlgorithmComparator:
    """算法对比分析器"""

    def __init__(
        self,
        env: Any,
        evaluator: Optional[Evaluator] = None
    ):
        """初始化对比器

        Args:
            env: 环境实例
            evaluator: 评估器实例
        """
        self.env = env
        self.evaluator = evaluator or Evaluator()
        self.results: Dict[str, EvaluationResult] = {}

    def add_result(self, name: str, result: EvaluationResult) -> None:
        """添加评估结果

        Args:
            name: 算法名称
            result: 评估结果
        """
        self.results[name] = result

    def run_comparison(
        self,
        schedulers: Dict[str, BaseScheduler],
        num_episodes: int = 10,
        scenarios: Optional[List[Dict]] = None
    ) -> Dict[str, EvaluationResult]:
        """运行对比实验

        Args:
            schedulers: 调度器字典
            num_episodes: 每个场景的回合数
            scenarios: 场景配置列表

        Returns:
            对比结果
        """
        if scenarios is None:
            # 默认场景
            scenarios = [{"name": "default", "config": {}}]

        all_results = {}

        for scenario in scenarios:
            scenario_name = scenario.get("name", "default")
            scenario_config = scenario.get("config", {})

            # 应用场景配置
            if scenario_config:
                self._apply_scenario_config(scenario_config)

            # 评估所有算法
            for name, scheduler in schedulers.items():
                scheduler.set_env(self.env)
                result = self.evaluator.evaluate(
                    scheduler=scheduler,
                    env=self.env,
                    num_episodes=num_episodes
                )
                result.scenario_name = scenario_name

                key = f"{name}_{scenario_name}"
                all_results[key] = result
                self.results[key] = result

        return all_results

    def _apply_scenario_config(self, config: Dict) -> None:
        """应用场景配置"""
        # 可以根据需要实现场景配置逻辑
        pass

    def get_ranking(
        self,
        metric: str = "throughput",
        higher_is_better: bool = True
    ) -> List[tuple]:
        """获取算法排名

        Args:
            metric: 排名依据的指标
            higher_is_better: 是否越高越好

        Returns:
            排名列表 [(algorithm, value), ...]
        """
        values = []
        for name, result in self.results.items():
            value = getattr(result, metric, 0)
            values.append((name, value))

        # 排序
        values.sort(key=lambda x: x[1], reverse=higher_is_better)

        return values

    def get_comparison_table(self) -> str:
        """生成对比表格

        Returns:
            Markdown格式的表格字符串
        """
        if not self.results:
            return "No results available."

        lines = [
            "| 算法 | CPU利用率 | GPU利用率 | SLA违反率 | 吞吐量 | 平均等待时间 |",
            "|------|-----------|-----------|-----------|--------|--------------|",
        ]

        for name, result in self.results.items():
            lines.append(
                f"| {name} | {result.avg_cpu_utilization:.1%} | "
                f"{result.avg_gpu_utilization:.1%} | "
                f"{result.sla_violation_rate:.1%} | "
                f"{result.throughput:.1f} | "
                f"{result.avg_wait_time:.1f}s |"
            )

        return '\n'.join(lines)

    def calculate_improvement(
        self,
        baseline_name: str,
        algorithm_name: str,
        metric: str = "throughput"
    ) -> float:
        """计算相对改进

        Args:
            baseline_name: 基线算法名称
            algorithm_name: 待比较算法名称
            metric: 比较指标

        Returns:
            改进百分比
        """
        if baseline_name not in self.results or algorithm_name not in self.results:
            raise ValueError("Algorithm not found in results.")

        baseline_value = getattr(self.results[baseline_name], metric, 0)
        algorithm_value = getattr(self.results[algorithm_name], metric, 0)

        if baseline_value == 0:
            return 0.0

        improvement = (algorithm_value - baseline_value) / baseline_value * 100
        return improvement

    def export_results(self, output_path: str, format: str = "csv") -> None:
        """导出结果

        Args:
            output_path: 输出路径
            format: 输出格式
        """
        self.evaluator.generate_report(self.results, output_path, format)
