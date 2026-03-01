"""
评估器

执行算法评估和对比实验
"""

import time
from typing import Any, Dict, List, Optional, Union
import numpy as np

from src.algorithms.base import BaseScheduler
from src.evaluation.metrics import MetricsCalculator, EvaluationResult


class Evaluator:
    """算法评估器"""

    def __init__(
        self,
        verbose: int = 1,
        log_dir: Optional[str] = None
    ):
        """初始化评估器

        Args:
            verbose: 日志详细程度
            log_dir: 日志目录
        """
        self.verbose = verbose
        self.log_dir = log_dir
        self.metrics_calculator = MetricsCalculator()

    def evaluate(
        self,
        scheduler: BaseScheduler,
        env: Any,
        num_episodes: int = 10,
        deterministic: bool = True,
        episode_callback: Optional[callable] = None
    ) -> EvaluationResult:
        """评估调度算法

        Args:
            scheduler: 调度算法实例
            env: 环境实例
            num_episodes: 评估回合数
            deterministic: 是否使用确定性策略
            episode_callback: 每回合回调函数

        Returns:
            EvaluationResult: 评估结果
        """
        results = []

        for episode in range(num_episodes):
            # 重置
            obs, info = env.reset()
            self.metrics_calculator.reset()

            done = False
            truncated = False
            total_reward = 0.0
            steps = 0

            while not done and not truncated:
                # 记录决策时间
                start_time = time.time()
                action = scheduler.select_action(obs, deterministic=deterministic)
                decision_time = time.time() - start_time
                self.metrics_calculator.record_decision_time(decision_time)

                # 执行动作
                obs, reward, done, truncated, info = env.step(action)
                total_reward += reward
                steps += 1

                # 更新指标
                utilization = env.cluster.get_utilization()
                self.metrics_calculator.update_utilization(utilization)
                self.metrics_calculator.add_energy(
                    env.cluster.get_total_power() * env.decision_interval / 3600.0
                )

                # 记录完成的任务
                if "completed_tasks" in info:
                    for task in env.completed_tasks:
                        if task.wait_time is not None:
                            self.metrics_calculator.record_task_completion(
                                task.wait_time,
                                task.end_time - task.submit_time if task.end_time else 0,
                                task.is_sla_violated
                            )

            # 计算本回合结果
            episode_result = self.metrics_calculator.get_results(
                algorithm_name=scheduler.__class__.__name__,
                scenario_name=f"episode_{episode}",
                total_time=env.current_time
            )
            episode_result.extra_metrics["total_reward"] = total_reward
            episode_result.extra_metrics["steps"] = steps

            results.append(episode_result)

            if self.verbose > 0:
                print(f"Episode {episode + 1}/{num_episodes}: "
                      f"Reward={total_reward:.2f}, "
                      f"Tasks={episode_result.completed_tasks}, "
                      f"SLA={episode_result.sla_violation_rate:.1%}")

            if episode_callback:
                episode_callback(episode, episode_result)

        # 聚合结果
        return self._aggregate_results(results)

    def _aggregate_results(
        self,
        results: List[EvaluationResult]
    ) -> EvaluationResult:
        """聚合多回合结果

        Args:
            results: 各回合结果列表

        Returns:
            聚合后的结果
        """
        if not results:
            return EvaluationResult("unknown", "aggregated")

        # 计算均值
        aggregated = EvaluationResult(
            algorithm_name=results[0].algorithm_name,
            scenario_name="aggregated"
        )

        fields = [
            "avg_cpu_utilization",
            "avg_gpu_utilization",
            "avg_fpga_utilization",
            "resource_fragmentation",
            "sla_violation_rate",
            "avg_wait_time",
            "avg_completion_time",
            "total_energy",
            "energy_per_task",
            "throughput",
            "completed_tasks",
            "avg_decision_time",
        ]

        for field in fields:
            values = [getattr(r, field) for r in results]
            mean_value = float(np.mean(values))
            setattr(aggregated, field, mean_value)

        aggregated.total_tasks = int(np.mean([r.total_tasks for r in results]))

        # 计算奖励的均值
        rewards = [r.extra_metrics.get("total_reward", 0) for r in results]
        aggregated.extra_metrics["avg_reward"] = float(np.mean(rewards))
        aggregated.extra_metrics["std_reward"] = float(np.std(rewards))

        return aggregated

    def compare(
        self,
        schedulers: Dict[str, BaseScheduler],
        env: Any,
        num_episodes: int = 10,
        deterministic: bool = True
    ) -> Dict[str, EvaluationResult]:
        """对比多个调度算法

        Args:
            schedulers: 算法名称到实例的映射
            env: 环境实例
            num_episodes: 评估回合数
            deterministic: 是否确定性策略

        Returns:
            各算法的评估结果
        """
        results = {}

        for name, scheduler in schedulers.items():
            if self.verbose > 0:
                print(f"\n{'='*50}")
                print(f"Evaluating: {name}")
                print(f"{'='*50}")

            # 为每个算法重置环境种子
            results[name] = self.evaluate(
                scheduler=scheduler,
                env=env,
                num_episodes=num_episodes,
                deterministic=deterministic
            )

        return results

    def generate_report(
        self,
        results: Union[EvaluationResult, Dict[str, EvaluationResult]],
        output_path: str,
        format: str = "markdown"
    ) -> None:
        """生成评估报告

        Args:
            results: 评估结果
            output_path: 输出路径
            format: 输出格式 (markdown, html, csv)
        """
        if isinstance(results, EvaluationResult):
            results = {"Algorithm": results}

        if format == "markdown":
            self._generate_markdown_report(results, output_path)
        elif format == "csv":
            self._generate_csv_report(results, output_path)
        else:
            raise ValueError(f"Unsupported format: {format}")

    def _generate_markdown_report(
        self,
        results: Dict[str, EvaluationResult],
        output_path: str
    ) -> None:
        """生成Markdown报告"""
        lines = [
            "# 调度算法评估报告\n",
            "## 结果对比\n",
            "| 算法 | CPU利用率 | GPU利用率 | SLA违反率 | 平均等待时间 | 吞吐量 |",
            "|------|-----------|-----------|-----------|--------------|--------|",
        ]

        for name, result in results.items():
            lines.append(
                f"| {name} | {result.avg_cpu_utilization:.1%} | "
                f"{result.avg_gpu_utilization:.1%} | "
                f"{result.sla_violation_rate:.1%} | "
                f"{result.avg_wait_time:.1f}s | "
                f"{result.throughput:.1f} |"
            )

        lines.append("\n## 详细指标\n")

        for name, result in results.items():
            lines.append(f"\n### {name}\n")
            lines.append(f"- 完成任务数: {result.completed_tasks}")
            lines.append(f"- 资源碎片率: {result.resource_fragmentation:.3f}")
            lines.append(f"- 总能耗: {result.total_energy:.2f} kWh")
            lines.append(f"- 平均决策时间: {result.avg_decision_time*1000:.2f} ms")

        # 写入文件
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))

        if self.verbose > 0:
            print(f"Report saved to {output_path}")

    def _generate_csv_report(
        self,
        results: Dict[str, EvaluationResult],
        output_path: str
    ) -> None:
        """生成CSV报告"""
        import csv

        fieldnames = [
            "algorithm", "cpu_util", "gpu_util", "fpga_util",
            "sla_violation", "avg_wait_time", "throughput",
            "energy", "completed_tasks"
        ]

        with open(output_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for name, result in results.items():
                writer.writerow({
                    "algorithm": name,
                    "cpu_util": result.avg_cpu_utilization,
                    "gpu_util": result.avg_gpu_utilization,
                    "fpga_util": result.avg_fpga_utilization,
                    "sla_violation": result.sla_violation_rate,
                    "avg_wait_time": result.avg_wait_time,
                    "throughput": result.throughput,
                    "energy": result.total_energy,
                    "completed_tasks": result.completed_tasks,
                })

        if self.verbose > 0:
            print(f"CSV report saved to {output_path}")
