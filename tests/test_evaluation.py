"""
评估模块测试
"""

import pytest
import numpy as np

from src.evaluation.metrics import MetricsCalculator, EvaluationResult


class TestMetricsCalculator:
    """指标计算器测试"""

    def test_create_calculator(self):
        """测试创建计算器"""
        calc = MetricsCalculator()
        assert len(calc.utilization_history) == 0

    def test_update_utilization(self):
        """测试更新利用率"""
        calc = MetricsCalculator()

        calc.update_utilization({"cpu": 0.5, "gpu": 0.3})
        calc.update_utilization({"cpu": 0.6, "gpu": 0.4})

        assert len(calc.utilization_history) == 2

    def test_record_task_completion(self):
        """测试记录任务完成"""
        calc = MetricsCalculator()

        calc.record_task_completion(
            wait_time=10.0,
            completion_time=100.0,
            is_sla_violated=False
        )

        assert calc.completed_tasks == 1
        assert calc.sla_violations == 0

        calc.record_task_completion(
            wait_time=20.0,
            completion_time=150.0,
            is_sla_violated=True
        )

        assert calc.completed_tasks == 2
        assert calc.sla_violations == 1

    def test_get_results(self):
        """测试获取结果"""
        calc = MetricsCalculator()

        calc.update_utilization({"cpu_utilization": 0.5})
        calc.record_task_completion(10.0, 100.0, False)

        result = calc.get_results("TestAlgorithm", "test_scenario")

        assert result.algorithm_name == "TestAlgorithm"
        assert result.scenario_name == "test_scenario"

    def test_calculate_fragmentation(self):
        """测试计算碎片率"""
        calc = MetricsCalculator()

        # 均衡利用率
        util1 = {"cpu": 0.5, "gpu": 0.5}
        frag1 = calc.calculate_fragmentation(util1)

        # 不均衡利用率
        util2 = {"cpu": 0.9, "gpu": 0.1}
        frag2 = calc.calculate_fragmentation(util2)

        # 不均衡应该有更高的碎片率
        assert frag2 > frag1


class TestEvaluationResult:
    """评估结果测试"""

    def test_create_result(self):
        """测试创建结果"""
        result = EvaluationResult(
            algorithm_name="PPO",
            scenario_name="test"
        )

        assert result.algorithm_name == "PPO"
        assert result.avg_cpu_utilization == 0.0

    def test_to_dict(self):
        """测试转换为字典"""
        result = EvaluationResult(
            algorithm_name="PPO",
            scenario_name="test",
            avg_cpu_utilization=0.75,
            throughput=85.0
        )

        d = result.to_dict()

        assert isinstance(d, dict)
        assert d["algorithm"] == "PPO"
        assert d["cpu_util"] == 0.75
        assert d["throughput"] == 85.0
