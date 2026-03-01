"""
算法模块测试
"""

import pytest
import numpy as np

from src.algorithms.baselines import FirstFitScheduler, BestFitScheduler, RandomScheduler


class TestBaselines:
    """基线算法测试"""

    def test_first_fit_scheduler_creation(self):
        """测试First-Fit调度器创建"""
        scheduler = FirstFitScheduler()
        assert scheduler.name == "FirstFit"

    def test_best_fit_scheduler_creation(self):
        """测试Best-Fit调度器创建"""
        scheduler = BestFitScheduler()
        assert scheduler.name == "BestFit"

    def test_random_scheduler_creation(self):
        """测试随机调度器创建"""
        scheduler = RandomScheduler(seed=42)
        assert scheduler.name == "Random"

    def test_scheduler_save_load(self):
        """测试保存加载（规则算法）"""
        scheduler = FirstFitScheduler()

        # 规则算法不需要实际保存
        scheduler.save("test_model.zip")
        scheduler.load("test_model.zip")

        assert True  # 无异常即通过


class TestAlgorithmConfig:
    """算法配置测试"""

    def test_get_config(self):
        """测试获取配置"""
        scheduler = FirstFitScheduler()
        config = scheduler.get_config()

        assert "algorithm" in config
        assert config["algorithm"] == "FirstFit"
