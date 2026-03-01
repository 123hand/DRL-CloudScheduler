"""
快速开始示例

展示基本的使用方法
"""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np

from src.environment import CloudSchedulingEnv
from src.algorithms import FirstFitScheduler, BestFitScheduler
from src.evaluation import Evaluator


def main():
    """演示基本用法"""
    print("=" * 60)
    print("DRL-CloudScheduler 快速开始示例")
    print("=" * 60)

    # 1. 创建环境
    print("\n1. 创建环境...")
    env = CloudSchedulingEnv()  # 使用默认配置
    print(f"   环境: {env}")
    print(f"   观察空间: {env.observation_space.shape}")
    print(f"   动作空间: {env.action_space}")

    # 2. 测试环境
    print("\n2. 测试环境交互...")
    obs, info = env.reset()
    print(f"   初始观察形状: {obs.shape}")
    print(f"   初始信息: {list(info.keys())}")

    # 执行几步随机动作
    total_reward = 0
    for i in range(10):
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        if done or truncated:
            break

    print(f"   10步后累积奖励: {total_reward:.2f}")

    # 3. 测试传统算法
    print("\n3. 测试传统算法...")

    # First-Fit
    env.reset()
    ff_scheduler = FirstFitScheduler(env=env)
    evaluator = Evaluator(verbose=0)

    ff_result = evaluator.evaluate(
        scheduler=ff_scheduler,
        env=env,
        num_episodes=5,
        deterministic=True
    )

    print(f"   First-Fit 结果:")
    print(f"     - CPU利用率: {ff_result.avg_cpu_utilization:.1%}")
    print(f"     - SLA违反率: {ff_result.sla_violation_rate:.1%}")
    print(f"     - 吞吐量: {ff_result.throughput:.1f} 任务/小时")

    # Best-Fit
    env.reset()
    bf_scheduler = BestFitScheduler(env=env)

    bf_result = evaluator.evaluate(
        scheduler=bf_scheduler,
        env=env,
        num_episodes=5,
        deterministic=True
    )

    print(f"   Best-Fit 结果:")
    print(f"     - CPU利用率: {bf_result.avg_cpu_utilization:.1%}")
    print(f"     - SLA违反率: {bf_result.sla_violation_rate:.1%}")
    print(f"     - 吞吐量: {bf_result.throughput:.1f} 任务/小时")

    # 4. 对比结果
    print("\n4. 算法对比...")
    results = {
        "FirstFit": ff_result,
        "BestFit": bf_result
    }

    print(f"\n   {'算法':<12} {'CPU利用率':<12} {'吞吐量':<12} {'SLA违反率':<12}")
    print(f"   {'-'*12} {'-'*12} {'-'*12} {'-'*12}")
    for name, result in results.items():
        print(f"   {name:<12} {result.avg_cpu_utilization:<12.1%} "
              f"{result.throughput:<12.1f} {result.sla_violation_rate:<12.1%}")

    print("\n" + "=" * 60)
    print("示例完成！")
    print("\n下一步:")
    print("  - 运行训练: python experiments/train.py --algorithm ppo")
    print("  - 启动可视化: cd visualization && streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
