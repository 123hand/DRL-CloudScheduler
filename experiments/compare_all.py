"""
全量对比实验脚本

运行所有算法的对比实验
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np

from src.environment import CloudSchedulingEnv
from src.algorithms import (
    PPOScheduler,
    DQNScheduler,
    FirstFitScheduler,
    BestFitScheduler,
    GeneticScheduler,
)
from src.evaluation import Evaluator, AlgorithmComparator
from src.utils.config import load_config
from src.utils.logger import setup_logger


def parse_args():
    """解析参数"""
    parser = argparse.ArgumentParser(description="算法对比实验")

    parser.add_argument(
        "--algorithms",
        type=str,
        default="ppo,dqn,first_fit,best_fit,genetic",
        help="要对比的算法列表，逗号分隔"
    )

    parser.add_argument(
        "--env-config",
        type=str,
        default="default",
        help="环境配置"
    )

    parser.add_argument(
        "--num-episodes",
        type=int,
        default=20,
        help="每个算法的评估回合数"
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="reports",
        help="输出目录"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子"
    )

    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()

    np.random.seed(args.seed)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / f"comparison_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(
        name="compare",
        log_file=str(output_dir / "comparison.log")
    )

    logger.info(f"开始对比实验: {args.algorithms}")

    # 加载环境配置
    env_config_path = project_root / "configs" / "environment" / f"{args.env_config}.yaml"
    env_config = load_config(env_config_path) if env_config_path.exists() else None

    # 创建环境
    env = CloudSchedulingEnv(config=env_config)

    # 准备算法
    algorithm_names = [a.strip() for a in args.algorithms.split(",")]

    schedulers = {}

    for name in algorithm_names:
        if name.lower() == "ppo":
            # 检查是否有预训练模型
            model_path = project_root / "models" / "ppo_scheduler.zip"
            if model_path.exists():
                schedulers["PPO"] = PPOScheduler.load_from_path(str(model_path), env=env)
            else:
                logger.warning("PPO模型不存在，跳过")
        elif name.lower() == "dqn":
            model_path = project_root / "models" / "dqn_scheduler.zip"
            if model_path.exists():
                schedulers["DQN"] = DQNScheduler.load_from_path(str(model_path), env=env)
            else:
                logger.warning("DQN模型不存在，跳过")
        elif name.lower() == "first_fit":
            schedulers["FirstFit"] = FirstFitScheduler(env=env)
        elif name.lower() == "best_fit":
            schedulers["BestFit"] = BestFitScheduler(env=env)
        elif name.lower() == "genetic":
            schedulers["Genetic"] = GeneticScheduler(env=env)

    if not schedulers:
        logger.error("没有可用的算法进行对比")
        return

    logger.info(f"参与对比的算法: {list(schedulers.keys())}")

    # 运行对比
    evaluator = Evaluator(verbose=1)
    comparator = AlgorithmComparator(env, evaluator)

    results = comparator.run_comparison(
        schedulers=schedulers,
        num_episodes=args.num_episodes
    )

    # 输出结果
    logger.info("\n" + comparator.get_comparison_table())

    # 保存报告
    report_path = output_dir / "comparison_report.md"
    evaluator.generate_report(results, str(report_path), format="markdown")

    csv_path = output_dir / "comparison_results.csv"
    evaluator.generate_report(results, str(csv_path), format="csv")

    logger.info(f"报告已保存到: {output_dir}")


if __name__ == "__main__":
    main()
