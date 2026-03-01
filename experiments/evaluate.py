"""
评估脚本

评估训练好的调度模型
"""

import argparse
import sys
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np

from src.environment import CloudSchedulingEnv
from src.algorithms import get_algorithm
from src.evaluation import Evaluator
from src.utils.config import load_config
from src.utils.logger import setup_logger


def parse_args():
    """解析参数"""
    parser = argparse.ArgumentParser(description="评估调度模型")

    parser.add_argument(
        "--model-path",
        type=str,
        required=True,
        help="模型文件路径"
    )

    parser.add_argument(
        "--algorithm",
        type=str,
        default="ppo",
        help="算法类型"
    )

    parser.add_argument(
        "--env-config",
        type=str,
        default="default",
        help="环境配置名称"
    )

    parser.add_argument(
        "--num-episodes",
        type=int,
        default=20,
        help="评估回合数"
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

    logger = setup_logger(name="evaluate")

    logger.info(f"加载模型: {args.model_path}")

    # 加载环境配置
    env_config_path = project_root / "configs" / "environment" / f"{args.env_config}.yaml"
    env_config = load_config(env_config_path) if env_config_path.exists() else None

    # 创建环境
    env = CloudSchedulingEnv(config=env_config)

    # 加载模型
    algorithm_class = get_algorithm(args.algorithm.upper())
    scheduler = algorithm_class.load_from_path(args.model_path, env=env)

    logger.info("模型加载成功")

    # 评估
    evaluator = Evaluator(verbose=1)

    result = evaluator.evaluate(
        scheduler=scheduler,
        env=env,
        num_episodes=args.num_episodes,
        deterministic=True
    )

    logger.info(f"评估完成: {result.to_dict()}")

    # 保存报告
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report_path = output_dir / "evaluation_report.md"
    evaluator.generate_report(result, str(report_path), format="markdown")

    logger.info(f"报告已保存: {report_path}")


if __name__ == "__main__":
    main()
