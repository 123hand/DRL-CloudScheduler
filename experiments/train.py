"""
训练脚本

训练调度智能体
"""

import argparse
import os
import sys
from pathlib import Path
from datetime import datetime

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import numpy as np

from src.environment import CloudSchedulingEnv
from src.algorithms import get_algorithm
from src.utils.config import load_config
from src.utils.logger import setup_logger


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="训练调度智能体")

    parser.add_argument(
        "--algorithm",
        type=str,
        default="ppo",
        choices=["ppo", "dqn", "a3c"],
        help="算法类型"
    )

    parser.add_argument(
        "--env-config",
        type=str,
        default="default",
        help="环境配置名称"
    )

    parser.add_argument(
        "--algo-config",
        type=str,
        default=None,
        help="算法配置文件路径"
    )

    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=1000000,
        help="总训练步数"
    )

    parser.add_argument(
        "--eval-freq",
        type=int,
        default=10000,
        help="评估频率"
    )

    parser.add_argument(
        "--n-eval-episodes",
        type=int,
        default=10,
        help="评估回合数"
    )

    parser.add_argument(
        "--log-dir",
        type=str,
        default="logs",
        help="日志目录"
    )

    parser.add_argument(
        "--save-dir",
        type=str,
        default="models",
        help="模型保存目录"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子"
    )

    parser.add_argument(
        "--verbose",
        type=int,
        default=1,
        help="日志详细程度"
    )

    return parser.parse_args()


def main():
    """主函数"""
    args = parse_args()

    # 设置随机种子
    np.random.seed(args.seed)

    # 设置日志
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = Path(args.log_dir) / f"{args.algorithm}_{timestamp}"
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = setup_logger(
        name="train",
        log_file=str(log_dir / "train.log")
    )

    logger.info(f"开始训练: {args.algorithm}")
    logger.info(f"环境配置: {args.env_config}")
    logger.info(f"总步数: {args.total_timesteps}")

    # 加载环境配置
    env_config_path = project_root / "configs" / "environment" / f"{args.env_config}.yaml"
    if env_config_path.exists():
        env_config = load_config(env_config_path)
    else:
        logger.warning(f"环境配置文件不存在: {env_config_path}, 使用默认配置")
        env_config = None

    # 创建环境
    env = CloudSchedulingEnv(config=env_config)

    logger.info(f"环境创建成功: {env}")
    logger.info(f"观察空间: {env.observation_space}")
    logger.info(f"动作空间: {env.action_space}")

    # 加载算法配置
    if args.algo_config:
        algo_config = load_config(args.algo_config)
    else:
        algo_config_path = project_root / "configs" / "algorithms" / f"{args.algorithm}.yaml"
        if algo_config_path.exists():
            algo_config = load_config(algo_config_path)
        else:
            algo_config = None

    # 创建算法
    scheduler = get_algorithm(
        args.algorithm.upper(),
        env=env,
        config=algo_config
    )

    logger.info(f"算法创建成功: {scheduler}")

    # 设置评估环境
    eval_env = CloudSchedulingEnv(config=env_config)

    # 开始训练
    logger.info("开始训练...")

    try:
        scheduler.train(
            total_timesteps=args.total_timesteps,
            eval_env=eval_env,
            eval_freq=args.eval_freq,
            n_eval_episodes=args.n_eval_episodes,
        )

        logger.info("训练完成")

    except KeyboardInterrupt:
        logger.info("训练被用户中断")

    except Exception as e:
        logger.error(f"训练出错: {e}")
        raise

    # 保存模型
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    model_path = save_dir / f"{args.algorithm}_scheduler.zip"
    scheduler.save(str(model_path))

    logger.info(f"模型已保存: {model_path}")

    # 最终评估
    logger.info("进行最终评估...")

    from src.evaluation import Evaluator
    evaluator = Evaluator(verbose=args.verbose)

    result = evaluator.evaluate(
        scheduler=scheduler,
        env=eval_env,
        num_episodes=args.n_eval_episodes,
        deterministic=True
    )

    logger.info(f"评估结果: {result.to_dict()}")

    # 保存评估报告
    report_path = log_dir / "evaluation_report.md"
    evaluator.generate_report(result, str(report_path), format="markdown")

    logger.info(f"评估报告已保存: {report_path}")


if __name__ == "__main__":
    main()
