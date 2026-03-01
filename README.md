# DRL-CloudScheduler - 深度强化学习云资源调度优化系统

基于深度强化学习的云计算资源调度优化研究项目，实现云数据中心的智能化资源调度。

## 项目简介

本项目使用深度强化学习（PPO算法）解决云计算数据中心的资源调度问题，支持异构资源（CPU/GPU/FPGA）的统一调度，实现资源利用率、服务质量和能耗成本的多目标优化。

## 核心特性

- 异构资源支持：CPU、GPU、FPGA统一调度
- 智能调度算法：基于PPO的深度强化学习方法
- 多目标优化：资源效率、服务质量、能耗成本
- 完整对比实验：传统算法、优化算法、多种DRL方法
- 可视化系统：实时监控、调度演示、对比分析

## 快速开始

### 环境要求

- Python 3.9+
- PyTorch 2.0+
- Stable-Baselines3

### 安装

```bash
# 克隆项目
git clone https://github.com/your-username/DRL-CloudScheduler.git
cd DRL-CloudScheduler

# 创建虚拟环境
python -m venv venv
source venv/bin/activate

# 安装依赖
pip install -r requirements.txt
pip install -e .
```

### 运行示例

```bash
# 训练PPO调度器
python experiments/train.py --algorithm ppo --env-config default

# 评估模型
python experiments/evaluate.py --model-path models/ppo_scheduler.zip

# 启动可视化
cd visualization && streamlit run app.py
```

## 项目结构

```
DRL-CloudScheduler/
├── configs/          # 配置文件
├── data/             # 数据目录
├── src/              # 源代码
│   ├── environment/  # 仿真环境
│   ├── algorithms/   # 调度算法
│   ├── evaluation/   # 评估模块
│   └── utils/        # 工具函数
├── visualization/    # 可视化系统
├── experiments/      # 实验脚本
├── tests/            # 测试代码
└── docs/             # 文档
```

## 文档

详细文档请查看 [.monkeycode/docs/](.monkeycode/docs/) 目录：

- [项目概述](.monkeycode/docs/INDEX.md)
- [架构设计](.monkeycode/docs/ARCHITECTURE.md)
- [接口定义](.monkeycode/docs/INTERFACES.md)
- [开发指南](.monkeycode/docs/DEVELOPER_GUIDE.md)
- [学习路径](.monkeycode/docs/LEARNING_PATH.md)
- [论文大纲](.monkeycode/docs/THESIS_OUTLINE.md)

## 许可证

MIT License
