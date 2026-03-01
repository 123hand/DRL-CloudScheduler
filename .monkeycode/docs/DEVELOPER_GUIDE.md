# 开发指南

## 环境要求

### 系统要求

- **操作系统**: Ubuntu 20.04+ / macOS 11+ / Windows 10+ (WSL2)
- **Python**: 3.9 - 3.11
- **内存**: 至少 8GB RAM（推荐 16GB）
- **存储**: 至少 10GB 可用空间

### 软件依赖

#### 必需软件

| 软件 | 版本 | 用途 |
|------|------|------|
| Python | 3.9+ | 主要开发语言 |
| pip | 21.0+ | 包管理器 |
| Git | 2.30+ | 版本控制 |
| Java | 11+ | CloudSim运行环境 |

#### 可选软件

| 软件 | 用途 |
|------|------|
| Docker | 容器化部署 |
| Poetry | 依赖管理（替代pip） |
| Make | 构建自动化 |

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/your-username/DRL-CloudScheduler.git
cd DRL-CloudScheduler
```

### 2. 创建虚拟环境

```bash
# 使用 venv
python -m venv venv
source venv/bin/activate  # Linux/macOS
# 或 venv\Scripts\activate  # Windows

# 或使用 conda
conda create -n drl-cloud python=3.9
conda activate drl-cloud
```

### 3. 安装依赖

```bash
# 安装 Python 依赖
pip install -r requirements.txt

# 安装项目包
pip install -e .
```

### 4. 安装 CloudSim

```bash
# 运行安装脚本
bash scripts/setup_cloudsim.sh

# 或手动安装
# 1. 下载 CloudSim: https://github.com/Cloudslab/cloudsim
# 2. 解压到 libs/cloudsim/
# 3. 配置 Py4J 网关
```

### 5. 下载数据

```bash
# 下载 Google Cloud Trace 数据
bash scripts/download_data.sh

# 或手动下载
# https://github.com/google/cluster-data
```

### 6. 验证安装

```bash
# 运行测试
python -m pytest tests/

# 运行示例
python examples/quick_start.py
```

## 项目结构说明

```
DRL-CloudScheduler/
├── configs/                    # 配置文件目录
│   ├── environment/           # 环境配置
│   │   ├── default.yaml       # 默认配置
│   │   ├── small.yaml         # 小规模测试
│   │   └── large.yaml         # 大规模实验
│   ├── algorithms/            # 算法配置
│   │   ├── ppo.yaml           # PPO配置
│   │   ├── dqn.yaml           # DQN配置
│   │   └── a3c.yaml           # A3C配置
│   └── experiments/           # 实验配置
│       ├── baseline.yaml      # 基线对比
│       └── ablation.yaml      # 消融实验
│
├── data/                       # 数据目录
│   ├── google_cloud_trace/    # Google数据集
│   ├── synthetic/             # 合成数据
│   └── processed/             # 处理后数据
│
├── src/                        # 源代码
│   ├── environment/           # 环境模块
│   ├── algorithms/            # 算法模块
│   ├── evaluation/            # 评估模块
│   └── utils/                 # 工具函数
│
├── visualization/              # 可视化
│   ├── app.py                 # Streamlit应用
│   └── pages/                 # 页面组件
│
├── experiments/                # 实验脚本
│   ├── train.py               # 训练入口
│   ├── evaluate.py            # 评估脚本
│   └── compare_all.py         # 全量对比
│
├── tests/                      # 测试代码
│   ├── test_environment.py
│   ├── test_algorithms.py
│   └── test_evaluation.py
│
├── docs/                       # 文档
├── scripts/                    # 辅助脚本
├── logs/                       # 日志输出
├── models/                     # 模型保存
└── reports/                    # 实验报告
```

## 开发规范

### 代码风格

本项目遵循以下代码规范：

```bash
# 使用 black 格式化代码
black src/ tests/

# 使用 isort 排序导入
isort src/ tests/

# 使用 flake8 检查代码质量
flake8 src/ tests/

# 使用 mypy 类型检查
mypy src/
```

### 命名规范

| 类型 | 规范 | 示例 |
|------|------|------|
| 模块 | 小写下划线 | `cloudsim_wrapper.py` |
| 类 | 大驼峰 | `CloudSchedulingEnv` |
| 函数 | 小写下划线 | `get_cluster_state()` |
| 变量 | 小写下划线 | `cpu_utilization` |
| 常量 | 全大写下划线 | `MAX_EPISODE_STEPS` |
| 私有属性 | 单下划线前缀 | `_internal_state` |

### 文档字符串

使用 Google 风格的文档字符串：

```python
def allocate_task(task: Task, node_id: str) -> bool:
    """在指定节点上分配任务。

    Args:
        task: 待分配的任务对象。
        node_id: 目标节点的唯一标识符。

    Returns:
        如果任务成功分配返回 True，否则返回 False。

    Raises:
        ValueError: 如果节点不存在或资源不足。

    Example:
        >>> task = Task(cpu_requirement=4, ...)
        >>> success = allocate_task(task, "node-001")
        >>> print(success)
        True
    """
    pass
```

### 类型注解

使用 Python 类型注解提高代码可读性：

```python
from typing import Dict, List, Optional, Tuple
import numpy as np

def process_observation(
    observation: np.ndarray,
    mask: Optional[np.ndarray] = None
) -> Tuple[Dict[str, np.ndarray], List[int]]:
    """处理状态观察。"""
    pass
```

### 提交规范

使用 Conventional Commits 规范：

```
<type>(<scope>): <subject>

<body>

<footer>
```

**类型 (type)**:
- `feat`: 新功能
- `fix`: Bug 修复
- `docs`: 文档更新
- `style`: 代码格式（不影响功能）
- `refactor`: 重构
- `test`: 测试相关
- `chore`: 构建/工具

**示例**:

```
feat(environment): add GPU node support

- Add GPU node type to cluster model
- Implement GPU resource tracking
- Update workload generator for GPU tasks

Closes #42
```

## 常见任务

### 添加新的调度算法

1. 在 `src/algorithms/` 下创建新目录：

```bash
mkdir src/algorithms/new_algorithm
touch src/algorithms/new_algorithm/__init__.py
touch src/algorithms/new_algorithm/policy.py
```

2. 实现调度器类：

```python
# src/algorithms/new_algorithm/policy.py
from src.algorithms.base import BaseScheduler

class NewScheduler(BaseScheduler):
    def __init__(self, env, config):
        super().__init__(env, config)
        # 初始化代码

    def select_action(self, observation, deterministic=False):
        # 实现动作选择逻辑
        pass

    def update(self, rollout_buffer, progress=0):
        # 实现策略更新逻辑
        pass
```

3. 添加配置文件：

```yaml
# configs/algorithms/new_algorithm.yaml
algorithm: "NewAlgorithm"
# ... 其他配置
```

4. 注册算法：

```python
# src/algorithms/__init__.py
from src.algorithms.new_algorithm import NewScheduler

ALGORITHM_REGISTRY = {
    "PPO": PPOScheduler,
    "DQN": DQNScheduler,
    "NewAlgorithm": NewScheduler,
}
```

### 添加新的工作负载类型

1. 创建生成器类：

```python
# src/environment/workload/custom_generator.py
from src.environment.workload.base import BaseWorkloadGenerator

class CustomGenerator(BaseWorkloadGenerator):
    def generate(self, num_tasks, time_span, **kwargs):
        # 实现生成逻辑
        pass
```

2. 添加配置：

```yaml
# configs/environment/custom.yaml
workload:
  type: "custom"
  # 自定义参数
```

### 运行实验

```bash
# 单个实验
python experiments/train.py \
    --algorithm ppo \
    --env-config default \
    --total-timesteps 1000000

# 批量实验
python experiments/compare_all.py \
    --algorithms ppo,dqn,first_fit,best_fit \
    --env-config default \
    --num-episodes 20

# 超参数搜索
python experiments/hyperparameter_search.py \
    --algorithm ppo \
    --param-range learning_rate:1e-5:1e-3 \
    --num-trials 10
```

### 启动可视化

```bash
# 启动 Streamlit 应用
cd visualization
streamlit run app.py

# 指定端口
streamlit run app.py --server.port 8502

# 后台运行
nohup streamlit run app.py &

# 使用 Docker
docker build -t drl-viz .
docker run -p 8501:8501 drl-viz
```

## 构建与发布

### 运行测试

```bash
# 运行所有测试
pytest tests/

# 运行特定测试
pytest tests/test_environment.py -v

# 生成覆盖率报告
pytest tests/ --cov=src --cov-report=html

# 运行集成测试
pytest tests/integration/ -v --slow
```

### 构建文档

```bash
# 安装文档依赖
pip install -r docs/requirements.txt

# 构建 HTML 文档
cd docs
make html

# 本地预览
open build/html/index.html
```

### 打包发布

```bash
# 构建分发包
python -m build

# 发布到 PyPI（可选）
python -m twine upload dist/*
```

## 调试技巧

### 使用日志

```python
from src.utils.logger import get_logger

logger = get_logger(__name__)

logger.debug("调试信息")
logger.info("一般信息")
logger.warning("警告信息")
logger.error("错误信息")
```

### 使用调试器

```python
# 在代码中设置断点
import pdb; pdb.set_trace()

# 或使用 ipdb（更友好）
import ipdb; ipdb.set_trace()

# 或使用 breakpoint()（Python 3.7+）
breakpoint()
```

### 可视化调试

```python
# 可视化集群状态
from src.evaluation.visualizer import plot_cluster_state

plot_cluster_state(env.get_cluster_state(), save_path="debug.png")

# 可视化训练曲线
from src.evaluation.visualizer import plot_training_curves

plot_training_curves(log_dir="logs/ppo_train")
```

### 常见问题

#### 1. CloudSim 连接失败

```
错误: Py4JJavaError: An error occurred while calling None.gateway
解决: 确保 Java 环境正确配置，运行 scripts/setup_cloudsim.sh
```

#### 2. 内存不足

```
错误: MemoryError: Unable to allocate array
解决:
1. 减小 batch_size
2. 减少 n_steps
3. 使用更小的网络结构
```

#### 3. 训练不收敛

```
症状: 奖励曲线震荡或不上升
解决:
1. 降低学习率
2. 增加 batch_size
3. 检查奖励函数设计
4. 使用课程学习
```

## 性能优化

### CPU 训练优化

```python
# 1. 使用多进程采样
# configs/algorithms/ppo.yaml
training:
  n_envs: 4  # 并行环境数

# 2. 减少网络大小
network:
  encoder:
    hidden_sizes: [64, 64]  # 比 [128, 128] 更快

# 3. 调整更新频率
training:
  n_steps: 512  # 减少可加快训练
  batch_size: 32
```

### 内存优化

```python
# 1. 使用梯度检查点
model = PPOScheduler(..., gradient_checkpointing=True)

# 2. 限制回放缓冲区大小
buffer_size = 10000  # 而不是无限

# 3. 定期清理缓存
import gc
gc.collect()
```

## 扩展阅读

- [深度强化学习基础](./LEARNING_PATH.md#深度强化学习)
- [云计算资源调度](./LEARNING_PATH.md#云计算调度)
- [PPO算法详解](./CONCEPTS/PPO.md)
- [CloudSim使用指南](./CONCEPTS/CloudSim.md)
