# 架构设计

## 系统概述

DRL-CloudScheduler 采用分层架构设计，将仿真环境、强化学习算法、实验评估和可视化展示解耦，便于独立开发和扩展。

```
┌─────────────────────────────────────────────────────────────────┐
│                     可视化展示层 (Visualization)                  │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐  │
│  │ 实时监控面板 │  │ 调度动画演示 │  │ 对比分析图表            │  │
│  └─────────────┘  └─────────────┘  └─────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                     实验管理层 (Experiment)                       │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐  │
│  │ 实验配置管理 │  │ 结果收集统计 │  │ W&B集成                 │  │
│  └─────────────┘  └─────────────┘  └─────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                     算法层 (Algorithms)                          │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐  │
│  │ PPO Agent   │  │ DQN Agent   │  │ Baseline Algorithms     │  │
│  │ (主要研究)   │  │ (对比实验)   │  │ (FF/BF/GA/K8s)         │  │
│  └─────────────┘  └─────────────┘  └─────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                     环境层 (Environment)                         │
│  ┌───────────────────────────────────────────────────────────┐  │
│  │              CloudSim Extension (Gym Interface)            │  │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐    │  │
│  │  │ 异构资源模型 │  │ 工作负载生成 │  │ 状态/奖励计算   │    │  │
│  │  └─────────────┘  └─────────────┘  └─────────────────┘    │  │
│  └───────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## 技术栈详解

### 核心依赖

```
Python 3.9+
├── 深度学习框架
│   ├── PyTorch 2.0+           # 神经网络构建
│   └── Stable-Baselines3      # PPO/DQN实现
├── 仿真环境
│   ├── CloudSim (Java)        # 基础仿真引擎
│   ├── Py4J                   # Python-Java桥接
│   └── Gymnasium              # RL环境接口
├── 数据处理
│   ├── NumPy/Pandas           # 数据操作
│   └── Google Cloud Trace     # 工作负载数据
├── 可视化
│   ├── Streamlit              # Web界面
│   ├── Plotly                 # 交互图表
│   └── Matplotlib             # 静态图表
└── 实验管理
    ├── Weights & Biases       # 实验跟踪
    └── Hydra                  # 配置管理
```

## 项目结构（建议）

```
DRL-CloudScheduler/
├── configs/                    # 配置文件
│   ├── environment/           # 环境配置
│   ├── algorithms/            # 算法超参数
│   └── experiments/           # 实验配置
├── data/                       # 数据目录
│   ├── google_cloud_trace/    # Google Cloud Trace数据
│   ├── synthetic/             # 合成工作负载
│   └── processed/             # 预处理后的数据
├── src/                        # 源代码
│   ├── environment/           # 仿真环境
│   │   ├── __init__.py
│   │   ├── cloudsim_wrapper.py    # CloudSim封装
│   │   ├── hetero_cluster.py      # 异构集群模型
│   │   ├── workload_generator.py  # 工作负载生成
│   │   └── gym_env.py             # Gym环境接口
│   ├── algorithms/            # 算法实现
│   │   ├── __init__.py
│   │   ├── ppo/               # PPO算法
│   │   │   ├── network.py         # 网络结构
│   │   │   ├── policy.py          # 策略定义
│   │   │   └── callbacks.py       # 训练回调
│   │   ├── dqn/               # DQN算法（对比）
│   │   ├── a3c/               # A3C算法（对比）
│   │   └── baselines/         # 基线算法
│   │       ├── first_fit.py
│   │       ├── best_fit.py
│   │       ├── genetic.py
│   │       └── k8s_scheduler.py
│   ├── evaluation/            # 评估模块
│   │   ├── __init__.py
│   │   ├── metrics.py             # 指标计算
│   │   ├── comparator.py          # 算法对比
│   │   └── visualizer.py          # 结果可视化
│   └── utils/                 # 工具函数
│       ├── __init__.py
│       ├── logger.py              # 日志工具
│       ├── config.py              # 配置加载
│       └── replay.py              # 经验回放
├── visualization/              # 可视化系统
│   ├── app.py                 # Streamlit主应用
│   ├── pages/                 # 子页面
│   │   ├── dashboard.py           # 实时监控
│   │   ├── animation.py           # 调度动画
│   │   └── comparison.py          # 对比分析
│   └── components/            # UI组件
├── experiments/                # 实验脚本
│   ├── train.py               # 训练入口
│   ├── evaluate.py            # 评估脚本
│   └── compare_all.py         # 全量对比
├── tests/                      # 单元测试
├── docs/                       # 文档
│   ├── paper/                 # 论文相关
│   └── api/                   # API文档
├── scripts/                    # 辅助脚本
│   ├── setup_cloudsim.sh      # CloudSim安装
│   └── download_data.sh       # 数据下载
├── requirements.txt
├── setup.py
└── README.md
```

## 核心模块详解

### 1. 环境模块 (Environment)

#### 1.1 异构集群模型 (HeterogeneousCluster)

负责建模云数据中心的物理资源：

```python
class HeterogeneousCluster:
    """异构资源集群模型"""

    资源类型:
    - CPU节点: 通用计算资源
    - GPU节点: 深度学习/科学计算加速
    - FPGA节点: 硬件加速任务

    属性:
    - 节点列表: 每个节点的资源容量、功耗特性
    - 网络拓扑: 节点间通信延迟
    - 状态追踪: 实时资源使用情况
```

#### 1.2 工作负载生成 (WorkloadGenerator)

支持多种负载模式：

```python
class WorkloadGenerator:
    """工作负载生成器"""

    数据源:
    - Google Cloud Trace: 真实生产负载特征
    - 合成数据: 可配置的分布参数

    任务属性:
    - 资源需求: CPU/GPU/FPGA需求量
    - 时间约束: 到达时间、截止时间
    - 优先级: 服务质量等级
    - 亲和性: 节点亲和性约束
```

#### 1.3 Gym环境接口 (CloudSchedulingEnv)

符合OpenAI Gym标准接口：

```python
class CloudSchedulingEnv(gym.Env):
    """云调度强化学习环境"""

    状态空间 (Observation Space):
    - 集群状态: 各节点资源使用率
    - 任务队列: 等待调度的任务特征
    - 历史信息: 最近N步的调度结果

    动作空间 (Action Space):
    - 离散: 选择任务-节点映射
    - 连续: 资源分配比例（PPO适用）

    奖励函数 (Reward Function):
    - 即时奖励: 资源利用率、SLA满足度
    - 惩罚项: 能耗、负载均衡度
    - 长期考虑: 未来任务的可行空间
```

### 2. 算法模块 (Algorithms)

#### 2.1 PPO调度智能体

核心创新点设计：

```python
class PPOScheduler:
    """PPO调度智能体"""

    网络结构:
    - 编码器: 提取集群和任务特征
      ├── 节点特征: GCN/GAT处理图结构
      └── 任务特征: Transformer处理任务序列

    - 策略网络: 输出调度决策
      ├── Actor: 节点选择概率分布
      └── Critic: 状态价值估计

    训练技巧:
    - 课程学习: 从简单场景逐步增加复杂度
    - 奖励塑形: 引导探索高效调度策略
    - 经验复用: 高效利用CPU训练
```

#### 2.2 基线算法

| 算法 | 类型 | 特点 |
|------|------|------|
| First-Fit | 规则 | 首次适应，简单快速 |
| Best-Fit | 规则 | 最佳适应，局部最优 |
| Genetic Algorithm | 元启发式 | 全局搜索，适合离线优化 |
| DQN | 值函数方法 | 离散动作，样本效率高 |
| A3C | Actor-Critic | 分布式训练，适合大规模 |

### 3. 评估模块 (Evaluation)

#### 3.1 性能指标

```python
评估指标体系:

1. 资源效率
   - CPU利用率: 平均/峰值
   - GPU利用率: 专用资源效率
   - 资源碎片率: 浪费资源占比

2. 服务质量
   - SLA违反率: 超时任务比例
   - 平均等待时间: 任务排队时长
   - 平均完成时间: 端到端延迟

3. 经济效益
   - 能耗成本: 总能耗 / 任务吞吐量
   - 资源收益: 有效计算时间占比

4. 调度性能
   - 决策延迟: 单次调度耗时
   - 收敛速度: 训练达到稳定的步数
```

### 4. 可视化模块 (Visualization)

#### 4.1 实时监控面板

```
┌─────────────────────────────────────────────────────────┐
│ 实时调度监控                                            │
├───────────────────┬─────────────────────────────────────┤
│ 集群状态          │ 资源利用率趋势                      │
│ ┌─────┬─────┐    │ [===========================] 85%   │
│ │CPU  │GPU  │    │                                     │
│ │▓▓▓▓░│▓▓▓░░│    │ ████████████████████░░░░░░░░        │
│ │85%  │60%  │    │                                     │
│ ├─────┼─────┤    │ 任务完成率: 156/200 (78%)           │
│ │FPGA │Idle │    │ 平均等待时间: 12.3s                  │
│ │▓▓░░░│░░░░░│    │ SLA违反率: 3.2%                     │
│ │40%  │     │    │                                     │
│ └─────┴─────┘    │                                     │
├───────────────────┴─────────────────────────────────────┤
│ 任务队列: [T201, T202, T203, ...] 共47个等待            │
└─────────────────────────────────────────────────────────┘
```

## 架构图

### 系统架构图

```mermaid
graph TB
    subgraph Visualization["可视化层"]
        Dashboard["实时监控面板"]
        Animation["调度动画演示"]
        Comparison["对比分析图表"]
    end

    subgraph Experiment["实验管理层"]
        Config["实验配置管理"]
        Metrics["结果收集统计"]
        W&B["W&B集成"]
    end

    subgraph Algorithms["算法层"]
        PPO["PPO Agent<br/>(主要研究)"]
        DQN["DQN Agent"]
        A3C["A3C Agent"]
        Baselines["基线算法<br/>FF/BF/GA/K8s"]
    end

    subgraph Environment["环境层"]
        CloudSim["CloudSim扩展"]
        Cluster["异构集群模型"]
        Workload["工作负载生成"]
        GymEnv["Gym环境接口"]
    end

    Dashboard --> Metrics
    Animation --> Metrics
    Comparison --> Metrics

    Config --> PPO
    Config --> DQN
    Config --> A3C
    Config --> Baselines

    PPO --> GymEnv
    DQN --> GymEnv
    A3C --> GymEnv
    Baselines --> GymEnv

    GymEnv --> CloudSim
    CloudSim --> Cluster
    CloudSim --> Workload

    Metrics --> W&B
```

### 数据流图

```mermaid
flowchart LR
    subgraph Input["输入"]
        Trace["Google Cloud Trace"]
        Synthetic["合成负载"]
    end

    subgraph Environment["环境"]
        Generator["工作负载生成器"]
        Cluster["集群状态"]
        Env["Gym环境"]
    end

    subgraph Agent["智能体"]
        Encoder["状态编码器"]
        Policy["策略网络"]
        Learner["学习器"]
    end

    subgraph Output["输出"]
        Metrics["性能指标"]
        Model["训练模型"]
        Viz["可视化结果"]
    end

    Trace --> Generator
    Synthetic --> Generator
    Generator --> Env
    Cluster --> Env
    Env --> Encoder
    Encoder --> Policy
    Policy --> Env
    Env --> Metrics
    Policy --> Learner
    Learner --> Model
    Metrics --> Viz
```

### 训练流程图

```mermaid
sequenceDiagram
    participant E as Environment
    participant A as Agent
    participant B as Buffer
    participant L as Learner

    loop 收集经验
        E->>A: 状态 s_t
        A->>E: 动作 a_t (调度决策)
        E->>E: 执行调度
        E->>A: 奖励 r_t, 新状态 s_{t+1}
        A->>B: 存储 (s_t, a_t, r_t, s_{t+1})
    end

    loop 策略更新
        B->>L: 采样批次数据
        L->>L: 计算优势函数
        L->>L: PPO裁剪目标优化
        L->>A: 更新网络参数
    end
```

## 关键流程

### 1. 训练流程

```
1. 环境初始化
   ├── 加载集群配置
   ├── 初始化工作负载生成器
   └── 重置环境状态

2. 经验收集
   ├── 根据当前策略选择动作
   ├── 执行调度决策
   ├── 观察奖励和新状态
   └── 存储转移样本

3. 策略更新
   ├── 计算GAE优势估计
   ├── 多轮PPO优化
   ├── 更新价值函数
   └── 记录训练指标

4. 评估验证
   ├── 定期在测试集评估
   ├── 保存最佳模型
   └── 记录到W&B
```

### 2. 评估流程

```
1. 加载训练好的模型
2. 运行多个测试场景
   ├── 不同负载强度
   ├── 不同异构配置
   └── 不同任务特征
3. 收集性能指标
4. 与基线算法对比
5. 生成评估报告
```

## 设计决策

### 决策1: 选择PPO作为主算法

**理由**:
- 稳定性好，超参数敏感度低
- 支持连续动作空间，适合资源分配比例决策
- 样本效率相对较高，适合CPU训练
- 学术认可度高，便于对比

### 决策2: 基于CloudSim扩展而非自建环境

**理由**:
- CloudSim是学术界广泛认可的仿真平台
- 已有成熟的能耗模型和网络模型
- 可复现性高，便于同行评审
- 减少环境建模工作量，聚焦算法创新

### 决策3: 异构资源完整建模

**理由**:
- 体现研究的前沿性和实用性
- GPU/FPGA调度是当前热点问题
- 虽然复杂度增加，但价值更大
- 可以通过渐进式开发控制难度

### 决策4: CPU友好的训练策略

**理由**:
- 用户环境限制（仅CPU）
- 通过以下方式保证训练可行性：
  - 轻量级网络结构
  - 高效的并行采样
  - 合适的批大小和更新频率
  - 课程学习减少探索空间

### 决策5: 完整可视化系统

**理由**:
- 毕业答辩需要直观展示
- 工程应用导向的体现
- 有助于调试和分析
- Streamlit快速开发，不占用过多时间
