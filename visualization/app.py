"""
Streamlit主应用

云调度可视化系统的入口页面
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 页面配置
st.set_page_config(
    page_title="DRL-CloudScheduler",
    page_icon="🖥️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 侧边栏
st.sidebar.title("DRL-CloudScheduler")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "导航",
    ["首页", "实时监控", "训练分析", "算法对比", "调度演示"],
    index=0
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
**项目信息**
- 版本: 0.1.0
- 作者: Your Name
- GitHub: [链接](https://github.com)
""")

# 首页
if page == "首页":
    st.title("DRL-CloudScheduler")
    st.markdown("### 基于深度强化学习的云计算资源调度优化系统")

    st.markdown("---")

    # 项目简介
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="支持资源类型",
            value="3种",
            delta="CPU/GPU/FPGA"
        )

    with col2:
        st.metric(
            label="调度算法",
            value="5+",
            delta="PPO/DQN/传统算法"
        )

    with col3:
        st.metric(
            label="优化目标",
            value="多目标",
            delta="效率/质量/成本"
        )

    st.markdown("---")

    # 功能介绍
    st.markdown("## 系统功能")

    tab1, tab2, tab3, tab4 = st.tabs(["实时监控", "训练分析", "算法对比", "调度演示"])

    with tab1:
        st.markdown("""
        **实时监控功能**
        - 集群资源利用率实时展示
        - 任务队列状态监控
        - 功耗和能耗追踪
        - SLA指标统计
        """)

    with tab2:
        st.markdown("""
        **训练分析功能**
        - 训练曲线可视化
        - 奖励和损失追踪
        - 超参数对比
        - 收敛性分析
        """)

    with tab3:
        st.markdown("""
        **算法对比功能**
        - 多算法性能对比
        - 雷达图分析
        - 详细指标表格
        - 统计显著性检验
        """)

    with tab4:
        st.markdown("""
        **调度演示功能**
        - 调度过程动画
        - 任务分配可视化
        - 资源使用热力图
        - 决策过程展示
        """)

    st.markdown("---")

    # 快速开始
    st.markdown("## 快速开始")

    st.code("""
# 安装依赖
pip install -r requirements.txt

# 训练模型
python experiments/train.py --algorithm ppo

# 启动可视化
cd visualization && streamlit run app.py
    """, language="bash")

# 实时监控页面
elif page == "实时监控":
    from pages.dashboard import show_dashboard
    show_dashboard()

# 训练分析页面
elif page == "训练分析":
    from pages.training import show_training
    show_training()

# 算法对比页面
elif page == "算法对比":
    from pages.comparison import show_comparison
    show_comparison()

# 调度演示页面
elif page == "调度演示":
    from pages.animation import show_animation
    show_animation()
