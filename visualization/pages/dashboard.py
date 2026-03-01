"""
实时监控页面
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import time


def show_dashboard():
    """显示实时监控页面"""
    st.title("实时监控")
    st.markdown("实时展示集群状态和调度性能")

    # 控制面板
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        auto_refresh = st.checkbox("自动刷新", value=False)

    with col2:
        refresh_interval = st.slider("刷新间隔(秒)", 1, 10, 3)

    with col3:
        time_window = st.slider("时间窗口", 10, 100, 50)

    with col4:
        if st.button("刷新数据"):
            st.rerun()

    st.markdown("---")

    # 核心指标
    st.markdown("## 核心指标")

    # 模拟数据（实际应从环境获取）
    np.random.seed(int(time.time()) % 1000)

    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)

    with metric_col1:
        cpu_util = np.random.uniform(0.5, 0.9)
        st.metric(
            label="CPU利用率",
            value=f"{cpu_util:.1%}",
            delta=f"{np.random.uniform(-5, 5):.1f}%"
        )

    with metric_col2:
        gpu_util = np.random.uniform(0.3, 0.8)
        st.metric(
            label="GPU利用率",
            value=f"{gpu_util:.1%}",
            delta=f"{np.random.uniform(-5, 5):.1f}%"
        )

    with metric_col3:
        sla_rate = np.random.uniform(0.9, 0.99)
        st.metric(
            label="SLA满足率",
            value=f"{sla_rate:.1%}",
            delta=f"{np.random.uniform(-1, 1):.1f}%"
        )

    with metric_col4:
        throughput = np.random.randint(50, 100)
        st.metric(
            label="吞吐量(任务/小时)",
            value=throughput,
            delta=int(np.random.uniform(-10, 10))
        )

    st.markdown("---")

    # 资源利用率图表
    st.markdown("## 资源利用率趋势")

    # 生成模拟历史数据
    time_points = list(range(time_window))
    cpu_history = [np.random.uniform(0.5, 0.9) for _ in range(time_window)]
    gpu_history = [np.random.uniform(0.3, 0.8) for _ in range(time_window)]
    fpga_history = [np.random.uniform(0.2, 0.6) for _ in range(time_window)]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=time_points,
        y=cpu_history,
        mode='lines',
        name='CPU',
        line=dict(color='blue', width=2)
    ))

    fig.add_trace(go.Scatter(
        x=time_points,
        y=gpu_history,
        mode='lines',
        name='GPU',
        line=dict(color='green', width=2)
    ))

    fig.add_trace(go.Scatter(
        x=time_points,
        y=fpga_history,
        mode='lines',
        name='FPGA',
        line=dict(color='orange', width=2)
    ))

    fig.update_layout(
        xaxis_title='时间步',
        yaxis_title='利用率',
        yaxis_range=[0, 1],
        height=400,
        hovermode='x unified'
    )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # 集群状态
    st.markdown("## 集群状态")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 节点状态")

        # 节点状态表格
        node_data = {
            "节点ID": [f"node-{i:03d}" for i in range(10)],
            "类型": ["CPU"] * 5 + ["GPU"] * 3 + ["FPGA"] * 2,
            "CPU使用率": [f"{np.random.uniform(0.3, 0.9):.1%}" for _ in range(10)],
            "内存使用率": [f"{np.random.uniform(0.3, 0.8):.1%}" for _ in range(10)],
            "运行任务数": [np.random.randint(0, 5) for _ in range(10)],
            "状态": ["运行中"] * 10
        }

        st.dataframe(pd.DataFrame(node_data), use_container_width=True)

    with col2:
        st.markdown("### 任务队列")

        # 任务队列表格
        queue_data = {
            "任务ID": [f"task-{i:04d}" for i in range(5)],
            "CPU需求": [np.random.randint(2, 16) for _ in range(5)],
            "GPU需求": [np.random.choice([0, 1, 2]) for _ in range(5)],
            "优先级": [np.random.randint(1, 10) for _ in range(5)],
            "等待时间(s)": [np.random.randint(10, 100) for _ in range(5)]
        }

        st.dataframe(pd.DataFrame(queue_data), use_container_width=True)

    # 自动刷新
    if auto_refresh:
        time.sleep(refresh_interval)
        st.rerun()
