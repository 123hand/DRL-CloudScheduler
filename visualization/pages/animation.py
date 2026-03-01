"""
调度演示页面
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import time


def show_animation():
    """显示调度演示页面"""
    st.title("调度演示")
    st.markdown("可视化展示调度过程")

    # 控制面板
    st.markdown("## 演示控制")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        algorithm = st.selectbox(
            "选择算法",
            ["PPO", "DQN", "First-Fit", "Best-Fit"]
        )

    with col2:
        speed = st.slider("演示速度", 0.5, 5.0, 1.0, 0.5)

    with col3:
        if st.button("开始演示"):
            st.session_state.running = True

    with col4:
        if st.button("停止"):
            st.session_state.running = False

    st.markdown("---")

    # 集群可视化
    st.markdown("## 集群状态")

    # 创建节点网格可视化
    num_nodes = 18
    np.random.seed(int(time.time()) % 1000)

    # 节点位置
    node_types = ["CPU"] * 10 + ["GPU"] * 5 + ["FPGA"] * 3
    node_colors = {"CPU": "blue", "GPU": "green", "FPGA": "orange"}

    # 创建热力图样式
    cols = 6
    rows = 3

    # 节点利用率矩阵
    utilization_matrix = np.random.uniform(0.1, 0.9, (rows, cols))

    fig = go.Figure(data=go.Heatmap(
        z=utilization_matrix,
        colorscale='YlOrRd',
        zmin=0,
        zmax=1,
        text=[[f"Node-{i*cols+j}\n{node_types[i*cols+j]}\n{utilization_matrix[i,j]:.0%}"
               for j in range(cols)] for i in range(rows)],
        texttemplate="%{text}",
        textfont={"size": 10},
        hoverinfo="text"
    ))

    fig.update_layout(
        height=300,
        xaxis=dict(showticklabels=False),
        yaxis=dict(showticklabels=False),
        margin=dict(l=20, r=20, t=20, b=20)
    )

    st.plotly_chart(fig, use_container_width=True)

    # 图例
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(":blue[■] CPU节点")
    with col2:
        st.markdown(":green[■] GPU节点")
    with col3:
        st.markdown(":orange[■] FPGA节点")

    st.markdown("---")

    # 实时调度过程
    st.markdown("## 调度过程")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 当前决策")

        decision_info = {
            "项目": ["算法", "当前任务", "选择节点", "预期奖励", "决策时间"],
            "值": [
                algorithm,
                f"task-{np.random.randint(1000, 9999)}",
                f"node-{np.random.randint(0, 17):03d}",
                f"{np.random.uniform(0.5, 2.0):.2f}",
                f"{np.random.uniform(1, 10):.1f}ms"
            ]
        }

        st.table(pd.DataFrame(decision_info))

    with col2:
        st.markdown("### 队列状态")

        queue_info = {
            "任务ID": [f"task-{1000+i}" for i in range(5)],
            "CPU": [np.random.randint(2, 16) for _ in range(5)],
            "GPU": [np.random.choice([0, 1, 2]) for _ in range(5)],
            "优先级": [np.random.randint(1, 10) for _ in range(5)],
            "状态": ["等待"] * 5
        }

        st.dataframe(pd.DataFrame(queue_info), use_container_width=True)

    st.markdown("---")

    # 调度历史
    st.markdown("## 最近调度记录")

    history_data = {
        "时间": [f"{i}s" for i in range(10, 0, -1)],
        "任务": [f"task-{np.random.randint(1000, 9999)}" for _ in range(10)],
        "源节点": [f"node-{np.random.randint(0, 17):03d}" for _ in range(10)],
        "资源": [f"CPU:{np.random.randint(2,8)}" for _ in range(10)],
        "结果": ["成功"] * 10
    }

    st.dataframe(pd.DataFrame(history_data), use_container_width=True)

    # 统计摘要
    st.markdown("---")
    st.markdown("## 统计摘要")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("调度成功率", "98.5%", "1.2%")

    with col2:
        st.metric("平均决策时间", "5.2ms", "-0.3ms")

    with col3:
        st.metric("队列等待时间", "12.3s", "-2.1s")

    with col4:
        st.metric("资源分配效率", "85.2%", "3.5%")
