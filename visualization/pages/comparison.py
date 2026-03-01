"""
算法对比页面
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def show_comparison():
    """显示算法对比页面"""
    st.title("算法对比")
    st.markdown("比较不同调度算法的性能表现")

    # 选择对比算法
    st.markdown("## 选择算法")

    col1, col2 = st.columns(2)

    with col1:
        algorithms = st.multiselect(
            "选择要对比的算法",
            ["PPO", "DQN", "First-Fit", "Best-Fit", "Genetic", "Random"],
            default=["PPO", "DQN", "First-Fit"]
        )

    with col2:
        scenario = st.selectbox(
            "选择场景",
            ["低负载", "中等负载", "高负载", "突发负载"]
        )

    st.markdown("---")

    if not algorithms:
        st.warning("请至少选择一个算法进行对比")
        return

    # 性能对比表格
    st.markdown("## 性能对比")

    # 模拟数据
    np.random.seed(42)

    comparison_data = {
        "算法": algorithms,
        "CPU利用率": [f"{np.random.uniform(0.6, 0.9):.1%}" for _ in algorithms],
        "GPU利用率": [f"{np.random.uniform(0.4, 0.8):.1%}" for _ in algorithms],
        "SLA违反率": [f"{np.random.uniform(0.01, 0.1):.1%}" for _ in algorithms],
        "吞吐量": [f"{np.random.uniform(50, 100):.1f}" for _ in algorithms],
        "平均等待时间": [f"{np.random.uniform(10, 50):.1f}s" for _ in algorithms],
    }

    st.dataframe(pd.DataFrame(comparison_data), use_container_width=True)

    st.markdown("---")

    # 可视化对比
    st.markdown("## 可视化对比")

    tab1, tab2, tab3 = st.tabs(["柱状图", "雷达图", "详细指标"])

    with tab1:
        # 柱状图
        metrics = st.selectbox(
            "选择指标",
            ["CPU利用率", "吞吐量", "SLA违反率", "平均等待时间"]
        )

        metric_values = {
            "CPU利用率": [np.random.uniform(0.6, 0.9) for _ in algorithms],
            "吞吐量": [np.random.uniform(50, 100) for _ in algorithms],
            "SLA违反率": [np.random.uniform(0.01, 0.1) for _ in algorithms],
            "平均等待时间": [np.random.uniform(10, 50) for _ in algorithms],
        }

        fig = go.Figure(data=[
            go.Bar(
                x=algorithms,
                y=metric_values[metrics],
                marker_color=['steelblue', 'forestgreen', 'indianred', 'goldenrod', 'purple', 'gray'][:len(algorithms)]
            )
        ])

        fig.update_layout(
            xaxis_title='算法',
            yaxis_title=metrics,
            height=400
        )

        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        # 雷达图
        categories = ['CPU利用率', 'GPU利用率', '吞吐量', 'SLA满足率', '能效']

        fig = go.Figure()

        colors = ['blue', 'green', 'red', 'orange', 'purple', 'gray']

        for i, alg in enumerate(algorithms):
            values = [
                np.random.uniform(0.6, 0.9),
                np.random.uniform(0.4, 0.8),
                np.random.uniform(0.5, 1.0),
                np.random.uniform(0.9, 0.99),
                np.random.uniform(0.5, 0.9)
            ]
            values.append(values[0])  # 闭合

            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=categories + [categories[0]],
                fill='toself',
                name=alg,
                line=dict(color=colors[i % len(colors)])
            ))

        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )
            ),
            showlegend=True,
            height=500
        )

        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        # 详细指标表格
        st.markdown("### 详细指标")

        detailed_data = {
            "指标": [
                "平均CPU利用率",
                "平均GPU利用率",
                "平均FPGA利用率",
                "资源碎片率",
                "SLA违反率",
                "平均等待时间",
                "平均完成时间",
                "总能耗(kWh)",
                "能耗效率(任务/kWh)",
                "平均决策时间"
            ],
        }

        for alg in algorithms:
            detailed_data[alg] = [
                f"{np.random.uniform(0.6, 0.9):.2%}",
                f"{np.random.uniform(0.4, 0.8):.2%}",
                f"{np.random.uniform(0.2, 0.6):.2%}",
                f"{np.random.uniform(0.05, 0.2):.3f}",
                f"{np.random.uniform(0.01, 0.1):.2%}",
                f"{np.random.uniform(10, 50):.1f}s",
                f"{np.random.uniform(100, 500):.1f}s",
                f"{np.random.uniform(10, 50):.1f}",
                f"{np.random.uniform(1, 5):.1f}",
                f"{np.random.uniform(1, 10):.2f}ms",
            ]

        st.table(pd.DataFrame(detailed_data))

    st.markdown("---")

    # 性能提升分析
    st.markdown("## 性能提升分析")

    if len(algorithms) >= 2:
        col1, col2 = st.columns(2)

        with col1:
            baseline = st.selectbox("选择基线算法", algorithms, index=len(algorithms)-1)

        with col2:
            improved = st.selectbox("选择改进算法", algorithms, index=0)

        if baseline != improved:
            improvements = {
                "CPU利用率": f"+{np.random.uniform(5, 20):.1f}%",
                "吞吐量": f"+{np.random.uniform(10, 30):.1f}%",
                "SLA违反率": f"-{np.random.uniform(20, 50):.1f}%",
                "能耗": f"-{np.random.uniform(5, 15):.1f}%",
            }

            col1, col2, col3, col4 = st.columns(4)

            for i, (metric, value) in enumerate(improvements.items()):
                with [col1, col2, col3, col4][i]:
                    st.metric(metric, value)
