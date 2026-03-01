"""
训练分析页面
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def show_training():
    """显示训练分析页面"""
    st.title("训练分析")
    st.markdown("分析强化学习训练过程和结果")

    # 选择模型
    st.markdown("## 模型选择")

    col1, col2 = st.columns(2)

    with col1:
        model_name = st.selectbox(
            "选择模型",
            ["PPO", "DQN", "A3C"]
        )

    with col2:
        run_id = st.selectbox(
            "选择运行",
            ["run_001", "run_002", "run_003"]
        )

    st.markdown("---")

    # 训练曲线
    st.markdown("## 训练曲线")

    tab1, tab2, tab3 = st.tabs(["奖励曲线", "损失曲线", "其他指标"])

    with tab1:
        # 模拟奖励数据
        steps = np.linspace(0, 1000000, 100)
        rewards = -10 + 15 * (1 - np.exp(-steps / 200000)) + np.random.normal(0, 1, 100)

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=steps,
            y=rewards,
            mode='lines',
            name='平均奖励',
            line=dict(color='blue', width=2)
        ))

        # 添加移动平均
        window = 10
        moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
        fig.add_trace(go.Scatter(
            x=steps[window-1:],
            y=moving_avg,
            mode='lines',
            name='移动平均',
            line=dict(color='red', width=2, dash='dash')
        ))

        fig.update_layout(
            xaxis_title='训练步数',
            yaxis_title='平均奖励',
            height=400,
            hovermode='x unified'
        )

        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        # 模拟损失数据
        steps = np.linspace(0, 1000000, 100)
        policy_loss = 0.5 * np.exp(-steps / 300000) + np.random.normal(0, 0.05, 100)
        value_loss = 1.0 * np.exp(-steps / 400000) + np.random.normal(0, 0.1, 100)

        fig = make_subplots(rows=1, cols=2, subplot_titles=('策略损失', '价值损失'))

        fig.add_trace(
            go.Scatter(x=steps, y=policy_loss, mode='lines', name='策略损失'),
            row=1, col=1
        )

        fig.add_trace(
            go.Scatter(x=steps, y=value_loss, mode='lines', name='价值损失'),
            row=1, col=2
        )

        fig.update_layout(height=350, showlegend=False)

        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        # 其他指标
        steps = np.linspace(0, 1000000, 100)
        entropy = 0.5 * np.exp(-steps / 500000) + 0.01
        learning_rate = 3e-4 * (1 - steps / 1000000)

        fig = make_subplots(rows=1, cols=2, subplot_titles=('熵', '学习率'))

        fig.add_trace(
            go.Scatter(x=steps, y=entropy, mode='lines', name='熵'),
            row=1, col=1
        )

        fig.add_trace(
            go.Scatter(x=steps, y=learning_rate, mode='lines', name='学习率'),
            row=1, col=2
        )

        fig.update_layout(height=350, showlegend=False)

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # 训练统计
    st.markdown("## 训练统计")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("总训练步数", "1,000,000")

    with col2:
        st.metric("最终奖励", "4.85", "2.3")

    with col3:
        st.metric("收敛步数", "~500,000")

    with col4:
        st.metric("训练时长", "2.5 小时")

    # 超参数
    st.markdown("## 超参数配置")

    hyperparams = {
        "参数": ["learning_rate", "n_steps", "batch_size", "n_epochs",
                "gamma", "gae_lambda", "clip_range", "ent_coef"],
        "值": ["3e-4", "2048", "64", "10", "0.99", "0.95", "0.2", "0.01"]
    }

    st.table(pd.DataFrame(hyperparams))
