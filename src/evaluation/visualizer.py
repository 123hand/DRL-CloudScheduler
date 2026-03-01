"""
可视化工具

提供训练曲线、对比图表、调度动画等可视化功能
"""

from typing import Any, Dict, List, Optional, Union
import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # 非交互式后端
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

from src.evaluation.metrics import EvaluationResult


class Visualizer:
    """可视化工具类"""

    def __init__(self, style: str = "seaborn"):
        """初始化可视化器

        Args:
            style: matplotlib样式
        """
        self.style = style
        if MATPLOTLIB_AVAILABLE:
            try:
                plt.style.use(style)
            except:
                pass

    def plot_training_curves(
        self,
        log_dir: str,
        output_path: Optional[str] = None,
        metrics: Optional[List[str]] = None
    ) -> Any:
        """绘制训练曲线

        Args:
            log_dir: 日志目录
            output_path: 输出路径
            metrics: 要绘制的指标列表

        Returns:
            图表对象
        """
        if not MATPLOTLIB_AVAILABLE:
            raise ImportError("matplotlib is required for plotting")

        if metrics is None:
            metrics = ["ep_rew_mean", "ep_len_mean"]

        fig, axes = plt.subplots(len(metrics), 1, figsize=(10, 4 * len(metrics)))
        if len(metrics) == 1:
            axes = [axes]

        # 尝试从TensorBoard日志读取数据
        try:
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

            event_acc = EventAccumulator(log_dir)
            event_acc.Reload()

            for ax, metric in zip(axes, metrics):
                if metric in event_acc.Tags().get('scalars', []):
                    events = event_acc.Scalars(metric)
                    steps = [e.step for e in events]
                    values = [e.value for e in events]

                    ax.plot(steps, values, linewidth=2)
                    ax.set_xlabel('Steps')
                    ax.set_ylabel(metric)
                    ax.set_title(f'Training: {metric}')
                    ax.grid(True, alpha=0.3)

        except ImportError:
            # 如果没有tensorboard，显示提示
            for ax, metric in zip(axes, metrics):
                ax.text(0.5, 0.5, 'TensorBoard not available',
                       ha='center', va='center', transform=ax.transAxes)
                ax.set_title(f'Training: {metric}')

        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"Figure saved to {output_path}")

        return fig

    def plot_comparison_bar(
        self,
        results: Dict[str, EvaluationResult],
        metric: str = "throughput",
        output_path: Optional[str] = None
    ) -> Any:
        """绘制对比柱状图

        Args:
            results: 评估结果字典
            metric: 比较指标
            output_path: 输出路径

        Returns:
            图表对象
        """
        if not MATPLOTLIB_AVAILABLE:
            raise ImportError("matplotlib is required for plotting")

        names = list(results.keys())
        values = [getattr(r, metric, 0) for r in results.values()]

        fig, ax = plt.subplots(figsize=(10, 6))

        bars = ax.bar(names, values, color='steelblue', edgecolor='black')

        # 添加数值标签
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax.annotate(f'{value:.2f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom')

        ax.set_xlabel('Algorithm')
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.set_title(f'Algorithm Comparison: {metric}')
        ax.grid(True, alpha=0.3, axis='y')

        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"Figure saved to {output_path}")

        return fig

    def plot_radar_chart(
        self,
        results: Dict[str, EvaluationResult],
        metrics: Optional[List[str]] = None,
        output_path: Optional[str] = None
    ) -> Any:
        """绘制雷达图

        Args:
            results: 评估结果
            metrics: 指标列表
            output_path: 输出路径

        Returns:
            图表对象
        """
        if not MATPLOTLIB_AVAILABLE:
            raise ImportError("matplotlib is required for plotting")

        if metrics is None:
            metrics = [
                "avg_cpu_utilization",
                "throughput",
                "sla_violation_rate",  # 注意：这个越低越好
                "energy_per_task",     # 这个也是越低越好
            ]

        # 准备数据
        names = list(results.keys())
        num_metrics = len(metrics)

        # 计算角度
        angles = np.linspace(0, 2 * np.pi, num_metrics, endpoint=False).tolist()
        angles += angles[:1]  # 闭合

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

        colors = plt.cm.tab10(np.linspace(0, 1, len(names)))

        for i, name in enumerate(names):
            result = results[name]
            values = []

            for metric in metrics:
                value = getattr(result, metric, 0)
                # 归一化到0-1
                # 对于越低越好的指标，需要反转
                if metric in ["sla_violation_rate", "energy_per_task", "avg_wait_time"]:
                    # 假设最大值为1，实际应根据数据调整
                    value = max(0, 1 - value)
                values.append(min(1, value))

            values += values[:1]  # 闭合

            ax.plot(angles, values, 'o-', linewidth=2, label=name, color=colors[i])
            ax.fill(angles, values, alpha=0.25, color=colors[i])

        # 设置标签
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([m.replace('_', '\n') for m in metrics])
        ax.set_ylim(0, 1)

        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        plt.title('Algorithm Comparison Radar Chart')

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"Figure saved to {output_path}")

        return fig

    def plot_utilization_heatmap(
        self,
        utilization_history: List[Dict[str, float]],
        output_path: Optional[str] = None
    ) -> Any:
        """绘制利用率热力图

        Args:
            utilization_history: 利用率历史记录
            output_path: 输出路径

        Returns:
            图表对象
        """
        if not MATPLOTLIB_AVAILABLE:
            raise ImportError("matplotlib is required for plotting")

        if not utilization_history:
            return None

        # 转换为矩阵
        keys = list(utilization_history[0].keys())
        data = np.array([[h.get(k, 0) for k in keys] for h in utilization_history])

        fig, ax = plt.subplots(figsize=(12, 6))

        im = ax.imshow(data.T, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)

        ax.set_yticks(range(len(keys)))
        ax.set_yticklabels(keys)
        ax.set_xlabel('Time Step')
        ax.set_ylabel('Resource Type')
        ax.set_title('Resource Utilization Over Time')

        plt.colorbar(im, ax=ax, label='Utilization')

        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            print(f"Figure saved to {output_path}")

        return fig

    def create_interactive_dashboard(
        self,
        results: Dict[str, EvaluationResult]
    ) -> Any:
        """创建交互式仪表板

        Args:
            results: 评估结果

        Returns:
            Plotly图表对象
        """
        if not PLOTLY_AVAILABLE:
            raise ImportError("plotly is required for interactive plots")

        names = list(results.keys())

        # 创建子图
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                'CPU Utilization',
                'Throughput',
                'SLA Violation Rate',
                'Average Wait Time'
            )
        )

        # CPU利用率
        fig.add_trace(
            go.Bar(x=names, y=[r.avg_cpu_utilization for r in results.values()],
                   name='CPU Util', marker_color='steelblue'),
            row=1, col=1
        )

        # 吞吐量
        fig.add_trace(
            go.Bar(x=names, y=[r.throughput for r in results.values()],
                   name='Throughput', marker_color='forestgreen'),
            row=1, col=2
        )

        # SLA违反率
        fig.add_trace(
            go.Bar(x=names, y=[r.sla_violation_rate for r in results.values()],
                   name='SLA Violation', marker_color='indianred'),
            row=2, col=1
        )

        # 平均等待时间
        fig.add_trace(
            go.Bar(x=names, y=[r.avg_wait_time for r in results.values()],
                   name='Wait Time', marker_color='goldenrod'),
            row=2, col=2
        )

        fig.update_layout(
            height=600,
            showlegend=False,
            title_text="Algorithm Comparison Dashboard"
        )

        return fig
