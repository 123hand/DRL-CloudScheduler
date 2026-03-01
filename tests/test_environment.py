"""
环境模块测试
"""

import pytest
import numpy as np

from src.environment.cluster import HeterogeneousCluster
from src.environment.types import Node, NodeType, Task, TaskType


class TestCluster:
    """集群测试"""

    def test_create_cluster(self):
        """测试创建集群"""
        cluster = HeterogeneousCluster()
        assert len(cluster) == 0

    def test_add_cpu_node(self):
        """测试添加CPU节点"""
        cluster = HeterogeneousCluster()

        node = Node(
            node_id="cpu-001",
            node_type=NodeType.CPU,
            cpu_capacity=32,
            memory_capacity=128,
        )

        cluster.add_node(node)

        assert len(cluster) == 1
        assert cluster.get_node("cpu-001") is not None

    def test_add_gpu_node(self):
        """测试添加GPU节点"""
        cluster = HeterogeneousCluster()

        node = Node(
            node_id="gpu-001",
            node_type=NodeType.GPU,
            cpu_capacity=16,
            gpu_capacity=4,
            memory_capacity=256,
        )

        cluster.add_node(node)

        assert len(cluster) == 1
        assert cluster.get_node("gpu-001").gpu_capacity == 4

    def test_get_nodes_by_type(self):
        """测试按类型获取节点"""
        cluster = HeterogeneousCluster()

        cluster.add_node(Node("cpu-001", NodeType.CPU, 32, 128))
        cluster.add_node(Node("cpu-002", NodeType.CPU, 32, 128))
        cluster.add_node(Node("gpu-001", NodeType.GPU, 16, 256, gpu_capacity=4))

        cpu_nodes = cluster.get_nodes_by_type(NodeType.CPU)
        gpu_nodes = cluster.get_nodes_by_type(NodeType.GPU)

        assert len(cpu_nodes) == 2
        assert len(gpu_nodes) == 1

    def test_get_utilization(self):
        """测试获取利用率"""
        cluster = HeterogeneousCluster()
        cluster.add_node(Node("cpu-001", NodeType.CPU, 32, 128))

        utilization = cluster.get_utilization()

        assert "cpu_utilization" in utilization
        assert utilization["cpu_utilization"] == 0.0


class TestTask:
    """任务测试"""

    def test_create_task(self):
        """测试创建任务"""
        task = Task(
            task_id="task-001",
            cpu_requirement=4,
            memory_requirement=16,
            duration=100,
            submit_time=0,
        )

        assert task.task_id == "task-001"
        assert task.cpu_requirement == 4
        assert task.priority == 5  # 默认值

    def test_task_properties(self):
        """测试任务属性"""
        task = Task(
            task_id="task-001",
            cpu_requirement=4,
            memory_requirement=16,
            duration=100,
            submit_time=0,
            gpu_requirement=2,
        )

        assert task.is_gpu_task
        assert not task.is_fpga_task

    def test_invalid_priority(self):
        """测试无效优先级"""
        with pytest.raises(ValueError):
            Task(
                task_id="task-001",
                cpu_requirement=4,
                memory_requirement=16,
                duration=100,
                submit_time=0,
                priority=15  # 超出范围
            )


class TestAllocation:
    """资源分配测试"""

    def test_can_allocate(self):
        """测试资源检查"""
        cluster = HeterogeneousCluster()
        cluster.add_node(Node("cpu-001", NodeType.CPU, 32, 128))

        task = Task(
            task_id="task-001",
            cpu_requirement=4,
            memory_requirement=16,
            duration=100,
            submit_time=0,
        )

        assert cluster.can_allocate(task, "cpu-001")

    def test_allocate_and_deallocate(self):
        """测试分配和释放"""
        cluster = HeterogeneousCluster()
        cluster.add_node(Node("cpu-001", NodeType.CPU, 32, 128))

        task = Task(
            task_id="task-001",
            cpu_requirement=4,
            memory_requirement=16,
            duration=100,
            submit_time=0,
        )

        # 分配
        success = cluster.allocate(task, "cpu-001", current_time=0)
        assert success
        assert task.assigned_node == "cpu-001"

        # 检查利用率
        utilization = cluster.get_utilization()
        assert utilization["cpu_utilization"] > 0

        # 释放
        cluster.deallocate(task)
        assert task.is_completed
