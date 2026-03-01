"""
异构资源集群模型

管理云数据中心的物理资源，包括CPU、GPU、FPGA节点
"""

from typing import Dict, List, Optional, Tuple
import numpy as np

from src.environment.types import Node, NodeType, NodeState, Task


class HeterogeneousCluster:
    """异构资源集群模型"""

    def __init__(self):
        """初始化集群"""
        self.nodes: Dict[str, Node] = {}
        self.node_states: Dict[str, NodeState] = {}
        self._node_index: Dict[NodeType, List[str]] = {
            NodeType.CPU: [],
            NodeType.GPU: [],
            NodeType.FPGA: [],
        }

    def add_node(self, node: Node) -> None:
        """添加节点到集群

        Args:
            node: 节点对象
        """
        if node.node_id in self.nodes:
            raise ValueError(f"Node {node.node_id} already exists")

        self.nodes[node.node_id] = node

        # 初始化节点状态
        state = NodeState(node_id=node.node_id)
        state.set_capacities(
            cpu=node.cpu_capacity,
            memory=node.memory_capacity,
            gpu=node.gpu_capacity,
            fpga=node.fpga_capacity
        )
        self.node_states[node.node_id] = state

        # 添加到索引
        self._node_index[node.node_type].append(node.node_id)

    def remove_node(self, node_id: str) -> None:
        """从集群移除节点

        Args:
            node_id: 节点ID
        """
        if node_id not in self.nodes:
            raise ValueError(f"Node {node_id} not found")

        node = self.nodes[node_id]
        self._node_index[node.node_type].remove(node_id)
        del self.nodes[node_id]
        del self.node_states[node_id]

    def get_node(self, node_id: str) -> Optional[Node]:
        """获取节点"""
        return self.nodes.get(node_id)

    def get_node_state(self, node_id: str) -> Optional[NodeState]:
        """获取节点状态"""
        return self.node_states.get(node_id)

    def get_nodes_by_type(self, node_type: NodeType) -> List[Node]:
        """获取指定类型的所有节点"""
        return [self.nodes[nid] for nid in self._node_index[node_type]]

    def can_allocate(self, task: Task, node_id: str) -> bool:
        """检查是否可以在指定节点分配任务

        Args:
            task: 待分配任务
            node_id: 目标节点ID

        Returns:
            是否可以分配
        """
        if node_id not in self.nodes:
            return False

        node = self.nodes[node_id]
        state = self.node_states[node_id]

        # 检查资源是否足够
        if state.cpu_available < task.cpu_requirement:
            return False
        if state.memory_available < task.memory_requirement:
            return False
        if state.gpu_available < task.gpu_requirement:
            return False
        if state.fpga_available < task.fpga_requirement:
            return False

        # 检查亲和性约束
        if task.affinity and node_id not in task.affinity:
            return False
        if task.anti_affinity and node_id in task.anti_affinity:
            return False

        return True

    def allocate(self, task: Task, node_id: str, current_time: float) -> bool:
        """在指定节点分配任务

        Args:
            task: 待分配任务
            node_id: 目标节点ID
            current_time: 当前时间

        Returns:
            是否分配成功
        """
        if not self.can_allocate(task, node_id):
            return False

        state = self.node_states[node_id]

        # 分配资源
        state.cpu_used += task.cpu_requirement
        state.memory_used += task.memory_requirement
        state.gpu_used += task.gpu_requirement
        state.fpga_used += task.fpga_requirement
        state.running_tasks.append(task.task_id)

        # 更新任务状态
        task.assigned_node = node_id
        task.start_time = current_time
        task.end_time = current_time + task.duration

        # 更新功耗
        self._update_power(node_id)

        return True

    def deallocate(self, task: Task) -> None:
        """释放任务占用的资源

        Args:
            task: 任务对象
        """
        if task.assigned_node is None:
            return

        node_id = task.assigned_node
        state = self.node_states[node_id]

        # 释放资源
        state.cpu_used -= task.cpu_requirement
        state.memory_used -= task.memory_requirement
        state.gpu_used -= task.gpu_requirement
        state.fpga_used -= task.fpga_requirement

        if task.task_id in state.running_tasks:
            state.running_tasks.remove(task.task_id)

        task.is_completed = True

        # 更新功耗
        self._update_power(node_id)

    def _update_power(self, node_id: str) -> None:
        """更新节点功耗

        Args:
            node_id: 节点ID
        """
        node = self.nodes[node_id]
        state = self.node_states[node_id]

        # 计算CPU利用率
        cpu_util = state.cpu_used / node.cpu_capacity if node.cpu_capacity > 0 else 0

        # 线性功耗模型
        state.power_consumption = (
            node.power_idle + (node.power_max - node.power_idle) * cpu_util
        )

    def get_utilization(self) -> Dict[str, float]:
        """获取集群资源利用率

        Returns:
            各资源类型的利用率
        """
        total_cpu = sum(n.cpu_capacity for n in self.nodes.values())
        total_gpu = sum(n.gpu_capacity for n in self.nodes.values())
        total_fpga = sum(n.fpga_capacity for n in self.nodes.values())
        total_memory = sum(n.memory_capacity for n in self.nodes.values())

        used_cpu = sum(s.cpu_used for s in self.node_states.values())
        used_gpu = sum(s.gpu_used for s in self.node_states.values())
        used_fpga = sum(s.fpga_used for s in self.node_states.values())
        used_memory = sum(s.memory_used for s in self.node_states.values())

        return {
            "cpu_utilization": used_cpu / total_cpu if total_cpu > 0 else 0,
            "gpu_utilization": used_gpu / total_gpu if total_gpu > 0 else 0,
            "fpga_utilization": used_fpga / total_fpga if total_fpga > 0 else 0,
            "memory_utilization": used_memory / total_memory if total_memory > 0 else 0,
        }

    def get_total_power(self) -> float:
        """获取集群总功耗"""
        return sum(s.power_consumption for s in self.node_states.values())

    def get_state_vector(self) -> np.ndarray:
        """获取集群状态向量

        Returns:
            形状为 (num_nodes, 5) 的数组
            每行: [cpu_util, gpu_util, fpga_util, mem_util, power_ratio]
        """
        states = []
        for node_id, node in self.nodes.items():
            state = self.node_states[node_id]
            cpu_util = state.cpu_used / node.cpu_capacity if node.cpu_capacity > 0 else 0
            gpu_util = state.gpu_used / node.gpu_capacity if node.gpu_capacity > 0 else 0
            fpga_util = state.fpga_used / node.fpga_capacity if node.fpga_capacity > 0 else 0
            mem_util = state.memory_used / node.memory_capacity if node.memory_capacity > 0 else 0
            power_ratio = state.power_consumption / node.power_max if node.power_max > 0 else 0

            states.append([cpu_util, gpu_util, fpga_util, mem_util, power_ratio])

        return np.array(states, dtype=np.float32)

    def get_node_type_vector(self) -> np.ndarray:
        """获取节点类型one-hot编码

        Returns:
            形状为 (num_nodes, 3) 的数组
            每行: [is_cpu, is_gpu, is_fpga]
        """
        type_vectors = []
        type_order = [NodeType.CPU, NodeType.GPU, NodeType.FPGA]

        for node in self.nodes.values():
            vec = [1.0 if node.node_type == t else 0.0 for t in type_order]
            type_vectors.append(vec)

        return np.array(type_vectors, dtype=np.float32)

    def get_available_nodes(self, task: Task) -> List[str]:
        """获取可以分配任务的节点列表

        Args:
            task: 任务对象

        Returns:
            可用节点ID列表
        """
        return [nid for nid in self.nodes if self.can_allocate(task, nid)]

    def reset(self) -> None:
        """重置集群状态"""
        for node_id, node in self.nodes.items():
            state = self.node_states[node_id]
            state.cpu_used = 0.0
            state.gpu_used = 0.0
            state.fpga_used = 0.0
            state.memory_used = 0.0
            state.running_tasks = []
            state.power_consumption = node.power_idle

    def __len__(self) -> int:
        """获取节点数量"""
        return len(self.nodes)

    def __repr__(self) -> str:
        """字符串表示"""
        cpu_count = len(self._node_index[NodeType.CPU])
        gpu_count = len(self._node_index[NodeType.GPU])
        fpga_count = len(self._node_index[NodeType.FPGA])
        return f"HeterogeneousCluster(cpu={cpu_count}, gpu={gpu_count}, fpga={fpga_count})"
