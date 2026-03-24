"""
Dynamic Attention Layers with Layer-wise Gating Mechanism
创新点:注意力权重在"局部竞争"和"全局协调"模式间动态切换

与传统DAN的区别:
1. 传统DAN:所有层共享同一套静态注意力计算逻辑
2. 动态注意力:每层根据当前状态自适应调整关注模式
   - 浅层偏向局部竞争(edge-driven)
   - 深层偏向全局协调(node-driven)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicSingleMchAttnBlock(nn.Module):
    """
    动态机器注意力块:通过门控机制融合局部和全局注意力模式

    核心创新:
    - 局部模式:关注机器间的竞争关系(edge-driven,使用comp_val)
    - 全局模式:关注机器自身状态(node-driven,忽略edge)
    - 门控网络:根据机器状态动态选择模式混合比例
    """
    def __init__(self, node_input_dim, edge_input_dim, output_dim, dropout_prob,
                 enable_dynamic_gate=True):
        """
        Args:
            node_input_dim: 机器节点特征维度
            edge_input_dim: 边特征(竞争信息)维度
            output_dim: 输出特征维度
            dropout_prob: Dropout概率
            enable_dynamic_gate: 是否启用动态门控(False时退化为传统MAB)
        """
        super(DynamicSingleMchAttnBlock, self).__init__()
        self.node_in_features = node_input_dim
        self.edge_in_features = edge_input_dim
        self.out_features = output_dim
        self.alpha = 0.2
        self.enable_dynamic_gate = enable_dynamic_gate

        # 节点和边的投影权重(与原始DAN一致)
        self.W = nn.Parameter(torch.empty(size=(node_input_dim, output_dim)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)

        self.W_edge = nn.Parameter(torch.empty(size=(edge_input_dim, output_dim)))
        nn.init.xavier_uniform_(self.W_edge.data, gain=1.414)

        # 注意力系数计算权重
        self.a = nn.Parameter(torch.empty(size=(3 * output_dim, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        self.leaky_relu = nn.LeakyReLU(self.alpha)
        self.dropout = nn.Dropout(p=dropout_prob)

        # 新增:门控网络(极简设计,避免过拟合)
        if self.enable_dynamic_gate:
            self.gate_net = nn.Sequential(
                nn.Linear(node_input_dim, max(output_dim // 4, 8)),  # 压缩维度
                nn.ReLU(),
                nn.Linear(max(output_dim // 4, 8), 2),  # 输出2维:[local_gate, global_gate]
                nn.Softmax(dim=-1)  # 确保和为1
            )

    def forward(self, h, mch_mask, comp_val):
        """
        Args:
            h: [B, M, node_input_dim] - 机器节点特征
            mch_mask: [B, M, M] - 注意力mask
            comp_val: [B, M, M, edge_input_dim] - 边特征(竞争强度)
        Returns:
            h_prime: [B, M, output_dim] - 更新后的机器特征
        """
        Wh = torch.matmul(h, self.W)  # [B, M, output_dim]
        W_edge = torch.matmul(comp_val, self.W_edge)  # [B, M, M, output_dim]

        # 计算注意力系数
        e = self.get_attention_coef(Wh, W_edge, h)

        # Masking和归一化
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(mch_mask > 0, e, zero_vec)
        attention = F.softmax(attention, dim=-1)
        attention = self.dropout(attention)

        # 聚合特征
        h_prime = torch.matmul(attention, Wh)

        return h_prime

    def get_attention_coef(self, Wh, W_edge, h_raw):
        """
        计算动态注意力系数

        Args:
            Wh: [B, M, D] - 投影后的节点特征
            W_edge: [B, M, M, D] - 投影后的边特征
            h_raw: [B, M, node_input_dim] - 原始节点特征(用于门控)
        Returns:
            e: [B, M, M] - 注意力logits
        """
        B, M, D = Wh.shape

        # 1. 局部注意力(传统方式:节点+边特征)
        Wh1 = torch.matmul(Wh, self.a[:self.out_features, :])  # [B, M, 1]
        Wh2 = torch.matmul(Wh, self.a[self.out_features:2*self.out_features, :])
        edge_feas = torch.matmul(W_edge, self.a[2*self.out_features:, :])  # [B, M, M, 1]

        e_local = Wh1 + Wh2.transpose(-1, -2) + edge_feas.squeeze(-1)  # [B, M, M]
        e_local = self.leaky_relu(e_local)

        if not self.enable_dynamic_gate:
            # 退化为传统MAB
            return e_local

        # 2. 全局注意力(只看节点特征,忽略边)
        e_global = Wh1 + Wh2.transpose(-1, -2)  # [B, M, M]
        e_global = self.leaky_relu(e_global)

        # 3. 动态门控融合
        gates = self.gate_net(h_raw)  # [B, M, 2]
        gate_local = gates[:, :, 0].unsqueeze(-1)   # [B, M, 1]
        gate_global = gates[:, :, 1].unsqueeze(-1)  # [B, M, 1]

        # 广播到[B, M, M]:每个源节点有自己的gate
        e = gate_local * e_local + gate_global * e_global

        return e


class MultiHeadDynamicMchAttnBlock(nn.Module):
    """
    多头动态机器注意力块,支持层级先验引导
    """
    def __init__(self, node_input_dim, edge_input_dim, output_dim, dropout_prob,
                 num_heads, activation, concat=True, enable_dynamic_gate=True,
                 layer_idx=0, total_layers=1):
        """
        Args:
            layer_idx: 当前层索引(0-based)
            total_layers: 总层数
            其他参数同传统MultiHeadMchAttnBlock
        """
        super(MultiHeadDynamicMchAttnBlock, self).__init__()
        self.dropout = nn.Dropout(p=dropout_prob)
        self.concat = concat
        self.activation = activation
        self.num_heads = num_heads
        self.enable_dynamic_gate = enable_dynamic_gate

        # 使用动态注意力块
        self.attentions = [
            DynamicSingleMchAttnBlock(
                node_input_dim, edge_input_dim, output_dim, dropout_prob,
                enable_dynamic_gate=enable_dynamic_gate
            )
            for _ in range(num_heads)
        ]

        for i, attention in enumerate(self.attentions):
            self.add_module(f'attention_{i}', attention)

            # 设置层级先验:浅层偏向局部,深层偏向全局
            if enable_dynamic_gate and total_layers > 1:
                # prior_bias ∈ [-1, 1]: -1(第0层) → 1(最后一层)
                prior_bias = (2.0 * layer_idx / (total_layers - 1)) - 1.0
                # 调整global gate的偏置(正值→偏向全局)
                attention.gate_net[-2].bias.data[1] += prior_bias * 0.5
                # 调整local gate的偏置(负值→偏向局部)
                attention.gate_net[-2].bias.data[0] -= prior_bias * 0.5

    def forward(self, h, mch_mask, comp_val):
        """
        Args:
            h: [B, M, node_input_dim] - 机器节点特征
            mch_mask: [B, M, M] - 注意力mask
            comp_val: [B, M, M, edge_input_dim] - 边特征
        Returns:
            h: [B, M, output_dim * num_heads] (if concat) or [B, M, output_dim]
        """
        h = self.dropout(h)

        h_heads = [att(h, mch_mask, comp_val) for att in self.attentions]

        if self.concat:
            h = torch.cat(h_heads, dim=-1)
        else:
            h = torch.stack(h_heads, dim=-1)
            h = h.mean(dim=-1)

        return h if self.activation is None else self.activation(h)


class DynamicSingleOpAttnBlock(nn.Module):
    """
    动态操作注意力块:根据操作紧急度调整前驱/后继关注权重

    直觉:
    - 紧急操作(关键路径)应更关注后继,避免阻塞下游
    - 松弛操作应更关注前驱,确保依赖满足
    """
    def __init__(self, input_dim, output_dim, dropout_prob, enable_temporal_aware=True):
        """
        Args:
            enable_temporal_aware: 是否启用时序感知(False时退化为传统OAB)
        """
        super(DynamicSingleOpAttnBlock, self).__init__()
        self.in_features = input_dim
        self.out_features = output_dim
        self.alpha = 0.2
        self.enable_temporal_aware = enable_temporal_aware

        self.W = nn.Parameter(torch.empty(size=(input_dim, output_dim)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        self.a = nn.Parameter(torch.empty(size=(2 * output_dim, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

        self.leaky_relu = nn.LeakyReLU(self.alpha)
        self.dropout = nn.Dropout(p=dropout_prob)

        # 新增:紧急度评估网络
        if self.enable_temporal_aware:
            self.urgency_net = nn.Linear(input_dim, 1)

    def forward(self, h, op_mask):
        """
        Args:
            h: [B, N, input_dim] - 操作特征
            op_mask: [B, N, 3] - [前驱, 自己, 后继]的mask
        Returns:
            h_new: [B, N, output_dim]
        """
        Wh = torch.matmul(h, self.W)
        sz_b, N, _ = Wh.size()

        # 构造邻域特征:[前驱, 自己, 后继]
        Wh_concat = torch.stack([Wh.roll(1, dims=1), Wh, Wh.roll(-1, dims=1)], dim=-2)

        Wh1 = torch.matmul(Wh, self.a[:self.out_features, :])
        Wh2 = torch.matmul(Wh, self.a[self.out_features:, :])

        Wh2_concat = torch.stack([Wh2.roll(1, dims=1), Wh2, Wh2.roll(-1, dims=1)], dim=-1)

        # 计算注意力logits
        e = Wh1.unsqueeze(-1) + Wh2_concat
        e = self.leaky_relu(e)

        # 时序调制
        if self.enable_temporal_aware:
            urgency = torch.sigmoid(self.urgency_net(h))  # [B, N, 1]
            # 紧急度高→增加后继权重,降低前驱权重
            weight_adj = torch.stack([
                1.0 - 0.5 * urgency,  # 前驱权重:紧急时降低
                torch.ones_like(urgency),  # 自己:不变
                1.0 + 0.5 * urgency   # 后继权重:紧急时提高
            ], dim=-1).squeeze(-2)  # [B, N, 3]

            e = e * weight_adj.unsqueeze(-2)  # 广播到[B,N,1,3]

        # Masking和归一化
        zero_vec = -9e15 * torch.ones_like(e)
        attention = torch.where(op_mask.unsqueeze(-2) > 0, zero_vec, e)
        attention = F.softmax(attention, dim=-1)
        attention = self.dropout(attention)

        h_new = torch.matmul(attention, Wh_concat).squeeze(-2)

        return h_new


class MultiHeadDynamicOpAttnBlock(nn.Module):
    """
    多头动态操作注意力块
    """
    def __init__(self, input_dim, output_dim, dropout_prob, num_heads, activation,
                 concat=True, enable_temporal_aware=True):
        super(MultiHeadDynamicOpAttnBlock, self).__init__()
        self.dropout = nn.Dropout(p=dropout_prob)
        self.num_heads = num_heads
        self.concat = concat
        self.activation = activation

        self.attentions = [
            DynamicSingleOpAttnBlock(input_dim, output_dim, dropout_prob,
                                     enable_temporal_aware=enable_temporal_aware)
            for _ in range(num_heads)
        ]
        for i, attention in enumerate(self.attentions):
            self.add_module(f'attention_{i}', attention)

    def forward(self, h, op_mask):
        """
        Args:
            h: [B, N, input_dim]
            op_mask: [B, N, 3]
        Returns:
            h: [B, N, output_dim * num_heads] (if concat) or [B, N, output_dim]
        """
        h = self.dropout(h)

        h_heads = [att(h, op_mask) for att in self.attentions]

        if self.concat:
            h = torch.cat(h_heads, dim=-1)
        else:
            h = torch.stack(h_heads, dim=-1)
            h = h.mean(dim=-1)

        return h if self.activation is None else self.activation(h)
