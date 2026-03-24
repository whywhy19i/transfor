from common_utils import nonzero_averaging
from mask_utils import masked_softmax
from model.attention_layer import *
from model.dynamic_attention_layer import *
from model.sub_layers import *
import torch
import torch.nn as nn
import torch.nn.functional as F


class DualAttentionNetwork(nn.Module):
    def __init__(self, config):
        """
            The implementation of dual attention network (DAN)
        :param config: a package of parameters
        """
        super(DualAttentionNetwork, self).__init__()

        self.fea_j_input_dim = config.fea_j_input_dim
        self.fea_m_input_dim = config.fea_m_input_dim
        self.output_dim_per_layer = config.layer_fea_output_dim
        self.num_heads_OAB = config.num_heads_OAB
        self.num_heads_MAB = config.num_heads_MAB
        self.last_layer_activate = nn.ELU()

        self.num_dan_layers = len(self.num_heads_OAB)
        assert len(config.num_heads_MAB) == self.num_dan_layers
        assert len(self.output_dim_per_layer) == self.num_dan_layers
        self.alpha = 0.2
        self.leaky_relu = nn.LeakyReLU(self.alpha)
        self.dropout_prob = config.dropout_prob

        num_heads_OAB_per_layer = [1] + self.num_heads_OAB
        num_heads_MAB_per_layer = [1] + self.num_heads_MAB

        # mid_dim = [self.embedding_output_dim] * (self.num_dan_layers - 1)
        mid_dim = self.output_dim_per_layer[:-1]

        j_input_dim_per_layer = [self.fea_j_input_dim] + mid_dim

        m_input_dim_per_layer = [self.fea_m_input_dim] + mid_dim

        self.op_attention_blocks = torch.nn.ModuleList()
        self.mch_attention_blocks = torch.nn.ModuleList()

        for i in range(self.num_dan_layers):
            self.op_attention_blocks.append(
                MultiHeadOpAttnBlock(
                    input_dim=num_heads_OAB_per_layer[i] * j_input_dim_per_layer[i],
                    num_heads=self.num_heads_OAB[i],
                    output_dim=self.output_dim_per_layer[i],
                    concat=True if i < self.num_dan_layers - 1 else False,
                    activation=nn.ELU() if i < self.num_dan_layers - 1 else self.last_layer_activate,
                    dropout_prob=self.dropout_prob
                )
            )

        for i in range(self.num_dan_layers):
            self.mch_attention_blocks.append(
                MultiHeadMchAttnBlock(
                    node_input_dim=num_heads_MAB_per_layer[i] * m_input_dim_per_layer[i],
                    edge_input_dim=num_heads_OAB_per_layer[i] * j_input_dim_per_layer[i],
                    num_heads=self.num_heads_MAB[i],
                    output_dim=self.output_dim_per_layer[i],
                    concat=True if i < self.num_dan_layers - 1 else False,
                    activation=nn.ELU() if i < self.num_dan_layers - 1 else self.last_layer_activate,
                    dropout_prob=self.dropout_prob
                )
            )

    def forward(self, fea_j, op_mask, candidate, fea_m, mch_mask, comp_idx):
        """
        :param candidate: the index of candidates  [sz_b, J]
        :param fea_j: input operation feature vectors with shape [sz_b, N, 8]
        :param op_mask: used for masking nonexistent predecessors/successor
                        (with shape [sz_b, N, 3])
        :param fea_m: input operation feature vectors with shape [sz_b, M, 6]
        :param mch_mask: used for masking attention coefficients (with shape [sz_b, M, M])
        :param comp_idx: a tensor with shape [sz_b, M, M, J] used for computing T_E
                    the value of comp_idx[i, k, q, j] (any i) means whether
                    machine $M_k$ and $M_q$ are competing for candidate[i,j]
        :return:
            fea_j.shape = [sz_b, N, output_dim]
            fea_m.shape = [sz_b, M, output_dim]
            fea_j_global.shape = [sz_b, output_dim]
            fea_m_global.shape = [sz_b, output_dim]
        """
        sz_b, M, _, J = comp_idx.size()

        comp_idx_for_mul = comp_idx.reshape(sz_b, -1, J)

        for layer in range(self.num_dan_layers):
            candidate_idx = candidate.unsqueeze(-1). \
                repeat(1, 1, fea_j.shape[-1]).type(torch.int64)

            # fea_j_jc: candidate features with shape [sz_b, N, J]
            fea_j_jc = torch.gather(fea_j, 1, candidate_idx).type(torch.float32)
            comp_val_layer = torch.matmul(comp_idx_for_mul,
                                     fea_j_jc).reshape(sz_b, M, M, -1)
            fea_j = self.op_attention_blocks[layer](fea_j, op_mask)
            fea_m = self.mch_attention_blocks[layer](fea_m, mch_mask, comp_val_layer)

        fea_j_global = nonzero_averaging(fea_j)
        fea_m_global = nonzero_averaging(fea_m)

        return fea_j, fea_m, fea_j_global, fea_m_global


class DynamicDualAttentionNetwork(nn.Module):
    """
    动态双注意力网络:改进版DAN,支持层级自适应注意力机制

    创新点:
    1. 机器注意力块:局部竞争 ↔ 全局协调的动态切换
    2. 操作注意力块:基于紧急度的前驱/后继关注权重调整
    3. 层级先验:浅层偏向局部,深层偏向全局

    向后兼容:当enable_dynamic=False时,完全退化为传统DAN
    """
    def __init__(self, config):
        """
        Args:
            config: 配置对象,需包含:
                - enable_dynamic_attention (bool): 是否启用动态注意力
                - enable_temporal_op_attn (bool): 是否启用时序感知的OAB
                其他参数同DualAttentionNetwork
        """
        super(DynamicDualAttentionNetwork, self).__init__()

        self.fea_j_input_dim = config.fea_j_input_dim
        self.fea_m_input_dim = config.fea_m_input_dim
        self.output_dim_per_layer = config.layer_fea_output_dim
        self.num_heads_OAB = config.num_heads_OAB
        self.num_heads_MAB = config.num_heads_MAB
        self.last_layer_activate = nn.ELU()

        self.num_dan_layers = len(self.num_heads_OAB)
        assert len(config.num_heads_MAB) == self.num_dan_layers
        assert len(self.output_dim_per_layer) == self.num_dan_layers

        self.alpha = 0.2
        self.leaky_relu = nn.LeakyReLU(self.alpha)
        self.dropout_prob = config.dropout_prob

        # 动态注意力开关
        self.enable_dynamic_mch = getattr(config, 'enable_dynamic_attention', False)
        self.enable_temporal_op = getattr(config, 'enable_temporal_op_attn', False)

        num_heads_OAB_per_layer = [1] + self.num_heads_OAB
        num_heads_MAB_per_layer = [1] + self.num_heads_MAB

        mid_dim = self.output_dim_per_layer[:-1]

        j_input_dim_per_layer = [self.fea_j_input_dim] + mid_dim
        m_input_dim_per_layer = [self.fea_m_input_dim] + mid_dim

        self.op_attention_blocks = torch.nn.ModuleList()
        self.mch_attention_blocks = torch.nn.ModuleList()

        # 构建OAB:根据配置选择传统或动态版本
        for i in range(self.num_dan_layers):
            if self.enable_temporal_op:
                self.op_attention_blocks.append(
                    MultiHeadDynamicOpAttnBlock(
                        input_dim=num_heads_OAB_per_layer[i] * j_input_dim_per_layer[i],
                        num_heads=self.num_heads_OAB[i],
                        output_dim=self.output_dim_per_layer[i],
                        concat=True if i < self.num_dan_layers - 1 else False,
                        activation=nn.ELU() if i < self.num_dan_layers - 1 else self.last_layer_activate,
                        dropout_prob=self.dropout_prob,
                        enable_temporal_aware=True
                    )
                )
            else:
                # 使用传统OAB
                self.op_attention_blocks.append(
                    MultiHeadOpAttnBlock(
                        input_dim=num_heads_OAB_per_layer[i] * j_input_dim_per_layer[i],
                        num_heads=self.num_heads_OAB[i],
                        output_dim=self.output_dim_per_layer[i],
                        concat=True if i < self.num_dan_layers - 1 else False,
                        activation=nn.ELU() if i < self.num_dan_layers - 1 else self.last_layer_activate,
                        dropout_prob=self.dropout_prob
                    )
                )

        # 构建MAB:根据配置选择传统或动态版本
        for i in range(self.num_dan_layers):
            if self.enable_dynamic_mch:
                self.mch_attention_blocks.append(
                    MultiHeadDynamicMchAttnBlock(
                        node_input_dim=num_heads_MAB_per_layer[i] * m_input_dim_per_layer[i],
                        edge_input_dim=num_heads_OAB_per_layer[i] * j_input_dim_per_layer[i],
                        num_heads=self.num_heads_MAB[i],
                        output_dim=self.output_dim_per_layer[i],
                        concat=True if i < self.num_dan_layers - 1 else False,
                        activation=nn.ELU() if i < self.num_dan_layers - 1 else self.last_layer_activate,
                        dropout_prob=self.dropout_prob,
                        enable_dynamic_gate=True,
                        layer_idx=i,
                        total_layers=self.num_dan_layers
                    )
                )
            else:
                # 使用传统MAB
                self.mch_attention_blocks.append(
                    MultiHeadMchAttnBlock(
                        node_input_dim=num_heads_MAB_per_layer[i] * m_input_dim_per_layer[i],
                        edge_input_dim=num_heads_OAB_per_layer[i] * j_input_dim_per_layer[i],
                        num_heads=self.num_heads_MAB[i],
                        output_dim=self.output_dim_per_layer[i],
                        concat=True if i < self.num_dan_layers - 1 else False,
                        activation=nn.ELU() if i < self.num_dan_layers - 1 else self.last_layer_activate,
                        dropout_prob=self.dropout_prob
                    )
                )

    def forward(self, fea_j, op_mask, candidate, fea_m, mch_mask, comp_idx):
        """
        前向传播,与DualAttentionNetwork接口完全一致
        """
        sz_b, M, _, J = comp_idx.size()

        comp_idx_for_mul = comp_idx.reshape(sz_b, -1, J)

        for layer in range(self.num_dan_layers):
            candidate_idx = candidate.unsqueeze(-1). \
                repeat(1, 1, fea_j.shape[-1]).type(torch.int64)

            fea_j_jc = torch.gather(fea_j, 1, candidate_idx).type(torch.float32)
            comp_val_layer = torch.matmul(comp_idx_for_mul,
                                     fea_j_jc).reshape(sz_b, M, M, -1)
            fea_j = self.op_attention_blocks[layer](fea_j, op_mask)
            fea_m = self.mch_attention_blocks[layer](fea_m, mch_mask, comp_val_layer)

        fea_j_global = nonzero_averaging(fea_j)
        fea_m_global = nonzero_averaging(fea_m)

        return fea_j, fea_m, fea_j_global, fea_m_global


class DANIEL(nn.Module):
    def __init__(self, config):
        """
            The implementation of the proposed learning framework for fjsp
        :param config: a package of parameters
        """
        super(DANIEL, self).__init__()
        device = torch.device(config.device)

        # pair features input dim with fixed value
        self.pair_input_dim = 13

        self.embedding_output_dim = config.layer_fea_output_dim[-1]
        # critic extra global stats
        self.critic_use_pair_stats = bool(getattr(config, 'critic_use_pair_stats', False))
        self.critic_extra_dim = 3 if self.critic_use_pair_stats else 0

        self.feature_exact = DualAttentionNetwork(config).to(
            device)
        self.actor = Actor(config.num_mlp_layers_actor, 4 * self.embedding_output_dim + self.pair_input_dim,
                           config.hidden_dim_actor, 1).to(device)
        self.critic = Critic(config.num_mlp_layers_critic,
                             2 * self.embedding_output_dim + self.critic_extra_dim,
                             config.hidden_dim_critic,
                             1).to(device)

    def forward(self, fea_j, op_mask, candidate, fea_m, mch_mask, comp_idx, dynamic_pair_mask, fea_pairs):
        """
        :param candidate: the index of candidate operations with shape [sz_b, J]
        :param fea_j: input operation feature vectors with shape [sz_b, N, 8]
        :param op_mask: used for masking nonexistent predecessors/successor
                        (with shape [sz_b, N, 3])
        :param fea_m: input operation feature vectors with shape [sz_b, M, 6]
        :param mch_mask: used for masking attention coefficients (with shape [sz_b, M, M])
        :param comp_idx: a tensor with shape [sz_b, M, M, J] used for computing T_E
                    the value of comp_idx[i, k, q, j] (any i) means whether
                    machine $M_k$ and $M_q$ are competing for candidate[i,j]
        :param dynamic_pair_mask: a tensor with shape [sz_b, J, M], used for masking
                            incompatible op-mch pairs
        :param fea_pairs: pair features with shape [sz_b, J, M, 8]
        :return:
            pi: scheduling policy with shape [sz_b, J*M]
            v: the value of state with shape [sz_b, 1]
        """

        fea_j, fea_m, fea_j_global, fea_m_global = self.feature_exact(fea_j, op_mask, candidate, fea_m, mch_mask,
                                                                      comp_idx)
        sz_b, M, _, J = comp_idx.size()
        d = fea_j.size(-1)

        # collect the input of decision-making network
        candidate_idx = candidate.unsqueeze(-1).repeat(1, 1, d)
        candidate_idx = candidate_idx.type(torch.int64)

        Fea_j_JC = torch.gather(fea_j, 1, candidate_idx)

        Fea_j_JC_serialized = Fea_j_JC.unsqueeze(2).repeat(1, 1, M, 1).reshape(sz_b, M * J, d)
        Fea_m_serialized = fea_m.unsqueeze(1).repeat(1, J, 1, 1).reshape(sz_b, M * J, d)

        Fea_Gj_input = fea_j_global.unsqueeze(1).expand_as(Fea_j_JC_serialized)
        Fea_Gm_input = fea_m_global.unsqueeze(1).expand_as(Fea_j_JC_serialized)

        # Preserve unflattened fea_pairs for critic extras; actor consumes flattened
        raw_pairs = fea_pairs
        fea_pairs = fea_pairs.reshape(sz_b, -1, self.pair_input_dim)
        # candidate_feature.shape = [sz_b, J*M, 4*output_dim + self.pair_input_dim]
        candidate_feature = torch.cat((Fea_j_JC_serialized, Fea_m_serialized, Fea_Gj_input,
                                       Fea_Gm_input, fea_pairs), dim=-1)

        candidate_scores = self.actor(candidate_feature)
        logits = candidate_scores.squeeze(-1)

        # Unified masked softmax: build feasibility mask as 1=feasible
        action_mask = (~dynamic_pair_mask).reshape(sz_b, -1).to(dtype=logits.dtype)
        pi = masked_softmax(logits, action_mask, dim=1)

        # Optional aggregate feasible-pair stats to help critic see global structure
        if self.critic_use_pair_stats:
            try:
                # dynamic_pair_mask: [B, J, M]; True=masked/infeasible
                feas_mask = (~dynamic_pair_mask).to(dtype=torch.float32)
                B, Jb, Mb = feas_mask.size()
                feas_ratio = feas_mask.mean(dim=(1, 2))  # [B]
                feas_ratio = feas_ratio.unsqueeze(-1)     # [B,1]

                # Structural ETA stats from fea_pairs (normalized times): last 3 dims are [eta_arrival_norm, eta_move_norm, job_move_norm]
                # raw_pairs: [B, J, M, pair_input_dim]
                if raw_pairs is not None and raw_pairs.size(-1) >= 3:
                    eta_arrival = raw_pairs[..., -3]  # [B,J,M]
                    pos_mask = (eta_arrival > 0).to(dtype=torch.float32)
                    w = (feas_mask * pos_mask)  # [B,J,M]
                    denom = w.sum(dim=(1, 2)).clamp(min=1.0).unsqueeze(-1)  # [B,1]
                    eta_sum = (eta_arrival * w).sum(dim=(1, 2)).unsqueeze(-1)  # [B,1]
                    eta_mean = eta_sum / denom  # [B,1]
                    eta_mean_b = eta_mean.view(B, 1, 1)
                    diff2 = ((eta_arrival - eta_mean_b) ** 2) * w
                    eta_var = diff2.sum(dim=(1, 2)).unsqueeze(-1) / denom  # [B,1]
                    eta_std = torch.sqrt(torch.clamp(eta_var, min=0.0))    # [B,1]
                else:
                    eta_mean = torch.zeros(B, 1, device=fea_j_global.device)
                    eta_std = torch.zeros(B, 1, device=fea_j_global.device)

                critic_extras = torch.cat([feas_ratio, eta_mean, eta_std], dim=-1)  # [B,3]
            except Exception:
                critic_extras = torch.zeros(fea_j_global.size(0), self.critic_extra_dim, device=fea_j_global.device)
            global_feature = torch.cat((fea_j_global, fea_m_global, critic_extras), dim=-1)
        else:
            global_feature = torch.cat((fea_j_global, fea_m_global), dim=-1)
        v = self.critic(global_feature)
        return pi, v


class DynamicDANIEL(nn.Module):
    """
    使用动态注意力网络的FJSP求解模型

    与DANIEL的唯一区别:feature_exact使用DynamicDualAttentionNetwork
    其他所有组件(Actor, Critic)完全相同,确保公平对比
    """
    def __init__(self, config):
        super(DynamicDANIEL, self).__init__()
        device = torch.device(config.device)

        self.pair_input_dim = 13
        self.embedding_output_dim = config.layer_fea_output_dim[-1]
        self.critic_use_pair_stats = bool(getattr(config, 'critic_use_pair_stats', False))
        self.critic_extra_dim = 3 if self.critic_use_pair_stats else 0

        # 唯一区别:使用动态注意力网络
        self.feature_exact = DynamicDualAttentionNetwork(config).to(device)

        # Actor和Critic完全相同
        self.actor = Actor(config.num_mlp_layers_actor,
                          4 * self.embedding_output_dim + self.pair_input_dim,
                          config.hidden_dim_actor, 1).to(device)
        self.critic = Critic(config.num_mlp_layers_critic,
                            2 * self.embedding_output_dim + self.critic_extra_dim,
                            config.hidden_dim_critic, 1).to(device)

    def forward(self, fea_j, op_mask, candidate, fea_m, mch_mask, comp_idx, dynamic_pair_mask, fea_pairs):
        """
        前向传播,与DANIEL接口完全一致
        """
        fea_j, fea_m, fea_j_global, fea_m_global = self.feature_exact(fea_j, op_mask, candidate, fea_m, mch_mask,
                                                                      comp_idx)
        sz_b, M, _, J = comp_idx.size()
        d = fea_j.size(-1)

        candidate_idx = candidate.unsqueeze(-1).repeat(1, 1, d)
        candidate_idx = candidate_idx.type(torch.int64)

        Fea_j_JC = torch.gather(fea_j, 1, candidate_idx)

        Fea_j_JC_serialized = Fea_j_JC.unsqueeze(2).repeat(1, 1, M, 1).reshape(sz_b, M * J, d)
        Fea_m_serialized = fea_m.unsqueeze(1).repeat(1, J, 1, 1).reshape(sz_b, M * J, d)

        Fea_Gj_input = fea_j_global.unsqueeze(1).expand_as(Fea_j_JC_serialized)
        Fea_Gm_input = fea_m_global.unsqueeze(1).expand_as(Fea_j_JC_serialized)

        raw_pairs = fea_pairs
        fea_pairs = fea_pairs.reshape(sz_b, -1, self.pair_input_dim)
        candidate_feature = torch.cat((Fea_j_JC_serialized, Fea_m_serialized, Fea_Gj_input,
                                       Fea_Gm_input, fea_pairs), dim=-1)

        candidate_scores = self.actor(candidate_feature)
        logits = candidate_scores.squeeze(-1)

        action_mask = (~dynamic_pair_mask).reshape(sz_b, -1).to(dtype=logits.dtype)
        pi = masked_softmax(logits, action_mask, dim=1)

        if self.critic_use_pair_stats:
            try:
                feas_mask = (~dynamic_pair_mask).to(dtype=torch.float32)
                B, Jb, Mb = feas_mask.size()
                feas_ratio = feas_mask.mean(dim=(1, 2))
                feas_ratio = feas_ratio.unsqueeze(-1)

                if raw_pairs is not None and raw_pairs.size(-1) >= 3:
                    eta_arrival = raw_pairs[..., -3]
                    pos_mask = (eta_arrival > 0).to(dtype=torch.float32)
                    w = (feas_mask * pos_mask)
                    denom = w.sum(dim=(1, 2)).clamp(min=1.0).unsqueeze(-1)
                    eta_sum = (eta_arrival * w).sum(dim=(1, 2)).unsqueeze(-1)
                    eta_mean = eta_sum / denom
                    eta_mean_b = eta_mean.view(B, 1, 1)
                    diff2 = ((eta_arrival - eta_mean_b) ** 2) * w
                    eta_var = diff2.sum(dim=(1, 2)).unsqueeze(-1) / denom
                    eta_std = torch.sqrt(torch.clamp(eta_var, min=0.0))
                else:
                    eta_mean = torch.zeros(B, 1, device=fea_j_global.device)
                    eta_std = torch.zeros(B, 1, device=fea_j_global.device)

                critic_extras = torch.cat([feas_ratio, eta_mean, eta_std], dim=-1)
            except Exception:
                critic_extras = torch.zeros(fea_j_global.size(0), self.critic_extra_dim, device=fea_j_global.device)
            global_feature = torch.cat((fea_j_global, fea_m_global, critic_extras), dim=-1)
        else:
            global_feature = torch.cat((fea_j_global, fea_m_global), dim=-1)
        v = self.critic(global_feature)
        return pi, v
