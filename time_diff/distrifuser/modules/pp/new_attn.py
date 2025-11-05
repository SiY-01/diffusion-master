import torch
from torch.nn import MultiheadAttention
from diffusers.utils import USE_PEFT_BACKEND
from torch import distributed as dist
from torch import nn
from torch.nn import functional as F
from distrifuser.modules.base_module import BaseModule
from distrifuser.utils import DistriConfig


class DistriAttentionPP(BaseModule):
    def __init__(self, module: MultiheadAttention, distri_config: DistriConfig):
        super(DistriAttentionPP, self).__init__(module, distri_config)

        # 提取原始MultiheadAttention参数
        assert isinstance(module, MultiheadAttention)
        self.embed_dim = module.embed_dim
        self.num_heads = module.num_heads

        # 拆分Q/K/V投影参数
        in_proj_weight = module.in_proj_weight
        in_proj_bias = module.in_proj_bias

        # 构造合并的KV投影层
        in_features = in_proj_weight.shape[1]  # 输入特征维度
        k_dim = v_dim = self.embed_dim  # K/V的投影维度

        # 创建合并的KV线性层
        self.to_kv = nn.Linear(
            in_features,
            2 * self.embed_dim,
            bias=in_proj_bias is not None,
            device=module.in_proj_weight.device,
            dtype=module.in_proj_weight.dtype,
        )

        # home 创建q线性层
        self.to_q = nn.Linear(
            in_features,
            self.embed_dim,
            bias=in_proj_bias is not None,
            device=module.in_proj_weight.device,
            dtype=module.in_proj_weight.dtype,
        )

        # 从原始参数复制权重和偏置（K和V部分）
        with torch.no_grad():
            # 权重复制（K和V部分）
            k_start = self.embed_dim
            v_start = 2 * self.embed_dim
            self.to_q.weight.data = in_proj_weight[:self.embed_dim, :]
            self.to_kv.weight.data[:self.embed_dim] = in_proj_weight[k_start:k_start + self.embed_dim]
            self.to_kv.weight.data[self.embed_dim:] = in_proj_weight[v_start:v_start + self.embed_dim]

            # 偏置复制（如果存在）
            if in_proj_bias is not None:
                self.to_q.bias.data=in_proj_bias[:self.embed_dim]
                self.to_kv.bias.data[:self.embed_dim] = in_proj_bias[k_start:k_start + self.embed_dim]
                self.to_kv.bias.data[self.embed_dim:] = in_proj_bias[v_start:v_start + self.embed_dim]

        
        # 处理输出投影
        self.out_proj = module.out_proj


class DistriCrossAttentionPP(DistriAttentionPP):
    def __init__(self, module: MultiheadAttention, distri_config: DistriConfig):
        super(DistriCrossAttentionPP, self).__init__(module, distri_config)
        self.kv_cache = None

    def forward(
            self,
            hidden_states: torch.FloatTensor,
            encoder_hidden_states: torch.FloatTensor or None = None,
            scale: float = 1.0,
            *args,
            **kwargs,
    ):
        assert encoder_hidden_states is not None
        recompute_kv = self.counter == 0

        attn = self.module
        residual = hidden_states

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )

        # 生成Q投影（使用原始MultiheadAttention的Q部分）
        q_proj = self.to_q(hidden_states)
        query = q_proj * (scale if not USE_PEFT_BACKEND else 1.0)

        if recompute_kv or self.kv_cache is None:
            # 生成KV投影
            kv = self.to_kv(encoder_hidden_states)
            self.kv_cache = kv
        else:
            kv = self.kv_cache

        key, value = torch.split(kv, kv.shape[-1] // 2, dim=-1)

        # 调整形状为多头格式
        head_dim = self.embed_dim // self.num_heads
        query = query.view(batch_size, -1, self.num_heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, self.num_heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, self.num_heads, head_dim).transpose(1, 2)

        # 计算注意力
        hidden_states = F.scaled_dot_product_attention(
            query, key, value,
            dropout_p=attn.dropout if self.training else 0.0,
            is_causal=False
        )

        # 恢复形状
        hidden_states = hidden_states.transpose(1, 2)
        hidden_states = hidden_states.reshape(batch_size, -1, self.embed_dim)

        # 输出投影
        hidden_states = self.out_proj(hidden_states)
        hidden_states = hidden_states + residual  # 残差连接

        self.counter += 1
        return hidden_states


class DistriSelfAttentionPP(DistriAttentionPP):
    def __init__(self, module: MultiheadAttention, distri_config: DistriConfig):
        super(DistriSelfAttentionPP, self).__init__(module, distri_config)
        self.comm_manager = None
        self.buffer_list = None
        self.idx = None

        # 添加 batch_first 属性
        self.batch_first = module.batch_first

    def _forward(self, hidden_states: torch.FloatTensor, scale: float = 1.0):
        attn = self.module
        distri_config = self.distri_config
        residual = hidden_states

        # 如果 batch_first=False，调整输入形状
        if not self.batch_first:
            hidden_states = hidden_states.transpose(0, 1)  # (seq_len, batch_size, embed_dim)
        batch_size, sequence_length, _ = hidden_states.shape

        # 生成Q投影（使用原始MultiheadAttention的Q部分）
        q_proj = self.to_q(hidden_states)
        query = q_proj * (scale if not USE_PEFT_BACKEND else 1.0)

        # 自注意力时encoder_hidden_states是自身
        encoder_hidden_states = hidden_states

        # 生成KV投影
        kv = self.to_kv(encoder_hidden_states)

        # 分布式通信处理
        if distri_config.n_device_per_batch == 1:
            full_kv = kv
        else:
            if self.buffer_list is None:  # 缓冲区未创建
                full_kv = torch.cat([kv for _ in range(distri_config.n_device_per_batch)], dim=1)
            elif distri_config.mode == "full_sync" or self.counter <= distri_config.warmup_steps:
                dist.all_gather(self.buffer_list, kv, group=distri_config.batch_group, async_op=False)
                full_kv = torch.cat(self.buffer_list, dim=1)
            else:
                new_buffer_list = [buffer for buffer in self.buffer_list]
                new_buffer_list[distri_config.split_idx()] = kv
                full_kv = torch.cat(new_buffer_list, dim=1)
                if distri_config.mode != "no_sync":
                    self.comm_manager.enqueue(self.idx, kv)

        # 拆分K/V
        key, value = torch.split(full_kv, full_kv.shape[-1] // 2, dim=-1)

        # 调整多头形状
        head_dim = self.embed_dim // self.num_heads
        query = query.view(batch_size, -1, self.num_heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, self.num_heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, self.num_heads, head_dim).transpose(1, 2)

        # 计算注意力
        hidden_states = F.scaled_dot_product_attention(
            query, key, value,
            dropout_p=attn.dropout if self.training else 0.0,
            is_causal=False
        )

        # 恢复形状
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, self.embed_dim)

        # 输出投影
        hidden_states = self.out_proj(hidden_states)

        # 残差连接（如果原始模块有）
        if hasattr(attn, 'residual_connection') and attn.residual_connection:
            hidden_states = hidden_states + residual

        # 输出缩放（如果原始模块有）
        if hasattr(attn, 'rescale_output_factor'):
            hidden_states = hidden_states / attn.rescale_output_factor

        # 如果 batch_first=False，恢复输出形状
        if not self.batch_first:
            hidden_states = hidden_states.transpose(0, 1)  # (seq_len, batch_size, embed_dim)

        return hidden_states

    def forward(
            self,
            hidden_states: torch.FloatTensor,
            encoder_hidden_states: torch.FloatTensor or None = None,
            scale: float = 1.0,
            *args,
            **kwargs,
    ) -> torch.FloatTensor:
        # 通信管理
        distri_config = self.distri_config
        if self.comm_manager is not None and self.comm_manager.handles is not None and self.idx is not None:
            if self.comm_manager.handles[self.idx] is not None:
                self.comm_manager.handles[self.idx].wait()
                self.comm_manager.handles[self.idx] = None

        # 缓冲区初始化
        b, l, c = hidden_states.shape
        if distri_config.n_device_per_batch > 1 and self.buffer_list is None:
            if self.comm_manager.buffer_list is None:
                self.idx = self.comm_manager.register_tensor(
                    shape=(b, l, self.to_kv.out_features),
                    torch_dtype=hidden_states.dtype,
                    layer_type="attn"
                )
            else:
                self.buffer_list = self.comm_manager.get_buffer_list(self.idx)

        # 执行前向计算
        output = self._forward(hidden_states, scale=scale)
        self.counter += 1
        return output


if __name__ == "__main__":
    # 初始化 MultiheadAttention
    embed_dim = 768
    num_heads = 12
    mha = nn.MultiheadAttention(embed_dim, num_heads)

    # 初始化 DistriSelfAttentionPP
    distri_config = DistriConfig()  # 假设已定义
    distri_attn = DistriSelfAttentionPP(mha, distri_config)

    # 随机输入
    batch_size = 2
    seq_len = 10
    hidden_states = torch.randn(batch_size, seq_len, embed_dim)

    # 前向计算
    output = distri_attn(hidden_states)

    # 检查输出形状
    assert output.shape == (batch_size, seq_len, embed_dim)