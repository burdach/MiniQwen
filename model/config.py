"""MiniQwen 文本模型。运行 python -m model.config 查看参数预算。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class MiniQwenConfig:
    vocab_size: int = 8192  # 暂定，训练前与分词器对齐
    hidden_size: int = 512
    intermediate_size: int = 1536
    num_hidden_layers: int = 16

    # 每四层中的最后一层使用带输出门控的全注意力。
    full_attention_interval: int = 4
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 64

    # 其余层使用 Gated DeltaNet。
    linear_num_key_heads: int = 4
    linear_num_value_heads: int = 8
    linear_key_head_dim: int = 64
    linear_value_head_dim: int = 64
    linear_conv_kernel_dim: int = 4

    max_position_embeddings: int = 512
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    tie_word_embeddings: bool = False

    def __post_init__(self):
        if any(v <= 0 for k, v in vars(self).items() if k != "tie_word_embeddings"):
            raise ValueError("维度、层数和其他数值参数必须为正")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("查询头数必须是 KV 头数的整数倍")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("线性注意力的 V 头数必须是 K 头数的整数倍")

    @property
    def layer_types(self):
        return tuple(
            "full_attention" if i % self.full_attention_interval == 0 else "linear_attention"
            for i in range(1, self.num_hidden_layers + 1)
        )

    def parameter_counts(self):
        """按无偏置文本模型计算，不含视觉模块和多 token 预测模块。"""
        d = self.hidden_size
        layers = self.num_hidden_layers
        full = self.layer_types.count("full_attention")
        q = self.num_attention_heads * self.head_dim
        kv = self.num_key_value_heads * self.head_dim
        k = self.linear_num_key_heads * self.linear_key_head_dim
        heads = self.linear_num_value_heads
        v = heads * self.linear_value_head_dim

        # Q、输出门、K、V、输出投影，以及 Q/K 归一化。
        attention = d * (3 * q + 2 * kv) + 2 * self.head_dim
        # Q/K/V、输出门、输出投影、两个动态系数，再加卷积和逐头参数。
        delta = d * (2 * k + 3 * v + 2 * heads)
        delta += (2 * k + v) * self.linear_conv_kernel_dim
        delta += 2 * heads + self.linear_value_head_dim

        return {
            "Embedding": self.vocab_size * d,
            "LM head": 0 if self.tie_word_embeddings else self.vocab_size * d,
            "SwiGLU": layers * 3 * d * self.intermediate_size,
            "Full attention": full * attention,
            "Gated DeltaNet": (layers - full) * delta,
            "RMSNorm (block + final)": (2 * layers + 1) * d,
        }


if __name__ == "__main__":
    counts = MiniQwenConfig().parameter_counts()
    for name, count in counts.items():
        print(f"{name:25} {count:>14,}")
    print(f"{'Total':25} {sum(counts.values()):>14,}")
