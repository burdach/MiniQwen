import torch
import torch.nn as nn

from .config import MiniQwenConfig

class MiniQwenEmbedding(nn.Module):
        def __init__(self, config: MiniQwenConfig):
                super().__init__()

                self.weight = nn.Parameter(
                        torch.randn(config.vocab_size, config.hidden_size)
                )
        def forward(self, input_ids):
                return self.weight[input_ids]