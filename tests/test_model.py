import torch
import torch.nn as nn

# 创建 Embedding 层
embedding = nn.Embedding(
    num_embeddings=8,
    embedding_dim=4
)

# 查看权重
print("Embedding Weight:")
print(embedding.weight)
print(embedding.weight.shape)


# 构造输入
input_ids = torch.tensor([
    [0, 2, 4],
    [1, 2, 5]
])

print("Input IDs:")
print(input_ids)
print(input_ids.shape)

# 前向传播
output = embedding(input_ids)

print("Output:")
print(output)
print(output.shape)

from model.config import MiniQwenConfig
from model.modeling_miniqwen import MiniQwenEmbedding


# 创建测试配置
config = MiniQwenConfig(
    vocab_size=8,
    hidden_size=4
)

# 创建手写 Embedding
my_embedding = MiniQwenEmbedding(config)

# 复制 PyTorch Embedding 的权重
with torch.no_grad():
    my_embedding.weight.copy_(embedding.weight)

# 前向传播
my_output = my_embedding(input_ids)

print("My Embedding Output:")
print(my_output)

# 比较两个版本
print("是否完全相同：")
print(torch.equal(output, my_output))

# ==========================
# 测试反向传播
# ==========================

# 计算损失
loss = output.sum()
my_loss = my_output.sum()

print("PyTorch Loss:")
print(loss)

print("My Loss:")
print(my_loss)

# 反向传播
loss.backward()
my_loss.backward()

# 查看官方 Embedding 的梯度
print("PyTorch Gradient:")
print(embedding.weight.grad)

# 查看手写Embedding 的梯度
print("My Gradient:")
print(my_embedding.weight.grad)

# 验证梯度是否一致
print("梯度是否完全相同：")

print(torch.equal(
    embedding.weight.grad,
    my_embedding.weight.grad
))

# 创建优化器
optimizer = torch.optim.SGD(
    my_embedding.parameters(),
    lr=0.1
)

# 保存更新前的权重
weight_before = my_embedding.weight.detach().clone()

# 更新权重
optimizer.step()

# 观察权重变化
weight_after = my_embedding.weight.detach().clone()

print("Weight Before:")
print(weight_before)

print("Weight After:")
print(weight_after)

print("Weight Change:")
print(weight_after-weight_before)

# 验证权重更新公式
expected_weight = weight_before - 0.1 * my_embedding.weight.grad

print("权重更新是否正确：")
print(torch.allclose(weight_after, expected_weight))

# 清除梯度
optimizer.zero_grad()

print("清除梯度后：")
print(my_embedding.weight.grad)