# test_amdf.py
from amdf import AMDF
import torch
torch.manual_seed(42)

# 1️⃣ 形状通过（你已有）
x  = torch.randn(2, 512, 32, 32)
net = AMDF(512)
out = net(x)
assert out.shape == x.shape, "Shape mismatch"
print("✅ Shape check passed")

# 2️⃣ 任意 channels 通过（W2 会换 256/128）
for c in [64, 256, 512]:
    x  = torch.randn(2, c, 16, 16)
    net = AMDF(c)
    out = net(x)
    assert out.shape == x.shape
print("✅ Arbitrary channels check passed")

# 3️⃣ 梯度流通 + 无 NaN
x   = torch.randn(2, 512, 32, 32, requires_grad=True)
net = AMDF(512)
out = net(x)
loss = out.mean()
loss.backward()
assert not torch.isnan(x.grad).any(), "Gradient NaN"
print("✅ Gradient check passed")

# 4️⃣ 权重和 = 4（分支级 SE 归一化验证）
with torch.no_grad():
    w = net.fc(net.gap(x))  # [B,4,1,1]
    w_sum = w.sum(dim=1)    # 每帧应 ≈ 1
    assert torch.allclose(w_sum, torch.ones_like(w_sum), atol=1e-3), "Weight not normalized"
print("✅ Branch-wise weight sum ≈ 1")

# 5️⃣ 感受野肉眼放大（可选，1 min）
small_in = torch.zeros(1, 512, 64, 64)
small_in[:, :, 30:34, 30:34] = 1.0   # 4×4 白块
out = net(small_in)
print("✅ Receptive field visual check (max outside box):", out[0, 0, 20:44, 20:44].max().item())