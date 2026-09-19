# Dual-Tower Dot Product 交互层修改文档

## 📅 修改日期: 2026-02-08

## 🎯 修改目的

在 Dual-Tower 模型中添加 Context 和 Query 之间的 Dot Product 交互，使历史信息能够真正参与预测。

---

## 📝 修改内容

### 1. 新增模块: `InteractionLayer`

**文件**: `dual_tower_model.py`

**位置**: 第 429-480 行

```python
class InteractionLayer(nn.Module):
    """交互层 - 计算 Context 和 Query 之间的兼容性"""
    def __init__(self, d_model: int, interaction_type: str = 'dot_product'):
        super().__init__()
        self.d_model = d_model
        self.interaction_type = interaction_type

        if interaction_type == 'dot_product':
            # 方式1: 简单 Dot Product
            pass
        elif interaction_type == 'bilinear':
            # 方式2: 双线性变换
            self.W = nn.Linear(d_model, d_model)
        elif interaction_type == 'concat':
            # 方式3: 拼接后 MLP
            self.proj = nn.Linear(d_model * 2, d_model)

    def forward(self, query_vec: torch.Tensor, context_vec: torch.Tensor) -> torch.Tensor:
        """
        输入:
            query_vec: [B, N, D] 查询向量
            context_vec: [B, D] 上下文向量

        输出:
            interaction: [B, N, 2D] 交互特征
        """
        # ... 实现细节
```

### 2. 修改 `DualTowerModel.__init__()`

**修改前**:
```python
def __init__(self, cfg: DualTowerConfig):
    # ...
    self.pred_head = PredictionHead(cfg.d_model, cfg.pred_len)
```

**修改后**:
```python
def __init__(self, cfg: DualTowerConfig, interaction_type: str = 'dot_product'):
    # ...
    # 交互层 (新添加)
    self.interaction_layer = InteractionLayer(cfg.d_model, interaction_type)

    # 预测头 (输入维度变为 2D)
    pred_input_dim = cfg.d_model * 2 if interaction_type != 'none' else cfg.d_model
    self.pred_head = PredictionHead(pred_input_dim, cfg.pred_len)
```

### 3. 修改 `DualTowerModel.forward()`

**修改前**:
```python
# 3. 预测
prediction = self.pred_head(query_vec)  # [B, N, 1]

return {
    'prediction': prediction,
    'context_vec': context_vec,
    'query_vec': query_vec
}
```

**修改后**:
```python
# 3. 交互层 (新添加)
interaction = self.interaction_layer(query_vec, context_vec)  # [B, N, 2D]

# 4. 预测
prediction = self.pred_head(interaction)  # [B, N, 1]

return {
    'prediction': prediction,
    'context_vec': context_vec,
    'query_vec': query_vec,
    'interaction': interaction,  # 新增返回
}
```

---

## 🔄 如何改回原版本 (不使用 Dot Product)

### 方法 1: 修改配置文件

在 `config_dual_tower.yml` 中添加:

```yaml
model:
  interaction_type: 'none'  # 添加此行
```

### 方法 2: 修改模型初始化

在 `train.py` 的 `create_model()` 函数中:

```python
def create_model(cfg: dict, device: torch.device) -> DualTowerModel:
    # ...
    return DualTowerModel(dual_cfg, interaction_type='none').to(device)  # 添加第二个参数
```

### 方法 3: 完整回滚

如果需要完全恢复到原版本，执行以下步骤:

1. **删除 InteractionLayer 类** (第 429-480 行)
2. **恢复 `DualTowerModel.__init__()`**:
```python
def __init__(self, cfg: DualTowerConfig):
    # ...
    self.pred_head = PredictionHead(cfg.d_model, cfg.pred_len)
```
3. **恢复 `DualTowerModel.forward()`**:
```python
# 3. 预测
prediction = self.pred_head(query_vec)

return {
    'prediction': prediction,
    'context_vec': context_vec,
    'query_vec': query_vec
}
```

---

## 📊 交互类型说明

| 类型 | 公式 | 优点 | 缺点 |
|------|------|------|------|
| `dot_product` | `Q ⊙ C` | 简单高效 | 可能过于简单 |
| `bilinear` | `Q * W(C)` | 可学习交互 | 参数增加 |
| `concat` | `[Q, C] → MLP` | 灵活性高 | 复杂度增加 |
| `none` | 直接用 Q | 最简单 | Context 不参与预测 |

**推荐**: `dot_product` (平衡效果和复杂度)

---

## 🧪 实验建议

1. **Baseline**: 先用 `none` 跑通
2. **添加交互**: 用 `dot_product` 对比效果
3. **对比实验**: 尝试不同交互类型

---

## ⚠️ 注意事项

1. **输出维度变化**: 交互后 `prediction` 输入维度变为 `2D`
2. **返回字典变化**: 新增 `interaction` 字段
3. **兼容性**: 旧版 `train.py` 需要更新返回值的获取方式

---

## 📁 相关文件

- `dual_tower_model.py`: 模型定义
- `train.py`: 训练脚本
- `config_dual_tower.yml`: 配置文件

---

## 🔗 参考

- GeoCLIP: Image-Location 对比学习
- Dual-Tower: 双塔架构
- Dot Product: 兼容性度量
