"""F0：验证 MAHV 融合头与 cross linear attention 的代数等价性。

导师 8/21 会议判断「你们本质是 linear attention 的变种」。本脚本用数值验证给出
精确结论：当前 MAHV（masked z-score + LayerNorm(L) 仿射 + L×L 混合 A）**可以**
在不物化 N×L 打分表的前提下改写成 D×D 形式，等价是精确的（非近似、无需消融）。

对照三种写法：
  ref     当前实现：scores[N,L] -> masked zscore -> Linear(L,L) -> einsum with H
  linear  等价改写：只用 D×D / D 统计量，从不物化 N×L
  naive   纯线性注意力：(Q K^T) V == Q (K^T V)，去掉 zscore 与 A

关键推导（省略 batch 维；M 为有效位掩码，count=sum(M)）：
  s_j     = q_j K^T / sqrt(D)
  mu_j    = <q_j, sum_l M_l k_l> / (sqrt(D) * count)
  var_j   = q_j^T [sum_l M_l k_l k_l^T] q_j / (D * count) - mu_j^2
  zz_jl   = M_l * (gamma_l * (s_jl - mu_j) * rsqrt(var_j + eps) + beta_l)
  W_jl    = lam * (sum_l' A_[l,l'] zz_jl' + b_l)
  r_j     = sum_l W_jl h_l

把 A 吸收进 value 侧（htil = A^T H，c = sum_l b_l h_l）后：
  r_j / lam = rsqrt(var_j+eps) * (q_j^T T1 / sqrt(D) - mu_j * t2) + t3 + c
其中
  T1 = sum_l M_l gamma_l k_l htil_l^T   [D,D]
  t2 = sum_l M_l gamma_l htil_l         [D]
  t3 = sum_l M_l beta_l  htil_l         [D]
全部与 N 无关 —— 这正是 linear attention 的结构。

注意 htil = A^T H 本身仍是 O(L^2 D)。改写消除的是打分表的 N*L，不是 A 的 L^2。
要真正拿到线性复杂度，必须替换掉 A（见 NEXT_EXPERIMENT_PLAN_20260824.md 的 F1）。
"""

from __future__ import annotations

import torch


def masked_zscore_ref(
    scores: torch.Tensor,
    mask_valid: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """复刻 dual_tower_model._masked_score_zscore（含 LayerNorm 仿射与 padding 清零）。"""
    valid = mask_valid.to(scores.dtype).unsqueeze(1)          # [B,1,L]
    count = valid.sum(dim=-1, keepdim=True).clamp(min=1.0)
    mean = (scores * valid).sum(dim=-1, keepdim=True) / count
    centered = (scores - mean) * valid
    variance = centered.square().sum(dim=-1, keepdim=True) / count
    normalized = centered * torch.rsqrt(variance + eps)
    normalized = normalized * gamma + beta
    return normalized.masked_fill(~mask_valid.unsqueeze(1), 0.0)


def mahv_reference(q, k, h, mask_valid, gamma, beta, A, b, lam, eps):
    """当前实现的算法：物化 [B,N,L] 打分表。"""
    d = q.size(-1)
    scores = torch.einsum('bnd,bld->bnl', q, k) / (d ** 0.5)
    zz = masked_zscore_ref(scores, mask_valid, gamma, beta, eps)
    weight = lam * (torch.einsum('bnl,ml->bnm', zz, A) + b)
    return torch.einsum('bnl,bld->bnd', weight, h)


def mahv_linear_form(q, k, h, mask_valid, gamma, beta, A, b, lam, eps):
    """等价改写：只用 D×D / D 统计量，从不物化 [B,N,L]。"""
    d = q.size(-1)
    m = mask_valid.to(q.dtype)                                 # [B,L]

    # A 吸收进 value 侧：htil = A^T H；bias 吸收成常向量 c
    htil = torch.einsum('ml,bmd->bld', A, h)                    # [B,L,D]
    c = torch.einsum('m,bmd->bd', b, h)                         # [B,D]

    mk = m.unsqueeze(-1) * k                                    # [B,L,D]
    count = m.sum(dim=-1).clamp(min=1.0)                        # [B]

    # z-score 所需的一阶 / 二阶统计量
    s_k = mk.sum(dim=1)                                         # [B,D]
    s_kk = torch.einsum('bld,ble->bde', mk, k)                  # [B,D,D]

    mg = (m * gamma).unsqueeze(-1)                              # [B,L,1]
    mb = (m * beta).unsqueeze(-1)
    T1 = torch.einsum('bld,ble->bde', mg * k, htil)             # [B,D,D]
    t2 = (mg * htil).sum(dim=1)                                 # [B,D]
    t3 = (mb * htil).sum(dim=1)                                 # [B,D]

    mu = torch.einsum('bnd,bd->bn', q, s_k) / (d ** 0.5 * count.unsqueeze(-1))
    e2 = torch.einsum('bnd,bde,bne->bn', q, s_kk, q) / (d * count.unsqueeze(-1))
    inv_sigma = torch.rsqrt((e2 - mu.square()) + eps)           # [B,N]

    term = torch.einsum('bnd,bde->bne', q, T1) / (d ** 0.5)     # [B,N,D]
    term = term - mu.unsqueeze(-1) * t2.unsqueeze(1)
    out = inv_sigma.unsqueeze(-1) * term + t3.unsqueeze(1) + c.unsqueeze(1)
    return lam * out


def pure_linear_attention(q, k, h):
    """纯线性注意力：左结合 vs 右结合，验证结合律。"""
    d = q.size(-1)
    left = torch.einsum('bnd,bld->bnl', q, k) / (d ** 0.5)
    left = torch.einsum('bnl,bld->bnd', left, h)
    kv = torch.einsum('bld,ble->bde', k, h)
    right = torch.einsum('bnd,bde->bne', q, kv) / (d ** 0.5)
    return left, right


def main() -> None:
    torch.manual_seed(0)
    torch.set_printoptions(precision=8)
    B, N, L, D = 2, 7, 23, 8
    eps = 1e-5
    lam = 0.3

    q = torch.randn(B, N, D, dtype=torch.float64)
    k = torch.randn(B, L, D, dtype=torch.float64)
    h = torch.randn(B, L, D, dtype=torch.float64)
    gamma = torch.randn(L, dtype=torch.float64) * 0.2 + 1.0
    beta = torch.randn(L, dtype=torch.float64) * 0.1
    A = torch.randn(L, L, dtype=torch.float64) * 0.1
    b = torch.randn(L, dtype=torch.float64) * 0.1

    mask_valid = torch.ones(B, L, dtype=torch.bool)
    mask_valid[0, 15:] = False        # 模拟 80% padding 之外的变长情形
    mask_valid[1, 9:] = False
    h = h * mask_valid.unsqueeze(-1)  # context 塔对 padding 位清零

    print('=' * 70)
    print('检查 1：结合律（无 softmax 时 (QK^T)V == Q(K^T V)）')
    left, right = pure_linear_attention(q, k, h)
    print(f'  最大绝对误差 = {(left - right).abs().max().item():.3e}')
    print(f'  allclose     = {torch.allclose(left, right, atol=1e-10)}')

    print()
    print('检查 2：当前 MAHV（zscore + LN 仿射 + L×L 的 A）能否写成 D×D 形式')
    ref = mahv_reference(q, k, h, mask_valid, gamma, beta, A, b, lam, eps)
    lin = mahv_linear_form(q, k, h, mask_valid, gamma, beta, A, b, lam, eps)
    err = (ref - lin).abs().max().item()
    print(f'  参考实现输出范数 = {ref.norm().item():.6f}')
    print(f'  最大绝对误差     = {err:.3e}')
    print(f'  allclose         = {torch.allclose(ref, lin, atol=1e-9)}')

    print()
    print('检查 3：softmax 会破坏结合律（对照，说明 CA 为何不能这样改写）')
    scores = torch.einsum('bnd,bld->bnl', q, k) / (D ** 0.5)
    scores = scores.masked_fill(~mask_valid.unsqueeze(1), float('-inf'))
    attn = torch.softmax(scores, dim=-1)
    sm_left = torch.einsum('bnl,bld->bnd', attn, h)
    kv = torch.einsum('bld,ble->bde', k, h)
    sm_right = torch.einsum('bnd,bde->bne', q, kv) / (D ** 0.5)
    print(f'  softmax 左结合 vs D×D 右结合，最大差 = '
          f'{(sm_left - sm_right).abs().max().item():.3e}  （应远大于 0）')

    print()
    print('=' * 70)
    print('结论：')
    print('  · 当前 MAHV 与 cross linear attention 精确等价，非近似。')
    print('    Q = 提问投影，K = 元信息投影，V = A^T H（A 吸收进 value 侧）。')
    print('  · masked z-score 不阻碍改写：均值需 sum(M·k)，方差需 sum(M·k k^T)，')
    print('    都是与 N 无关的 D 维 / D×D 统计量。')
    print('  · softmax 才是真正阻碍改写的那一步 —— 这解释了 CA 与 MAHV 的分野。')
    print('  · 改写消除打分表的 N×L，但 A 自身仍是 O(L^2 D)；要拿到线性复杂度')
    print('    必须替换 A（低秩 / 时间衰减核 / 深度卷积），这是 F1 的设计决定。')


if __name__ == '__main__':
    main()
