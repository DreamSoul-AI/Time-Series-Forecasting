"""数值验证：FORMULATION.md 第九节（二）（三）（四）和第十节（三）（四）的几种写法互相等价。

做什么
    用随机张量（双精度）比较同一个计算的几种写法：
    (a) 逐 token 的写法，照抄代码的计算顺序：先算 N x L 的分数，做带掩码的标准化，
        再乘 L x L 的序列混合矩阵，对 context 位置求和，过 W_O，加残差，乘 query 掩码；
    (b) 第九节（三）的矩阵写法：先算只依赖 context 的 K 和 V~，再乘 Q；
    (c) 第九节（四）的收缩式：把只依赖 context 的量压成 D x D 的 Sigma、P 和 D 维的 r0；
    (d) 第十节（三）的标量式：读出写成 pi、a_0 两个量。
    它们应当在浮点误差内相等。另外检查三件事：
    有效 context 数为 0 或 1 时（代码里的 clamp(min=1)）各写法仍然相等；
    对 query 向量的缩放近似不变；读出有界。

对应的代码（只读过，没有 import）
    casas/dual_tower_model.py  _masked_score_zscore                 (329-354)
    casas/dual_tower_model.py  MidLayerRetrievalInjection.forward   (1512-1521)
    casas/dual_tower_model.py  _metadata_attention_temporal_weight  (2802-2832)
    casas/dual_tower_model.py  MAHV 读出分支                         (3107-3110)

怎么跑
    python scripts/check_linear_form.py
    只用标准库，不需要 PyTorch，几秒钟跑完。

这个脚本验证的是"公式之间等价"，不是"代码等于公式"。后者要在服务器上用真实模块
和固定 batch 来比，见 STATUS.md 第六节（二）J 行，还没有做。
"""
import math
import random

random.seed(0)
N, L, D = 5, 9, 4          # query 数、context 长度、隐藏维度（小尺寸，够验证代数）
EPS = 1e-5                 # 与 nn.LayerNorm 的 eps 相同
LAM = 0.7                  # 检索权重的缩放 lambda（配置里是 1.0，这里取别的值更能查错）


def rnd(*shape):
    if len(shape) == 1:
        return [random.gauss(0, 1) for _ in range(shape[0])]
    return [rnd(*shape[1:]) for _ in range(shape[0])]


def matvec(mat, vec):
    return [sum(a * b for a, b in zip(row, vec)) for row in mat]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def max_abs_diff(x, y):
    return max(abs(a - b) for ra, rb in zip(x, y) for a, b in zip(ra, rb))


# ---------------------------------------------------------------- 随机输入
MASK = [0, 0, 0, 1, 1, 1, 1, 1, 1]                 # context 左侧补齐：前 3 个位置无效
query_state = rnd(N, D)                            # 查询状态，每行一个 query
H_FULL = rnd(L, D)                                 # context_hidden（乘掩码之前）
KEY_FULL = rnd(L, D)                               # 读出用的元数据 key（乘掩码之前）
WQ, WK = rnd(D, D), rnd(D, D)
bQ, bK = rnd(D), rnd(D)                            # 读出的投影有偏置；注入没有
gamma = [1 + 0.2 * random.gauss(0, 1) for _ in range(L)]
beta = [0.1 * random.gauss(0, 1) for _ in range(L)]
A = [[0.1 * random.gauss(0, 1) for _ in range(L)] for _ in range(L)]
b_mix = [0.1 * random.gauss(0, 1) for _ in range(L)]   # 读出的 metadata_hyper_linear 有偏置
w_p, b_p = rnd(D), 0.3
WO = rnd(D, D)                                     # 注入的输出投影 out_proj，无偏置
QMASK = [1, 1, 1, 1, 0]                            # query 右侧补齐：最后 1 个槽位无效


def masked_rows(rows, mask):
    return [[x * mask[l] for x in row] for l, row in enumerate(rows)]


def project_queries(states, use_bias):
    return [[a + (b if use_bias else 0.0) for a, b in zip(matvec(WQ, s), bQ)] for s in states]


def project_keys(keys, use_bias):
    return [[a + (b if use_bias else 0.0) for a, b in zip(matvec(WK, k), bK)] for k in keys]


# ---------------------------------------------------------------- (a) 逐 token 的写法
def zscore(q_row, k, mask):
    """_masked_score_zscore：一个 query 对全部 context 位置的标准化分数。"""
    count = max(sum(mask), 1)
    s = [dot(q_row, k[l]) / math.sqrt(D) for l in range(L)]
    mean = sum(s[l] * mask[l] for l in range(L)) / count
    centered = [(s[l] - mean) * mask[l] for l in range(L)]
    var = sum(x * x for x in centered) / count
    return [(centered[l] / math.sqrt(var + EPS) * gamma[l] + beta[l]) if mask[l] else 0.0
            for l in range(L)]


def token_form(q, k, H, mask, use_mix_bias):
    out = []
    for n in range(len(q)):
        zeta = zscore(q[n], k, mask)
        w = [LAM * (sum(A[lp][l] * zeta[l] for l in range(L)) + (b_mix[lp] if use_mix_bias else 0.0))
             for lp in range(L)]
        out.append([sum(w[lp] * H[lp][d] for lp in range(L)) for d in range(D)])
    return out


# ---------------------------------------------------------------- (c) 收缩式
def context_summary(k, H, mask):
    """只依赖 context 的量：k~、Sigma、A^T H。"""
    count = max(sum(mask), 1)
    k_bar = [sum(k[l][d] * mask[l] for l in range(L)) / count for d in range(D)]
    k_tilde = [[mask[l] * (k[l][d] - k_bar[d]) / math.sqrt(D) for d in range(D)] for l in range(L)]
    sigma = [[sum(k_tilde[l][a] * k_tilde[l][b] for l in range(L)) / count for b in range(D)]
             for a in range(D)]
    At_H = [[sum(A[lp][l] * H[lp][d] for lp in range(L)) for d in range(D)] for l in range(L)]
    return k_tilde, sigma, At_H


def collapsed_form(q, k, H, mask, use_mix_bias):
    k_tilde, sigma, At_H = context_summary(k, H, mask)
    P = [[sum(gamma[l] * At_H[l][a] * k_tilde[l][b] for l in range(L)) for b in range(D)]
         for a in range(D)]                                                # H^T A diag(gamma) K~
    r0 = [sum(mask[l] * beta[l] * At_H[l][d] for l in range(L)) for d in range(D)]
    c_bias = [sum(b_mix[l] * H[l][d] for l in range(L)) if use_mix_bias else 0.0 for d in range(D)]
    out = []
    for n in range(len(q)):
        norm = math.sqrt(dot(q[n], matvec(sigma, q[n])) + EPS)
        pq = matvec(P, q[n])
        out.append([LAM * (pq[d] / norm + r0[d] + c_bias[d]) for d in range(D)])
    return out


# ---------------------------------------------------------------- 注入的完整输出
def finish_injection(states, retrieved):
    """out = m^q * (q + W_O retrieved)"""
    return [[QMASK[n] * (states[n][d] + dot(WO[d], retrieved[n])) for d in range(D)]
            for n in range(len(states))]


def injection_matrix_form(states, H, mask):
    """第九节（三）：K = H W_K^T，V~ = lambda A^T H，S = (Q W_Q^T) K^T / sqrt(D)，R = Z V~。"""
    K = [matvec(WK, H[l]) for l in range(L)]
    V = [[LAM * sum(A[lp][l] * H[lp][d] for lp in range(L)) for d in range(D)] for l in range(L)]
    QW = [matvec(WQ, s) for s in states]
    Z = [zscore(QW[n], K, mask) for n in range(len(states))]
    R = [[sum(Z[n][l] * V[l][d] for l in range(L)) for d in range(D)] for n in range(len(states))]
    return finish_injection(states, R)


worst = 0.0


def report(label, err):
    global worst
    worst = max(worst, err)
    print(f"{label:<44s} 最大绝对误差 = {err:.3e}")


# 1. 注入：key 是 context_hidden，投影无偏置，序列混合无偏置
H = masked_rows(H_FULL, MASK)
q_inj = project_queries(query_state, use_bias=False)
k_inj = project_keys(H, use_bias=False)
ref_inj = token_form(q_inj, k_inj, H, MASK, use_mix_bias=False)
col_inj = collapsed_form(q_inj, k_inj, H, MASK, use_mix_bias=False)
report("注入 检索向量：逐 token 写法 vs 收缩式", max_abs_diff(ref_inj, col_inj))

# 2. 注入的完整输出：含 W_O、残差、query 掩码（第九节（二）、（三）、（四）的方框式）
out_token = finish_injection(query_state, ref_inj)
out_boxed = finish_injection(query_state, col_inj)
out_matrix = injection_matrix_form(query_state, H, MASK)
report("注入 完整输出：逐 token 写法 vs 方框式", max_abs_diff(out_token, out_boxed))
report("注入 完整输出：逐 token 写法 vs 矩阵写法", max_abs_diff(out_token, out_matrix))
assert all(x == 0.0 for x in out_token[-1]), "query 补齐槽位的输出应为 0"

# 3. 读出：key 是元数据，投影有偏置，序列混合有偏置，最后投影成标量
meta_key = masked_rows(KEY_FULL, MASK)
q_out = project_queries(query_state, use_bias=True)
k_out = project_keys(meta_key, use_bias=True)
ref_out = token_form(q_out, k_out, H, MASK, use_mix_bias=True)
col_out = collapsed_form(q_out, k_out, H, MASK, use_mix_bias=True)
report("读出 检索向量：逐 token 写法 vs 收缩式", max_abs_diff(ref_out, col_out))
y_ref = [dot(w_p, r) + b_p for r in ref_out]
y_col = [dot(w_p, r) + b_p for r in col_out]
report("读出 标量输出：逐 token 写法 vs 收缩式", max(abs(a - b) for a, b in zip(y_ref, y_col)))

# 4. 读出的标量式（第十节（三））：y = lambda [ pi^T q~ / sqrt(q~^T Sigma q~ + eps) + a_0 ] + b_p
k_tilde, sigma_r, _ = context_summary(k_out, H, MASK)
u_H = [dot(H[l], w_p) for l in range(L)]                                   # H w_p
At_u = [sum(A[lp][l] * u_H[lp] for lp in range(L)) for l in range(L)]       # A^T u_H
pi = [sum(k_tilde[l][d] * gamma[l] * At_u[l] for l in range(L)) for d in range(D)]
a0 = sum(MASK[l] * beta[l] * At_u[l] for l in range(L)) + dot(b_mix, u_H)
y_scalar = [LAM * (dot(pi, q) / math.sqrt(dot(q, matvec(sigma_r, q)) + EPS) + a0) + b_p for q in q_out]
report("读出 标量输出：逐 token 写法 vs pi、a_0 式", max(abs(a - b) for a, b in zip(y_ref, y_scalar)))

# 5. 有效 context 数为 0 和 1（代码里的 count.clamp(min=1)）
for label, mask in (("0", [0] * L), ("1", [0] * (L - 1) + [1])):
    H_m = masked_rows(H_FULL, mask)
    k_m = project_keys(H_m, use_bias=False)
    a = finish_injection(query_state, token_form(q_inj, k_m, H_m, mask, False))
    b = finish_injection(query_state, collapsed_form(q_inj, k_m, H_m, mask, False))
    c = injection_matrix_form(query_state, H_m, mask)
    report(f"注入 有效 context 数为 {label}：三种写法", max(max_abs_diff(a, b), max_abs_diff(a, c)))
    key_m = project_keys(masked_rows(KEY_FULL, mask), use_bias=True)
    a = token_form(q_out, key_m, H_m, mask, True)
    b = collapsed_form(q_out, key_m, H_m, mask, True)
    report(f"读出 有效 context 数为 {label}：两种写法", max_abs_diff(a, b))

# 6. 推论：把投影后的 query 向量放大 1000 倍，检索到的向量几乎不变（只差 eps 的影响）
q_big = [[1000.0 * x for x in row] for row in q_inj]
drift = max_abs_diff(ref_inj, token_form(q_big, k_inj, H, MASK, False))
print(f"推论 query 向量放大 1000 倍后检索向量的最大变化 = {drift:.3e}")

# 7. 推论：读出的标量有界。把 query 向量在很大范围内随机取，输出不超过由 context 决定的上界
#    |pi^T q / sqrt(q^T Sigma q)| <= sqrt(count) * || diag(gamma) A^T u_H 在有效位置上的部分 ||
count = sum(MASK)
bound = math.sqrt(count) * math.sqrt(sum((MASK[l] * gamma[l] * At_u[l]) ** 2 for l in range(L)))
largest = 0.0
for _ in range(2000):
    scale = 10 ** random.uniform(-3, 6)
    q_rand = [[scale * random.gauss(0, 1) for _ in range(D)] for _ in range(N)]
    y = [dot(w_p, r) + b_p for r in token_form(q_rand, k_out, H, MASK, True)]
    largest = max(largest, max(abs((v - b_p) / LAM - a0) for v in y))
print(f"推论 读出的可变部分最大值 = {largest:.4f}，理论上界 = {bound:.4f}")

assert worst < 1e-9, "几种写法不相等"
assert drift < 1e-3, "对 query 向量的缩放不是近似不变"
assert largest <= bound + 1e-9, "读出超出了理论上界"
print(f"全部通过；各项等价检查的最大绝对误差 = {worst:.3e}")
