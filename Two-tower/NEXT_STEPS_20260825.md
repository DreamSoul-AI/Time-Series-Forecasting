# 算法层面的差距与待做实验（2026-08-25）

当前最好 baseline：**E3a**，val pooled 0.6498 / macro 0.5886，test 0.6883 / 0.6048，best epoch 6，单 seed。显著性带宽 0.0074（MAHV 三 seed 标准差），差距小于它记「平」。后面每个实验都以这四个数为对照。

已经做到、不用再动的：两塔都是 TimeMixer；交互已在中间层；交互不用 softmax。

差距只有三条，全部是算法层面的。

---

## 差距一：输出头还在 Context 塔

导师原话：「我感觉你该走 query 那边，因为你 query 才出结果呀，你为什么从 context 那边出结果呢？」

**现在的算法**

$\hat y_j=\mathrm{denorm}(P\sum_\ell W_{j\ell}h_\ell)$

输出向量是 context 隐状态 $h_\ell$ 的加权和，落在 context 表示空间；$P$ 就是 Context 塔 TimeMixer 自己的 `projection_layer`；denorm 也用 context 窗口的统计量。**Query 塔的 $q_j$ 只用来生成权重 $W_j$，从不加性地进入输出。**

**目标算法**

$\hat y_j=\mathrm{denorm}(w^\top\mathrm{LN}(\mathrm{FFN}(q_j)))$

$q_j$ 取 Query 塔末层（已含中层注入的内容），denorm 仍沿用 context 侧统计量——目标值处在「per-device z-score 叠 TimeMixer 窗口实例归一化」的空间里，这一层不能丢。

**为什么这条重要**：现在 $q_j$ 想影响预测，必须先被压成一个 2149 维的权重向量再去加权 context，中间是个很窄的瓶颈。中层注入进来的内容大部分可能就死在这里——这能解释 E3a 为什么只赚到 0.0146。这是个可直接检验的猜想。

**难度：低。** 加一个头 + 一个开关，不动两塔结构，不动交互。

**判读**：赢出 0.0074 → 瓶颈猜想成立，主线换成 query 出头；平 → 瓶颈不是问题；掉分 → context 侧的加权聚合本身携带了必要信息，如实记录。

---

## 差距二：交互是单向的

导师原话：「一定要保证两个 Tower 是 Time Mixer，然后中间层互相转……不要只是那个 query 影响那个 context，context 不影响 query。」

**现在的算法**（context 先跑完，query 再单向读它）

```
H = ContextTower(x)                          ← 跑到底，出最终层
for k = 1..2:
    q' = QueryBlock_k(q)
    q  = q' + Inject(q', H)                  ← H 固定不变，两层共享
```

**目标算法**（两塔逐层交错，互相注入）

```
c, q = embed(context), embed(query)
for k = 1..2:
    c' = ContextBlock_k(c)
    q' = QueryBlock_k(q)
    c  = c' + Inject_q2c(c', q')             ← 新增方向
    q  = q' + Inject_c2q(q', c')             ← 现有方向，但改读同层而非最终层
```

**三处具体改动**

1. **Context 塔不能再一次跑完。** 现在是 `for i in range(e_layers): enc_out_list = pdm_blocks[i](enc_out_list)` 之后才 `_recover_fine_grained_hidden`。要拆成每过一个 PDM 块就取出细粒度隐状态、交换、再送回去。
2. **要新增 query→context 方向的注入模块。** 算法与现有方向对称：打分 $s_{\ell j}=\langle W_Q c_\ell,\ W_K q_j\rangle/\sqrt{D}$，沿 query 维做 masked z-score，再聚合 $q_j$。注意这个方向的掩码是 query padding，不是 context padding。
3. **注入回 context 需要形状逆映射。** context 的 `enc_out_list` 是多尺度列表，且 `channel_independence=True` 时 batch 被 reshape 成 $B\times N$。现有 `_recover_fine_grained_hidden` 只做正向，写回需要它的逆操作。**这是本条最主要的工程风险点。**

**关于导师说的「这个是共享的」**：在 N×L 形式下确实可以共享打分表，一个方向用 $S$、另一个用 $S^\top$，只需一套 $W_Q,W_K$。这是最省的做法，也最贴近他的说法，建议先这么做。

**难度：中偏高。** 好消息是 per-block 循环和 `_recover_fine_grained_hidden` 都已存在；难点是逆映射和交错前向的重构。

**开训前必过**：关闭双向时输出与 E3a 逐位相同；扰动 **context** padding 后有效位输出不变（新增项，因为 context 现在会吃 query）；配置落盘自证 `bidirectional=true`。

**判读**：对 E3a 带宽 0.0074。因为关闭双向能逐位复现 E3a，掉分只能归给「双向」这一个因素。

**要记录的性质变化**：context 塔被 query 改变后，「context 编码一次、任意 query 复用」的双塔性质就没了。本任务每个样本本来是一对 context 加 query，训练评估不受影响；若以后要做一次编码多次查询的部署，这条要重新考虑。

---

## 差距三：设备表征是 id 查表，换设备就没有

导师原话：「你 train 只 train 5 个 device，测在另外一个 device 上面，你原来就测不了啊，因为你那个 device embedding size 是固定的呀……重点是它能泛化。效果不需要有 improvement。」

**现在的算法**

$E(d)=\mathrm{EmbeddingTable}[d]$，一张 16×64 的可学习查找表。没见过的设备没有对应行，无法出数。

**目标算法**

$E(d)=W\cdot\mathrm{TextEncoder}(\mathrm{desc}_d)$，句向量编码器冻结，只训练投影 $W$。没见过的设备只要有文本描述就能得到向量。

**协议（这条比模型改动更关键）**

按设备切分：15 个 LS 里训练 11 个、留 4 个作 held-out，切分事先登记在 `EXPERIMENT_LOG.md`，禁止事后挑好看的。对照组是同一切分下那 4 行 id embedding 从未更新过的版本——这是「没见过就废了」的下界。判据是 held-out 设备上文本版明显好于随机 id 即算过关；全体 nRMSE 相对 MAHV 掉一点可以接受，因为目标不是刷分。

**难度：中。** 不动两塔结构、不动交互，但要改数据切分与评估口径。

**已知限制**：当前设备清单去掉编号后，18 个里有 14 个文本完全相同（bedroom 6 个、living room 5 个、kitchen 3 个，余弦相似度精确等于 1），因为 function 全是 light、function_detail 全是 unknown。所以短文本大概只能区分到房间级，分不清同房间的多盏灯。按新判据这仍然有意义——导师说的「两个都是灯的话至少输出应落在灯这一类」正是这个层级。若连房间级都区分不出来，本轮文本路线到此为止，转去补元数据。

**一个前置**：先修 `tests/test_semantic_device_embedding.py` 那 2 项失败（`parents[2]` 在 serverC 上解析成 `/root`）。它不影响任何已报告数字，但语义 embedding 这条代码路径目前没有测试覆盖。这也对应导师说的「把 bug 修一下」。

---

## 排序

| 顺位 | 差距 | 重要性 | 难度 | 成本 |
| --- | --- | --- | --- | --- |
| 1 | 输出头改到 query 塔 | 高 | **低** | 1 run |
| 2 | 交互改双向 | **最高** | 中偏高 | 1 run + 重构 |
| 3 | 文本设备 embedding | 高 | 中 | 1 run + 改切分 |

建议这么排：

**先做输出头**，因为它最便宜、且直接检验「E3a 的增益被权重瓶颈挤掉了」这个猜想。一个 run 就能知道，跑的同时可以并行写双向的代码。

**双向是导师最强调的一条**（他反复确认「听懂我意思没有」），所以是主线，但它需要重构交错前向，先动代码、别急着开 run。

**文本 embedding 是独立一条线**，不碰两塔结构，有空闲 GPU 就可以和双向的开发并行推进。

三条都不依赖彼此，所以谁先出结果都不影响另外两条的归因。

---

## 明确不做

- 把交互实现改写成 D×D。等价性已经证明过（误差 4.4e-16），要跟导师对齐表述、写进论文，有这个证明就够了；换实现只影响显存和算力，不改数字，不是当前瓶颈。
- 替换那个 L×L 矩阵。E2 测过它值 0.027，但不是导师的要求，等上面三条出结果再说。
- E3a 的 +27% 参数。不是导师提的目标，他也明确说等容量对照不必做。
- 更高级的线性注意力变体、跨房间泛化、VLM 加布局图、把设备长描述拼到序列最前面。都排在上面三条之后。
