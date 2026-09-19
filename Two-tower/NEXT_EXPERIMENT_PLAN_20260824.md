# 下一步计划（2026-08-24，F0 验证后修订）

> 来源：8/21 与导师的会议。本文只写「接下来改什么」，已完成的消融不重复。
>
> 协议不变：HH101 M2M，context 6h（≤2149）→ query 30min（≤548），per-device z-score，MSE，Adam lr=8e-6，≤20 epochs，早停耐心 10，seed=2。新实验只改本文列出的因素。

记号：B 批大小，L≤2149 历史条数，N≤548 提问数，D=64 隐藏维，M 有效位掩码。

---

## 0. 一句话

导师说「你们本质上是 linear attention 的变种」——**这句判断是对的，而且比会上以为的更强：等价是精确的，不是近似**。已用数值验证（`src/f0_linear_attention_equivalence.py`，误差 4.4e-16，float64 机器精度）。所以 reformulate 不需要牺牲任何精度，是纯改写。真正需要做实验的是另一件事：把 L×L 的 A 换掉。

---

## 1. F0 已完成：等价性验证

### 1.1 结论

当前 MAHV 融合头可以在**完全不物化 N×L 打分表**的前提下改写成 cross linear attention，输出逐位相同：

| 检查 | 结果 |
| --- | --- |
| 无 softmax 时结合律成立 | 最大误差 3.6e-15 |
| 当前 MAHV（含 z-score、LayerNorm 仿射、L×L 的 A）改写成 D×D 形式 | 最大误差 4.4e-16 |
| softmax 版（CA）同样改写 | 差 11.45，**不成立** |

映射关系：$Q$ 是提问投影，$K$ 是元信息投影，$V$ 是 $A^\top H$。

### 1.2 为什么 z-score 不妨碍改写

会上我以为 z-score 沿 L 做标准化会打断结合律，这个判断错了。展开看，它需要的两个统计量都与 N 无关：

均值 $\mu_j=\langle q_j,\ \sum_\ell M_\ell k_\ell\rangle/(\sqrt{D}\cdot\mathrm{count})$，只需要一个 D 维向量。

二阶矩 $\mathbb{E}_\ell[s_{j\ell}^2]=q_j^\top(\sum_\ell M_\ell k_\ell k_\ell^\top)q_j/(D\cdot\mathrm{count})$，只需要一个 D×D 矩阵。

方差就是二阶矩减去均值平方。LayerNorm 的逐位置仿射 $\gamma_\ell,\beta_\ell$ 也一样可以吸收，因为它们是固定的每位置标量，并进 $\sum_\ell M_\ell\gamma_\ell k_\ell\tilde h_\ell^\top$ 仍是 D×D。

### 1.3 A 去哪了：它其实是 value 侧的东西

这是改写过程中最有价值的发现。$A$ 原本写在权重那一侧，但

$\sum_\ell W_{j\ell}h_\ell=\lambda\sum_{\ell'}z_{j\ell'}\big(\sum_\ell A_{\ell\ell'}h_\ell\big)$

括号里那项与 $j$ 无关，可以先算好。也就是说 **$A$ 不是注意力机制的一部分，它是在检索之前把内容沿事件位置混一遍**，等价于 $V=A^\top H$。

这件事直接改变了对 A 的解释和处置方式。它不是什么「序列维再混合的新原语」，就是一个作用在 value 上的、绑定绝对事件位置的线性混合器——本质上是一个（全连接的、很贵的）时间平滑算子。既然如此，$2149\times 2149$ 的全连接形式几乎肯定是浪费：4.6M 参数、$O(L^2D)$ 计算，而且权重绑定「第 $\ell$ 条事件」这个位置，在 80% 是 padding、窗口长度可变的数据上没有稳定含义（这和我们当初拒绝把 context 的位置混合矩阵搬进 Query 塔是同一条理由）。

### 1.4 softmax 才是真正的分界线

检查 3 说明：softmax 一旦加上，$(QK^\top)V$ 就不能改写成 $Q(K^\top V)$。所以 MAHV 与 CA 的分界不是「谁的 Key 更好」，而是**一边留在线性注意力这一族里、一边跳到 full attention**。这条正好和 E2 的归因对上——softmax 是最大单一损失（0.048）。导师说的「full attention 吃数据、数值不稳、收敛慢，linear attention 在小数据上更容易收敛」现在有了我们自己的实验支撑，不是借来的说法。

---

## 2. 需要更正的三处

会议记录（含那份 GPT 总结）里有三处与代码不符，照着做会走偏：

**其一，「你们的方法实际上先把 sequence 维度消掉，得到 D×D 矩阵」。** 数学上对，实现上不对。当前代码是 `einsum('bnd,bld->bnl')`，**确实物化了 N×L 的打分表**，D×D 是等价形式，不是现状。F1 要做的就是把实现换成 D×D 那一侧。

**其二，「你们把 query 当做 Q，实际上它是 linear attention 里的 V」。** 不需要换标签。精确映射就是 $Q$ = 提问、$K$ = 元信息、$V=A^\top H$，与我们现在的命名一致。这点无需在论文里做任何重新对应。

**其三，「E3A 还是 MLP 进去的」。** E3a 的 Query 塔已经是 TimeMixer（E1 骨干）。它缺的是：交互单向、交互仍走 N×L、输出仍从 context 侧出（见下节）。

**其四（会上我答错了的一条）**：导师问「你们该从 query tower 那边出结果吧，为什么从 context 那边出？」，当时答的是已经从 query 出。核对代码后是**从 context 出**。

---

## 2.1 新发现：输出头属于 Context 塔

`dual_tower_model.py` 的 MAHV 解码路径是三行：

```
decoded_hidden = einsum('bld,bnl->bnd', context_hidden, temporal_weight)
prediction     = self.context_tower.scale0_projection(decoded_hidden)
return           self.context_tower.denormalize_prediction(prediction)
```

三处都在 context 侧：输出向量 $r_j=\sum_\ell W_{j\ell}h_\ell$ 是 context 隐状态的加权和，落在 context 表示空间；`scale0_projection` 就是 Context 塔 TimeMixer 自己的 `projection_layer`；反标准化也用 context 窗口的统计量。

**Query 塔的表示从不加性地进入输出**，它唯一的作用是生成那一行权重 $W_j$。所以现在的结构其实是「context 自解码，由 query 遥控」，不是双塔各自出头。导师的直觉对了。

这条还顺带解释了 E3a 为什么只赚到 0.0146：中层注入把检索到的内容写进了 $q_j$，但 $q_j$ 想影响预测，必须先被压缩成一个 L 维权重向量再去加权 context——中间隔着一个很窄的瓶颈。注入进来的信息大部分在这里被挤掉了。这是个可检验的猜想，对应下面的 F1o。

实现细节：若改成从 query 塔出头，反标准化仍要沿用 `context_tower.denormalize_prediction`，因为目标值处在「per-device z-score 再叠 TimeMixer 窗口实例归一化」的空间里，这一层不能丢。

---

## 3. 这对下一步意味着什么

会上原本的担心是「reformulate 会不会把 z-score 和 A 丢掉、掉分」。现在不存在这个问题：

- **改写是免费的**，精度逐位不变，可以直接在论文里写 cross linear attention，并且给出等价性证明而不是靠消融说服人。
- **E3a 的 +27% 参数问题有了根因**。多出来的 9M 几乎全是两个 $2149\times2149$ 的 A。改成 D×D 实现后，注入层不再需要它们。导师说的「你在别处加同样多参数也到不了这个效果」和「参数量变大」这两个顾虑可以一起收掉。
- **唯一有精度风险的动作是替换 A**，因为它确实值 0.027。这是 F1a 要单独测的，不能和双向交互混在一起做。

---

## 4. 最终形态

对齐导师给的双塔参考（Wan / LTX 那类，一塔视觉一塔音频、block×N、中间互相 cross-attn）：

| 参考模型 | 我们 |
| --- | --- |
| 视觉塔 / 音频塔 | Context 塔 / Query 塔，都是 TimeMixer |
| 同时刻的两种模态 | 过去 6 小时 vs 未来 30 分钟（不同步，这点不一样） |
| 中间层互相 cross-attn（softmax） | 中间层互相 cross **linear** attention（无 softmax） |
| 分别输出 video 和 audio | 只从 query 塔出预测（**现状是从 context 出，见 §2.1，F1o 要改**） |
| 文本做额外 conditioning | 本轮不做 |

数据流：

```
 过去事件 (设备, 时刻, 读数)              未来提问 (设备, 时刻)
            │                                      │
            ▼                                      ▼
     TimeMixer block 1                      TimeMixer block 1
            │                                      │
            └────── 双向 cross linear attn ────────┘
            │                                      │
     TimeMixer block 2                      TimeMixer block 2
            │                                      │
            └────── 双向 cross linear attn ────────┘
            │                                      │
        （不出头）                            线性头 → 预测
```

两个方向都用 D×D 形式，各自 $O((N+L)D^2)$，与序列长度线性：

- query 读 context：由 context 侧算出 D×D 统计量，作用到 query 上。
- context 读 query：由 query 侧算出 D×D 统计量，作用到 context 上。

关于导师说的「这个是共享的」：在 N×L 形式下确实可以共享打分表（一个方向用 $S$、另一个用 $S^\top$）；但在 D×D 形式下两个方向需要的统计量不同（$K_c^\top V_c$ 对 $K_q^\top V_q$），不能直接共享矩阵。可以共享的是投影权重 $W_Q,W_K$。F1 先做「共享投影、不共享统计量」，若要验证共享打分表的版本，另开一个对照，不和 F1 混。

**一个必须记录的性质变化**：context 塔会被 query 改变，所以「context 编码一次、任意 query 复用」的双塔性质没了。本任务每个样本本来就是一对 context+query，训练与评估都不受影响；但如果以后要做一次编码多次查询的部署，这条要重新考虑。写进限制里。

输出走 query 塔——但注意这不是现状而是待改项。现在的输出头在 context 侧（§2.1），F1o 负责改，且改完之后 context 侧就不再出头。

---

## 5. 实验顺序

| 编号 | 做什么 | 回答什么 | GPU | 前置 |
| --- | --- | --- | --- | --- |
| F0 | 等价性数值验证 | 我们是不是 linear attention | 无 | **已完成** |
| R1 | 报告按上周图法重写 | 导师能看懂 MAHV / CA / 消融 | 无 | 先做 |
| F1r | 把 MAHV 换成 D×D 实现，其余不动 | 改写是否真的逐位等价（工程验证） | 0（前向对比） | R1 |
| F1 | 交互改双向（context 也读 query） | 双向是否优于单向 | 1 run | F1r |
| F1o | 输出头改到 query 塔 | 权重瓶颈是不是 E3a 增益有限的原因 | 1 run | 可与 F1 并行 |
| F1a | 替换 A：低秩 / 时间衰减核 / 深度卷积 | 0.027 能否用便宜结构换回来 | 2–3 run | F1、F1o |
| F2 | 更强的线性注意力变体 | 有无额外收益 | 0–1 | F1 过线 |
| G1 | 文本设备 embedding，held-out device | 没见过的设备能否出数 | 1 | F1 有主线数字 |
| G2 | 跨房间 / VLM / 布局图 | 房间级泛化 | 视数据 | G1 过关 |
| — | E3a 等容量对照 | — | — | **不做**（导师降级） |

### 5.1 R1 报告重写

会上导师明确说看不懂当前那版。硬要求：

- MAHV、CA 各留一张数据流图，用上周 `METHOD_FORMULATION.md` 那种 ASCII 画法（导师说那个「勉强能看懂」）。
- 公式一步一行单独列，不要塞进段落。
- 「可负权检索」「序列维再混合」「零初始化」「死锁」这类词，第一次出现必须跟一句人话解释，否则不许用。
- 消融表前先用三句话说明「每次只拆一个零件」。
- E3a 写清：Query 塔已是 TimeMixer、注入是单向的、没有用 softmax。
- 加一节 F0 的等价性结论（这是本周最有分量的东西）。

### 5.2 F1r 工程改写（无训练，半天）

把 `_metadata_attention_temporal_weight` 的 D×D 路径实现出来，加开关。验收：

- 同一份权重、同一个 batch，D×D 路径与现有 N×L 路径输出最大差 < 1e-5（float32）。
- 显存与耗时对比记录下来（预期打分表那块 $N\times L$ 的 activation 消失）。
- 这一步**不改变任何数字**，只是把实现换到可以线性扩展的那一侧。

### 5.3 F1 与 F1o：两个独立单因素

两者都以 E3a 为基线，各只改一件事，互不依赖，可以并行开两个 run。D×D 改写已证明逐位无损，不计为因素；两塔骨干都是 TimeMixer 这一条 E3a 已满足，不再动 Query 塔宽度。

**F1：交互改双向。** 相对 E3a 唯一变量是 context 塔是否也读 query。两个方向各算自己的 D×D 统计量，共享投影权重，不共享统计量（理由见 §4）。输出头暂不动。

**F1o：输出头改到 query 塔。** 相对 E3a 唯一变量是预测从哪出：改成对 Query 塔末层的 $q_j$ 过 FFN 加线性头，denorm 沿用 context 侧统计量。直接检验 §2.1 的权重瓶颈猜想。

共同的开训前 fail-fast：

- 关闭交互时，输出与「双 TimeMixer、无交互」逐位相同；
- 扰动 query padding 与 context padding，有效位输出均不变（F1 让 context 也吃 query，所以 context 侧这项是新增的，必须测）；
- 参数量回到 E1 附近（约 34M），不得再出现任何 L×L 矩阵；
- 配置落盘自证 `bidirectional`、`interaction=linear_attention`、`output_tower`。

判读（对 E3a 的 0.6498 / 0.5886，带宽 0.0074）：

- 任一条赢出带宽 → 该因素成立，写进主线；两条都赢再合并跑一个确认无冲突。
- 平 → 该因素不是瓶颈，如实记录，E3a 仍是最好数字。
- 掉到 0.71 附近 → 该改动有害。此时归因是明确的：改写无损已证明，掉分只能归给这一个因素本身。

这比上一版干净：上一版把双向和去掉 A 混在一个 run 里，掉分无法归因。A 的处置整个挪到 F1a。

### 5.4 F1a 替换 A（有精度风险的那一步）

已知 A 值 0.027，且它的作用已被 F0 定性为「检索前沿事件位置对内容做线性混合」。按这个定性，候选替代都比全连接便宜且更合理：

| 候选 | 参数 | 复杂度 | 动机 |
| --- | --- | --- | --- |
| 深度可分离时间卷积（核 15–63） | 约 k·D | O(L·k·D) | 局部平滑，位置平移等变，不绑定绝对下标 |
| 指数时间衰减核 | 1–8 | O(L·D) | 近期事件权重更高，符合任务先验 |
| 低秩分解，秩 r 取 16–64 | 约 2·L·r | O(L·r·D) | 保留全局混合但去掉平方参数 |
| 干脆不要这一步 | 0 | 0 | 下界，确认 0.027 是否真的必要 |

逐个单因素测，其余固定为 F1 的配置。判据：能把 F1 相对 E3a 的差距补回到带宽内即算成功；若「不要 A」就已经在带宽内，说明 A 在双向交互下变得多余，那是最好的结果。

### 5.5 G1 文本设备 embedding（目标是泛化，不刷分）

导师原话大意：效果不需要有 improvement，重点是没见过的设备也能出数；两个都是灯的话，输出至少应落在灯这一类行为上。

- **前置（对应导师说的「把 bug 修一下」）**：`tests/test_semantic_device_embedding.py` 现有 2 项失败，原因是该文件用 `parents[2]` 推断仓库根、在 serverC 上解析成 `/root`。它不影响任何已报告数字（那些都用常规查找表 embedding），但语义 embedding 这条代码路径目前**没有测试覆盖**，G1 开工前必须先修。
- 做法：每个设备一段短文本（房间 + 功能，能写多细写多细），句向量模型编码后冻结，接一个可训练线性层，替换 id 查表。**先不上 VLM / CLIP / 布局图。**
- 协议：按设备切，HH101 现有 15 个 LS，例如训练 11 个、留 4 个作 held-out。切分事先登记，禁止挑好看的。
- 对照：同一切分下，held-out 行从未更新过的随机 id embedding（这是「没见过就废了」的下界）。
- 判据：held-out 设备上文本版明显好于随机 id 即算过关；全体 nRMSE 相对 MAHV 掉一点可以接受。
- 已知限制：当前 registry 去掉编号后 14/18 设备文本相同，短文本大概只能区分到房间，分不清同房间的多盏灯。这仍符合导师说的「类别信息应该能抓住」。若连房间级区分都做不出来，本轮文本路线到此为止，转去补元数据。

跨房间泛化至少要两间房的数据，现在主实验是单屋，所以 G2 排在 G1 之后。导师后半段说的把设备描述拼在序列最前面、VLM 融合布局图，都归到 G2，**F1 有主线数字之前不碰**。

---

## 6. 明确不做

- E3a 等容量对照（导师这轮降级）。
- 把标准 softmax MHA 再搬进中间层（E2 已定位差在 softmax，不在位置）。
- 为了让 Query 塔参数接近 27M，把 context 的位置混合矩阵复制过去。
- 用「单屋不掉点」当文本 embedding 成功的证据。
- 一次同时改双向、换 A、上文本 embedding。
- 把设备长描述拼到 context 序列最前面。会上导师先提了这个思路，随后自己发现「每个位置都有不同的 device」，结论是「还是只能像之前那样，跟 time embedding 一样，没办法」。所以这条不列为待做项，归到 G2 以后再议。

---

## 7. 如果只汇报一句

先按上周图法把报告改到能看懂，同时报一个新结果：**当前 MAHV 与 cross linear attention 精确等价（机器精度验证），softmax 是 CA 跳出这一族的那一步**；据此把交互实现换到 D×D 侧，做双 TimeMixer 塔中间双向交互，顺带消掉 E3a 那 +27% 参数；设备文本 embedding 单独做 held-out device，只求泛化不求刷分。
