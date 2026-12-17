# 核心算法公式 Formulation

| 项 | 内容 |
|---|---|
| 日期 | 2026-12-03 |
| 起草 | AI 助手（Claude Code）对照代码起草，待负责人逐节核对；核对完成后改写本行 |
| 对应代码 | 仓库提交 `2d68bc8`（目录 `Two-tower/`），原样来自服务器 `/root/autodl-tmp/hh103_query_denoiser_20261101/` |
| 对应配置 | `configs/R1_last_velocity.yml`（基准），其他臂只写差异，见第十一节 |
| 适用范围 | 查询塔去噪器这条线（R1、R2、R5、S300）。B 和 last_residual 只写到能说明差异的程度。2026-12-16 起的单序列去噪器写在第十八节 |

**要点。** 模型是双塔 TimeMixer 加 MAHV 读出，外面包一层查询塔去噪器：context 塔把过去 6 小时的事件编成 $H$，查询塔从加噪的状态出发、经两次检索注入和一次读出给出每个未来事件的读数。基准臂 `R1_last_velocity` 以 Last 值加噪声为起点。没有做的和没有核对的事列在第十四节（五）和修订记录。

## 一、文档说明与范围

1. 本文是项目唯一的数学定义。其他文档需要公式时链接到这里，不另写一份。
2. 每个公式后面写代码位置，格式是"文件 + 类或函数名（行号）"。路径相对于代码根目录的 `src/`。
3. 断言分四类，没有特别标注的都是第一类：
   - **已核对**：对照代码逐行读过。
   - **数值验证**：另外用脚本算过，写明脚本。
   - **推断**：由公式推出来的结论，没有用实验单独验证。
   - **未验证**：假设，写明验证办法。
4. 文档与代码不一致时以代码为准，并立即改文档。
5. 本文不放实验数字。数字在 [STATUS.md](STATUS.md) 第三节。

## 二、任务定义

数据是每栋房屋的光照传感器事件流。一条事件是（时刻、设备、读数）。事件在时间上不等间隔；传感器按什么规则上报，本文没有核对。

一个样本由一个锚点时刻 $t_a$ 决定：

- **Context**：锚点之前 $T_{\text{hist}}$ = 6 小时内，同一栋房屋的事件。
- **Query**：锚点之后 $T_{\text{span}}$ = 30 分钟内，同一栋房屋真实发生的事件的（设备、时刻）。
- **目标**：每个 query 事件的读数。

模型要学的是条件分布

$$
p\big(y_{1:N}\ \big|\ \mathcal{C},\ \{(d_n,\tau_n)\}_{n=1}^{N}\big)
$$

点预测取这个分布的样本均值。主指标是固定训练期 z 坐标下的均方根误差（第十三节）。

两点要记住：

1. **query 的设备和时刻来自未来。** 模型知道"哪个设备在哪一刻上报了"，要预测的只是读数。Last 基线也拿到了 query 的设备，但不用时刻。
2. **研究问题是跨房屋泛化。** 训练用五栋房屋，测试用第六栋（现在留出 hh103）。

## 三、符号表

坐标系一栏的含义见第五节：**原始**是传感器读数，**Z** 是固定训练期 z 坐标，**S** 是样本设备坐标。

### （一）尺寸与下标

| 符号 | 含义 | 取值 | 代码名 |
|---|---|---|---|
| $B$ | 一个 batch 的窗口数 | 64 | `dataset.batch_size` |
| $L$ | context 序列长度 | 2149 | `context_max_len` |
| $N$ | query 序列长度 | 548 | `query_max_len`、`pred_len` |
| $D$ | 隐藏维度 | 64 | `d_model` |
| $E$ | 设备文本向量的维度 | 1536 = 4 段文本 × 384（按生成脚本读出，没有打开向量文件核对） | `semantic_embeddings` |
| $T_{\text{hist}}$ | 历史窗口 | 21600 秒 | `history_window_sec` |
| $T_{\text{span}}$ | 预测跨度 | 1800 秒（S300 是 300 秒） | `query_span_sec` |
| $L_j$ | context 塔第 $j$ 个尺度的长度，$j=0..3$ | 2149、1074、537、268 | — |
| $K$ | 采样步数 | 测试 10，验证 3（R5 都是 1） | `sampling_steps`、`val_sampling_steps` |
| $R$ | 每个窗口的样本数 | 测试 20，验证 2（R5 都是 1） | `num_samples`、`val_num_samples` |
| $b$ | 窗口下标 | 1..B | — |
| $l$ | context 槽位下标；最新的事件在 $l=L$ | 1..L（代码里是 0..2148） | — |
| $n$ | query 槽位下标；最早的事件在 $n=1$ | 1..N | — |
| $i$ | 查询塔的块下标 | 1、2（代码里是 0、1） | — |

### （二）数据

| 符号 | 含义 | 形状 | 坐标系 | 代码名 |
|---|---|---|---|---|
| $\tau$ | 事件时刻，秒 | 标量 | — | `timestamps` |
| $d$ | 设备编号，0..118 | 标量 | — | `sensor_indices` |
| $v$ | 读数 | 标量 | 原始 | `raw_values` |
| $z$ | 读数 | 标量 | Z | `values` |
| $t_a$ | 锚点时刻 | $[B]$ | — | `anchor_time` |
| $m^c_l$ | context 槽位有效为 1 | $[B,L]$ | — | `~context_mask` |
| $m^q_n$ | query 槽位有效为 1 | $[B,N]$ | — | `~query_mask`、`valid` |
| $z_l$ | context 读数 | $[B,L,1]$ | Z | `batch['context_value']` |
| $\tilde v_l$ | context 读数 | $[B,L,1]$ | S | `normalized['context_value']` |
| $y_n$ | 目标读数 | $[B,N,1]$ | Z | `target_reg` |
| $\tilde y_n$ | 目标读数 | $[B,N]$ | S | `normalize_target` 的返回值 |
| $\mu_{b,d},\sigma_{b,d}$ | 窗口 $b$ 内设备 $d$ 的均值和标准差 | $[B,119]$ | Z | `stats.mean`、`stats.std` |
| $\mu_n,\sigma_n$ | 上面两个量按 query 的设备取出 | $[B,N]$ | Z | `condition.mean`、`condition.std` |
| $\ell_n$ | query 的设备在 context 里最近一次读数 | $[B,N]$ | S | `condition.last` |
| $h_n$ | 这个设备在 context 里有读数为 1 | $[B,N]$ | — | `condition.has_history` |

### （三）模型

| 符号 | 含义 | 形状 | 代码名 |
|---|---|---|---|
| $\xi_d$ | 设备 $d$ 的文本向量，冻结 | $[E]$ | `semantic_embeddings` |
| $E_{\text{dev}}(d)$ | 设备嵌入，$\mathrm{LN}(W_{\text{sem}}\xi_d)$ | $[D]$ | `SharedDeviceEmbedding` |
| $\phi(\tau;t_a,\rho)$ | 时间嵌入；$\rho$ 是本次调用的尺度 | $[D]$ | `TimeFeatureEncoder` |
| $X^{(j),i}$ | context 塔第 $j$ 个尺度、第 $i$ 个块之后的 token | $[B,L_j,D]$ | `enc_out_list[j]` |
| $H$ | context 塔的输出，旧文档记作 $C$ | $[B,L,D]$ | `context_hidden` |
| $e_n$ | query 嵌入 | $[B,N,D]$ | `condition.query_emb` |
| $\psi(t)$ | 流时间嵌入 | $[D]$ | `time_embedding` |
| $q^{(i)}_n$ | 查询塔第 $i$ 个块和注入之后的状态 | $[M,N,D]$ | `q` |
| $\bar q_n$ | 查询塔的最终输出（过了 LayerNorm） | $[M,N,D]$ | `finalize_queries` 的返回值 |
| $W_Q^{(i)},W_K^{(i)},W_O^{(i)}$ | 第 $i$ 个注入的投影，无偏置 | $[D,D]$ | `q_proj`、`k_proj`、`out_proj` |
| $A^{(i)}$ | 第 $i$ 个注入的序列混合矩阵，零初始化，旧文档记作 $W_{\text{mix}}$ | $[L,L]$ | `seq_mixing.weight` |
| $\gamma^{(i)},\beta^{(i)}$ | 第 $i$ 个注入的逐位置增益和偏置 | $[L]$ | `score_norm` |
| $W_Q^r,b_Q^r,W_K^r,b_K^r$ | 读出的投影，有偏置 | $[D,D]$、$[D]$ | `metadata_q_proj`、`metadata_k_proj` |
| $A^r,b^r$ | 读出的序列混合，零初始化 | $[L,L]$、$[L]$ | `metadata_hyper_linear` |
| $\gamma^r,\beta^r$ | 读出的逐位置增益和偏置 | $[L]$ | `metadata_hyper_norm` |
| $w_p,b_p$ | 读出的投影 | $[D]$、标量 | `timemixer.projection_layer` |
| $w_d,b_d$ | 直接头，零初始化 | $[D]$、标量 | `direct_head` |
| $\lambda$ | 检索权重的缩放，旧文档记作 $\delta$ | 1.0 | `query_decoder_delta_scale` |
| $t$ | 流时间，$[0,1)$ | $[M]$ | `time` |
| $x_0,x_t$ | 流的起点和中间状态 | $[M,N]$，S 坐标 | `x0`、`x` |
| $\varepsilon$ | 标准正态噪声 | $[M,N]$ | `noise` |
| $\sigma_0$ | 起点噪声强度 | 0.5（R5 是 0） | `sigma0` |
| $f_\theta(x,t;c)$ | 去噪网络的输出 | $[M,N]$ | `denoise` 的返回值 |

$M$ 是送进去噪网络的行数。训练时 $M=B$。采样时样本按 4 个一块送入（`sample_chunk_size` = 4），$M=B\times\min(4,\ \text{剩下的样本数})$：R1、R2 测试时是 $4B$，验证时（$R=2$）是 $2B$，R5 是 $B$。评估一个 batch 要调用去噪网络 $\lceil R/4\rceil\times K$ 次（R1、R2 测试 50 次，验证 3 次，R5 1 次）；`evaluate` 为了算损失还要再调用 1 次。

## 四、数据与样本构造

代码：`casas/dataset.py` 的 `CasasDataset`，`casas/data_module.py`，`casas/single_device_dataset.py`（只用到其中的补齐函数）。

### （一）事件流

每个 CSV 读入后按（时刻，行号）排序（`dataset.py` 390–394）。每栋房屋是一个分组 $g$（`group_key: house`）。时刻换算成"从该 CSV 第一条事件所在那一周的周一 0 点起的秒数"（`dataset.py` 365–388）。

### （二）锚点

每一条事件都是候选锚点，步长是一条事件。记事件下标为 $a$，$i_0(a)=\min\lbrace i:\tau_i\ge\tau_a-T_{\text{hist}}\rbrace $。锚点集合是

$$
\mathcal{A}=\Big\{a:\ T^{\text{start}}_{g_a}+T_{\text{hist}}\le\tau_a\le T^{\text{end}}_{g_a}-T_{\text{span}},\quad \exists\,i\in[i_0(a),a):\ g_i=g_a\wedge d_i\in\mathcal{D}_c,\quad \lvert\mathcal{F}_a\rvert\ge 1\Big\}
$$

其中 $T^{\text{start}}_g,T^{\text{end}}_g$ 是这个切分里房屋 $g$ 的第一条和最后一条事件的时刻，$\mathcal{D}_c$ 是 context 设备名单，$\mathcal{F}_a$ 见下。代码：`_build_anchor_indices`（584–627）。

### （三）Context

$$
\mathcal{C}_a=\operatorname{last}_{L}\big\{\,i:\ i_0(a)\le i\lt a,\ g_i=g_a,\ d_i\in\mathcal{D}_c\,\big\}
$$

按时间升序，**左侧补齐**，最新的事件在槽位 $L$。代码：`_build_context`（654–706）。左侧补齐不在数据集里做，而在组 batch 时做：`single_device_dataset.py` 的 `build_single_device_collate_fn`（327–389），由 `data_module.py`（32–36）以 `padding_side="left"` 接上，配置键是 `dataset.pad_context_to_max: true`。

### （四）Query 与目标

$$
\mathcal{F}_a=\big\{\,j:\ \tau_a\lt \tau_j\le\tau_a+T_{\text{span}},\ g_j=g_a,\ d_j\in\mathcal{D}_q\,\big\},\qquad \mathcal{Q}_a=\operatorname{first}_{N}(\mathcal{F}_a)
$$

按时间升序，**右侧补齐**。`dataset.py` 的 `casas_collate_fn`（824 行起）只补到本 batch 的最大长度；`data_module.py` 的 `build_event_query_collate_fn`（23–67）再补到固定的 $N$ = 548。第 $n$ 个 query 的目标 $y_n$ 是那条事件自己的读数（Z 坐标）。代码：`_future_event_indices`（638–652）、`_build_queries`（708–750）、`_build_targets`（752–821）。

### （五）一个 batch 的张量

| 键 | 形状 | 说明 |
|---|---|---|
| `context_sensor` | $[B,2149]$ | 设备编号 |
| `context_value` | $[B,2149,1]$ | 读数，Z 坐标 |
| `context_time` | $[B,2149]$ | 时刻，float64 |
| `context_mask` | $[B,2149]$ | True 表示补齐位 |
| `query_sensor`、`query_time`、`query_mask` | $[B,548]$ | query 的设备、时刻、补齐标记 |
| `target_reg` | $[B,548,1]$ | 目标，Z 坐标 |
| `mask_reg` | $[B,548]$ | 有标签为 True；去噪器要求它与 `~query_mask` 完全相等 |
| `anchor_time` | $[B]$ | 锚点时刻 |

### （六）由定义直接得到的事实

1. **锚点事件自己的读数既不在 context 里，也不是目标。** Context 取下标严格小于 $a$ 的事件，query 取时刻严格大于 $\tau_a$ 的事件。与锚点同一时刻、下标更小的事件进 context；下标更大的被丢掉。
2. **每个切分里每栋房屋的前 6 小时不会成为锚点。** 历史不跨切分边界。
3. **锚点以"未来有事件"为条件。** 只有之后 $T_{\text{span}}$ 内至少有一条 query 设备事件的时刻才成为样本。跨度越短（S300），这个条件筛掉的时刻越多。
4. **窗口高度重叠。** 相邻锚点只差一条事件，同一条未来事件会在很多个窗口里被评分。合并指标因此按事件密度加权。
5. **超长时静默截断。** Context 超过 2149 时只留最新的，query 超过 548 时只留最早的，没有计数或告警。是否触发过没有核对。
6. **设备名单。** 词表 119 个设备名，hh101 到 hh106 分别是 16、24、9、27、18、25 个。Context 名单 $\mathcal{D}_c$ 和 query 名单 $\mathcal{D}_q$ 是同一组 116 个设备，比词表少 `hh101:LS007`、`hh106:LS005`、`hh106:LS019`。**训练段里有事件的设备只有 112 个**（`normalization.json` 里有统计量的设备数），六栋分别是 15、23、8、26、17、23 个；名单去掉的那 3 个设备在训练段里本来就没有事件。hh103 的 9 个设备都在名单里，但 `hh103:LS006` 在 hh103 的训练段里没有事件，测试段里被评分的也是另外 8 个。所以 hh103 实际参与的是 8 个设备。

## 五、三层坐标系

### （一）原始 → Z：固定训练期逐设备标准化

$$
z=\frac{v-\bar m_d}{\bar s_d}
$$

$\bar m_d,\bar s_d$ 是设备 $d$ 在 `normalization_stats_csv` 列出的文件里的均值和总体标准差；$\bar s_d\lt 10^{-8}$ 时取 1。当前配置列了两个文件：`multi_loo_hh103_d30_train.csv`（五栋源房屋的训练段）和 `single_hh103_d30_train.csv`（hh103 自己的训练段）。**所以 hh103 的 Z 坐标用的是 hh103 自己训练段的统计量。** 这是口径 P1 的定义（第十三节）。

代码：`data_module.py` 的 `_compute_value_stats_by_sensor`（145–163），`dataset.py`（423–440）。

### （二）Z → S：样本内逐设备标准化

对窗口 $b$ 和设备 $d$，只用这个窗口 context 里的有效 token：

$$
n_{b,d}=\sum_{l}m^c_l\,\mathbb{1}[d_l=d],\qquad \hat\mu_{b,d}=\frac{1}{n_{b,d}}\sum_{l:\,d_l=d}m^c_l z_l,\qquad \hat\sigma^2_{b,d}=\frac{1}{n_{b,d}}\sum_{l:\,d_l=d}m^c_l\,(z_l-\hat\mu_{b,d})^2
$$

$$
(\mu_{b,d},\sigma_{b,d})=
\begin{cases}
(0,\ 1) & n_{b,d}\lt 2\\
(\hat\mu_{b,d},\ 1) & n_{b,d}\ge 2,\ \hat\sigma_{b,d}=0\\
(\hat\mu_{b,d},\ \max(\hat\sigma_{b,d},10^{-5})) & \text{其他}
\end{cases}
$$

$$
\tilde v_l=m^c_l\,\frac{z_l-\mu_{b,d_l}}{\sigma_{b,d_l}},\qquad \tilde y_n=m^q_n\,\frac{y_n-\mu_n}{\sigma_n},\qquad \text{还原：}\ \hat y=x\,\sigma_n+\mu_n
$$

统计量不参与反向传播，不使用标签和未来读数。代码：`sample_device_normalization.py` 的 `normalize_context`（18–48）；`query_denoiser.py` 的 `encode`（183–185）、`normalize_target`（244–253）、`sample` 里的 `restore`（324–326）。

### （三）性质

1. **对"正常"设备，模型的输入和目标与固定统计量无关。** 当 $n_{b,d}\ge 2$ 且 $\hat\sigma_{b,d}>0$ 时，$\tilde v=(v-\text{窗口内均值})/\text{窗口内标准差}$，$\bar m_d,\bar s_d$ 被消掉（不计 $10^{-5}$ 的下限）。固定统计量只在三处起作用：窗口内事件不足 2 条或方差为 0 的设备；损失的权重（第十一节）；指标的单位（第十三节）。
2. **同一个窗口里，不同 query 的数值可能在不同的坐标里。** 事件不足 2 条的设备保留 Z 坐标值；方差为 0 的设备只做了中心化；其他设备做了完整标准化。模型没有收到"这个 query 属于哪种情形"的标志，$h_n$ 只表示"至少有 1 条"。
3. **窗口内不少于 2 条事件、读数恒定的设备，$\tilde v$ 全是 0。** 它的水平只存在于 $\mu$ 里，在输出端加回。0 也是补齐位的数值。只有 1 条事件的设备不在此列，它保留 Z 坐标值（上面第一种情形）。
4. **模型看不到当前水平相对平时是高还是低。** $\mu_{b,d}$ 和 $\sigma_{b,d}$ 只用来还原，没有作为输入交给网络。把一个窗口里所有读数 $z$ 换成 $az+c$（$a\gt 0$），只要每个设备都属于第三种情形，预测就精确地变成 $a\hat y+c$。所以凡是"向设备平时的水平回归"的规律，例如第十三节（三）的均值收缩基线 $(1-\beta_{\text{shr}})z_{l^*(n)}$，这个模型表示不了。数值验证（2026-12-16，随机扰动过的小模型）：R1、R2、R5 和第十八节的两个臂，$\lvert f(3z+5)-(3f(z)+5)\rvert$ 的最大值都不超过 $4\times10^{-6}$。
5. **$\lvert\tilde y\rvert$ 没有上界。** Context 里几乎不变的设备，$\sigma$ 可以小到 $10^{-5}$，之后读数一变，$\tilde y$ 就很大。代码不裁剪，只把每个 epoch 的最大值记进日志（`max_abs_sample_normalized_target`）。

## 六、Last 值与历史标志

对 query $n$，在 context 的有效 token 里找同一设备、时刻最晚的那一个；时刻相同取槽位最靠后的：

$$
l^*(n)=\max\Big\{\,l:\ m^c_l=1,\ d_l=d_n,\ \tau_l=\max_{l':\,m^c_{l'}=1,\ d_{l'}=d_n}\tau_{l'}\Big\}
$$

$$
h_n=\mathbb{1}[\,l^*(n)\ \text{存在}\,]\cdot m^q_n,\qquad \ell_n=\begin{cases}\tilde v_{l^*(n)} & h_n=1\\ 0 & h_n=0\end{cases}
$$

代码：`last_prediction.py` 的 `query_last`（12–43）。`encode` 在标准化之后的 batch 上调用它，所以 $\ell_n$ 在 S 坐标里（`query_denoiser.py` 186–190）。

两个用法，注意坐标不同：

- **作为模型的输入**：$\ell_n$，S 坐标。
- **作为基线**：`train_denoiser.py` 的 `evaluate` 在原始 batch 上调用同一个函数，得到 Z 坐标的 $z_{l^*(n)}$；没有历史时取 0，也就是这个设备的训练期均值。

两者是一致的：把 $\ell_n$ 还原回 Z 坐标，得到的就是 $z_{l^*(n)}$；没有历史时 $\mu_n=0,\sigma_n=1$，还原得到 0。

Last 值在各个实验臂里怎么用，见第十五节。

## 七、Context 塔

代码：`casas/dual_tower_model.py` 的 `TimeMixerContextBackbone`（817–934）；`model/timemixer.py` 的 `TimeMixer`。输入是 S 坐标的 $\tilde v$、设备编号、时刻、锚点时刻和补齐标记。每个窗口只算一次。

### （一）设备嵌入与时间嵌入

设备嵌入没有逐设备的自由参数：

$$
E_{\text{dev}}(d)=\mathrm{LN}\big(W_{\text{sem}}\,\xi_d\big),\qquad W_{\text{sem}}\in\mathbb{R}^{D\times E}
$$

$\xi_d$ 是从设备的文本描述预先算好的向量，冻结。生成方式（`src/build_semantic_device_embeddings.py` 88–208；只读了脚本，没有打开生成的向量文件）：每个设备有四段文本，依次是设备名与功能、房屋布局、各区域的设备清单、设备所在位置。四段分别用 `all-MiniLM-L6-v2` 编码成 384 维并各自归一化，拼成 $4\times384=1536$ 维，再整体归一化。其中"房屋布局"和"各区域的设备清单"两段，同一栋房屋的所有设备都相同。

同一个模块被 context 塔、query 嵌入和读出的 key 三处共用。对没见过的房屋，设备的全部身份信息就是这个文本向量。代码：`SharedDeviceEmbedding`（431–527）。

时间嵌入先算 38 个特征。记 $\Delta=\tau-t_a$，$\rho=\max\big(1,\max_{\text{有效 token}}\lvert\Delta\rvert\big)$，$\rho'=\max\big(1,\max_{\text{有效 token}}\log(1+\lvert\Delta\rvert)\big)$：

$$
u(\tau)=\Big[\ \frac{\Delta}{\rho},\ \ \frac{\operatorname{sgn}(\Delta)\log(1+\lvert\Delta\rvert)}{\rho'},\ \ \sin\!\frac{2\pi\tau}{86400},\ \cos\!\frac{2\pi\tau}{86400},\ \ \sin\!\frac{2\pi\tau}{604800},\ \cos\!\frac{2\pi\tau}{604800},\ \ \sin\!\frac{\Omega\Delta}{3600},\ \cos\!\frac{\Omega\Delta}{3600}\ \Big]
$$

$$
\phi(\tau;t_a,\rho)=\mathrm{LN}\Big(W_2\,\mathrm{Drop}_{0.1}\big(\mathrm{GELU}(W_1u(\tau)+b_1)\big)+b_2\Big),\qquad \text{补齐位置为 }0
$$

$\Omega\in\mathbb{R}^{16}$ 是固定的随机频率，每个分量 $\Omega_k\sim\mathcal N(0,0.01^2)$，不训练。代码：`time_features.py` 的 `TimeFeatureEncoder`（39–68、110–157）。

**同一个编码器在三处被调用，尺度 $\rho$ 各算各的**（`time_feature_scale_mode: valid_tokens`）。前两处在 `encode` 里，每个窗口各算一次。第三处在读出里，每调用一次去噪网络就重算一次（R1、R2 测试时每个 batch 50 次）：

| 调用处 | 序列 | $\rho$ 的含义 | 上限 |
|---|---|---|---|
| context 塔的输入 | context | 最旧的那条 context 事件离锚点多远 | 21600 秒 |
| query 嵌入 | query | 最远的那个 query 离锚点多远 | 1800 秒（S300 是 300 秒） |
| 读出的 key | context | 同第一行，但训练时 dropout 另抽一次 | 21600 秒 |

三处调用，尺度只有两个不同的值：context 的和 query 的。

### （二）四个尺度的输入 token

记带掩码的成对平均为 $\operatorname{mpool}_2$：相邻两个位置对有效的那些求平均，都无效则为 0，得到的新位置只要有一个有效就算有效；从第一个槽位开始两两配对（槽位 1 与 2、3 与 4，依此类推），末尾落单的位置被丢掉。

$$
x^{(0)}_l=m^c_l\,\tilde v_l,\qquad x^{(j+1)}=\operatorname{mpool}_2\big(x^{(j)}\big),\quad j=0,1,2
$$

设备嵌入和时间嵌入用同样的方式逐尺度池化，记作 $E^{(j)}_{\text{dev}},\phi^{(j)}$（第 0 个尺度就是逐 token 的值，补齐位置为 0）。第 $j$ 个尺度的输入 token 是

$$
X^{(j),0}_l=\mathrm{Drop}_{0.25}\big(w_v\,x^{(j)}_l+b_v\big)+E^{(j)}_{\text{dev},l}+\phi^{(j)}_l,\qquad w_v,b_v\in\mathbb{R}^{D}
$$

代码：`timemixer.py` 的 `__multi_scale_process_inputs`（387–422）、`_multi_scale_process_token_embeddings`（565–594）、`forward`（857–902）。TimeMixer 自带的 `Normalize` 层被关掉了（`timemixer_internal_normalization: false`）。

注意：补齐位置上 $x=0$，但 $w_v\cdot 0+b_v=b_v$ 不为 0；训练时还要过 dropout。**补齐位置的 token 不是 0。**

### （三）一个 PDM 块

PDM 是 past decomposable mixing。先在每个尺度上做滑动平均分解（窗口 25，步长 1，两端各补 12 个 0，除数恒为 25）：

$$
T^{(j)}=\operatorname{MA}_{25}\big(X^{(j)}\big),\qquad S^{(j)}=X^{(j)}-T^{(j)}
$$

季节项由细到粗混合，趋势项由粗到细混合。下面的矩阵都作用在**序列位置**这一维上，对 64 个通道共用：

$$
\bar S^{(0)}=S^{(0)},\qquad \bar S^{(j+1)}=S^{(j+1)}+B_j\,\mathrm{GELU}\big(A_j\bar S^{(j)}+a_j\big)+b_j,\qquad A_j\in\mathbb{R}^{L_{j+1}\times L_j},\ B_j\in\mathbb{R}^{L_{j+1}\times L_{j+1}}
$$

$$
\bar T^{(3)}=T^{(3)},\qquad \bar T^{(j)}=T^{(j)}+D_j\,\mathrm{GELU}\big(C_j\bar T^{(j+1)}+c_j\big)+d_j,\qquad C_j\in\mathbb{R}^{L_j\times L_{j+1}},\ D_j\in\mathbb{R}^{L_j\times L_j}
$$

块的输出：

$$
X'^{(j)}=X^{(j)}+W_b\,\mathrm{GELU}\Big(W_a\big(\bar S^{(j)}+\bar T^{(j)}\big)+b_a\Big)+b_b,\qquad W_a\in\mathbb{R}^{256\times 64},\ W_b\in\mathbb{R}^{64\times 256}
$$

代码：`series_decomp`（29–45）、`MultiScaleSeasonMixing`（47–82）、`MultiScaleTrendMixing`（84–122）、`PastDecomposableMixing.forward`（228–256）。块里没有掩码、没有 LayerNorm、没有 dropout（`layer_norm` 和 `dropout` 建了但没有被调用）。

### （四）第 0 个尺度上分解被抵消

第 0 个尺度的季节项不经过任何参数，而 $S^{(0)}+T^{(0)}=X^{(0)}$，所以

$$
\boxed{\,X'^{(0)}=X^{(0)}+\mathrm{MLP}\Big(X^{(0)}+D_0\,\mathrm{GELU}\big(C_0\bar T^{(1)}+c_0\big)+d_0\Big)\,}
$$

$D_0\in\mathbb{R}^{2149\times 2149}$。由这个式子得到（推断，没有用实验验证）：**在 PDM 块内部，第 0 个尺度的一个 token 主要通过"粗尺度的趋势"接收其他位置的信息。** 粗尺度的趋势是 50 到 200 条事件宽的滑动平均，再经过按位置索引的稠密矩阵。三点限定：

1. 滑动平均是线性运算，后面接的是稠密矩阵。细节被削弱，不是被去掉。
2. 另一条事件的细节还有一条路：第 1 块的季节项 → 粗尺度输出 → 第 2 块的粗尺度趋势。
3. 进入块之前，一个 token 已经依赖本窗口的其他事件：时间嵌入的尺度 $\rho,\rho'$ 取自整个窗口，$\tilde v$ 用了窗口内的均值和标准差。

### （五）输出

共两个 PDM 块。Context 塔的输出取第 0 个尺度，并在这里才把补齐位置置零：

$$
H_l=m^c_l\,X^{(0),2}_l,\qquad H\in\mathbb{R}^{B\times 2149\times 64}
$$

代码：`TimeMixerContextBackbone.forward`（920–924）。

TimeMixer 自带的解码器每次 context 前向都会运行，结果被丢弃（`timemixer.py` 696–697、806–825、917–955）：`predict_layers[0]` 算两遍（一次对编码输出，一次对分类输出，`timemixer.py` 696、706），`projection_layer` 和分类头各算一遍，再算一个 MSE 损失和一个 BCE 损失，做 4 次 `.item()`，并从 `src/config.yml` 读 `loss_type`。`predict_layers` 的第 1 到第 3 层从不执行。这些计算不影响 $H$，只花时间。

### （六）要注意的事实

1. **长度 2149 是奇数，最新的事件不在粗尺度的输入里。** 配对是槽位（1,2）、（3,4），直到（2147,2148）；槽位 2149（最新的那条 context 事件）落单被丢掉，不在第 1 到第 3 个尺度的输入里。最新的 5 条不在第 3 个尺度的输入里。后果是第 1 块的粗尺度趋势看不到它。但它不是完全进不去：季节混合的 $A_0$（$1074\times2149$）读第 0 个尺度的全部位置，所以它会进入第 1 块的粗尺度输出，再经第 2 块的趋势回到第 0 个尺度。
2. **序列位置的含义是"这栋房屋里第几新的事件"，不是时间，也不是设备。** 所有设备的事件按时间混排在一条序列里。池化、滑动平均和 $A_j,B_j,C_j,D_j$ 都作用在这个下标上。
3. **补齐位置在塔内部不是惰性的。** 在第 1 块的输入处，它们的 token 是 $b_v$（训练时是加了 dropout 的 $b_v$）。过了第 1 块之后就不再是 $b_v$，两个块之间也没有重新置零。这些值会经过上面那些稠密矩阵进入有效位置。
4. **粗尺度 token 的设备嵌入是几条相邻事件的设备嵌入的平均**，这几条事件可以来自不同设备。
5. **超参数写死在代码里。** 块数 2、池化窗口 2、尺度数 3+1、滑动平均窗口 25、分解方式 `moving_avg`、`channel_independence=True`、前馈宽度 $4D$ 都写在 `TimeMixer.__init__`（286–293）里，配置文件里的同名键对 context 塔不生效（第十四节（三））。同一处还写着 `dropout=0.1`，它会被配置里的 0.25 覆盖。

## 八、Query 嵌入与 Query 塔

### （一）Query 嵌入

每个窗口只算一次：

$$
e_n=m^q_n\Big(E_{\text{dev}}(d_n)+\phi(\tau_n;t_a,\rho_q)+r_q\Big)
$$

$r_q\in\mathbb{R}^{1\times1\times D}$ 是零初始化的角色向量。$\rho_q$ 是这个窗口里最远的 query 离锚点的秒数，所以**每个 query 的嵌入都依赖本窗口最后一个 query 的时刻**。代码：`QueryTower.embed_queries`（1341–1399），`query_denoiser.py` 的 `encode`（178–181）。

### （二）去噪网络的输入 token

$$
q^{(0)}_n=m^q_n\Big(w_x\,x_{t,n}+b_x+\psi(t)+e_n+E_{\text{flag}}[h_n]\Big)
$$

$$
\psi(t)=W_{t2}\,\mathrm{SiLU}\Big(W_{t1}\big[\cos(1000\,t\,\nu_j)\big]_{j=0}^{31}\,\Vert\,\big[\sin(1000\,t\,\nu_j)\big]_{j=0}^{31}+b_{t1}\Big)+b_{t2},\qquad \nu_j=10000^{-j/32}
$$

$w_x\in\mathbb{R}^{D}$ 初始化标准差 0.01，$b_x=0$；$E_{\text{flag}}\in\mathbb{R}^{2\times D}$ 初始化标准差 0.02。同一个窗口的所有 query 共用一个 $t$。代码：`QueryTowerDenoiser.__init__`（128–152）、`time_embedding`（201–203）、`denoise`（212–218）。

### （三）两个块与两次注入

$$
\text{对 }i=1,2:\qquad \hat q^{(i)}=\operatorname{PDM}^q_i\big(q^{(i-1)}+\psi(t)\big),\qquad q^{(i)}=\operatorname{Inj}_i\big(\hat q^{(i)};\,H,\,m^c\big)
$$

$$
\bar q_n=m^q_n\,\mathrm{LN}_{\text{out}}\big(q^{(2)}_n\big)
$$

$\operatorname{Inj}_i$ 见第九节。代码：`denoise`（219–225）、`QueryTower.apply_block`（1401–1415）、`finalize_queries`（1417–1428）。$\psi(t)$ 在第 1 个块之前被加了两次（输入 token 里一次，进块前又一次）。

块的个数取自配置键 `model.query_mlp_layers`（现在是 2），块的类型由 `model.query_tower_mode: timemixer` 决定（`dual_tower_model.py` 1283）。这两个键的名字容易让人以为不生效，实际是生效的。

### （四）查询塔的 PDM 块

这个块沿 **query 槽位**这一维混合，槽位按 query 的时间排序，相邻槽位可以是不同设备。记输入为 $x$（已乘 $m^q$），$\operatorname{up}$ 是线性插值上采样（不看掩码）：

$$
s_0=x,\qquad s_1=\operatorname{mpool}_2(s_0),\qquad s_2=\operatorname{mpool}_2(s_1)\qquad(\text{长度 }548,\ 274,\ 137)
$$

$$
\mathcal S=\mathsf{S}_0s_0+\mathsf{S}_1\operatorname{up}(s_1)+\mathsf{S}_2\operatorname{up}(s_2)
$$

$$
\mathcal T=\mathsf{T}_0\operatorname{up}\Big(\mathsf{T}_1\operatorname{up}\big(\mathsf{T}_2(\mathsf{T}_2s_2)+s_2\big)+s_1\Big)+s_0
$$

$$
\operatorname{PDM}^q(x)=m^q\odot\Big(2x+\operatorname{sigmoid}(\mathsf{G}_s\mathcal S)\odot\mathcal S+\operatorname{sigmoid}(\mathsf{G}_t\mathcal T)\odot\mathcal T\Big)
$$

$\mathsf{S}_k,\mathsf{T}_k,\mathsf{G}_s,\mathsf{G}_t$ 都是带偏置的 `Linear(64,64)`，逐 token 作用。每个块 33,280 个参数。代码：`PastDecomposableMixingBlock`（704–814）。

三点与名字不符：

1. **没有季节和趋势的分解。** `decomposition` 被调用了，结果没有被使用（756–758）。两条支路混合的是同一组三个尺度。配置里的 `moving_avg` 在这里不起作用。
2. **残差被放大。** 输出里有 $2x$，而 $\mathcal T$ 自己以 $+s_0=+x$ 结尾，再乘上门控。所以恒等通路上的系数是 $2+\operatorname{sigmoid}(\mathsf{G}_t\mathcal T)$，逐元素落在 2 到 3 之间。其余各项的符号不定，不能说状态的长度一定翻倍；在默认初始化附近大约放大 2 到 3 倍，训练后的权重上没有量过。块与块之间没有归一化。
3. **上采样不看掩码。** 季节支路里，补齐区的 0 会被插值进最后几个有效槽位。趋势支路里，补齐区过了带偏置的线性层之后是由偏置决定的非零常数，同样会被插值进去。

## 九、条件注入

代码：`MidLayerRetrievalInjection`（1470–1521）、`_masked_score_zscore`（329–354）。这是 context 进入查询塔中间层的唯一通道。两个块之后各有一个，参数不共享，每个 4,634,787 个参数。

### （一）带掩码的分数标准化

对一个 query 的分数向量 $s_n\in\mathbb{R}^{L}$，只在有效的 context 位置上求均值和方差：

$$
c=\max\Big(1,\sum_l m^c_l\Big),\qquad \bar s_n=\frac1c\sum_l m^c_l\,s_{nl},\qquad \varsigma_n^2=\frac1c\sum_l m^c_l\,(s_{nl}-\bar s_n)^2
$$

这里的 $c$ 是有效 context 数，与 $f_\theta(x,t;c)$ 里表示条件的 $c$ 无关。

$$
\zeta_{nl}=\operatorname{mzs}_{\gamma,\beta}(s_n)_l=m^c_l\Big(\gamma_l\,\frac{s_{nl}-\bar s_n}{\sqrt{\varsigma_n^2+10^{-5}}}+\beta_l\Big)
$$

$\gamma,\beta\in\mathbb{R}^{L}$ 是逐位置的可学习增益和偏置（代码里借用了一个 `nn.LayerNorm(L)` 来存这两个向量，没有调用它的前向）。与 softmax 不同，$\zeta$ 可以为负，各位置之和不为 1。

### （二）逐 token 的写法（代码的写法）

$$
s_{nl}=\frac{(W_Qq_n)^\top(W_KH_l)}{\sqrt D},\qquad \zeta_n=\operatorname{mzs}_{\gamma,\beta}(s_n),\qquad w_n=\lambda A\,\zeta_n
$$

$$
\operatorname{Inj}(q_n)=m^q_n\Big(q_n+W_O\sum_{l=1}^{L}w_{nl}\,H_l\Big)
$$

$A\in\mathbb{R}^{L\times L}$ 零初始化，所以训练开始时注入为 0。

### （三）矩阵写法："K、V 先算，再乘 Q"

把只依赖 context 的量先算出来。它们在一个窗口的所有去噪步里不变：

$$
\mathbf K=H\,W_K^\top\in\mathbb{R}^{L\times D},\qquad \tilde{\mathbf V}=\lambda\,A^\top H\in\mathbb{R}^{L\times D}
$$

每一步只做与 query 有关的部分。记 $\mathbf Q\in\mathbb{R}^{N\times D}$ 的第 $n$ 行是 $q_n^\top$：

$$
\mathbf S=\frac{(\mathbf Q W_Q^\top)\,\mathbf K^\top}{\sqrt D}\in\mathbb{R}^{N\times L},\qquad \mathbf Z=\operatorname{mzs}_{\gamma,\beta}(\mathbf S)\ \text{（逐行）},\qquad \mathbf R=\mathbf Z\,\tilde{\mathbf V}\in\mathbb{R}^{N\times D}
$$

$$
\mathbf Q'=\mathbf M^q\odot\big(\mathbf Q+\mathbf R\,W_O^\top\big)
$$

与（二）等价：$\mathbf R_n=\sum_l\zeta_{nl}\tilde{\mathbf V}_l=\sum_{l'}(\lambda A\zeta_n)_{l'}H_{l'}$。

与标准的交叉注意力对比：K 相同；V 不是 $H W_V^\top$，而是 $\lambda A^\top H$，即先用 $L\times L$ 的矩阵在**序列位置**上把 $H$ 重新混合；权重不是 softmax，而是带掩码的标准化分数。

### （四）精确收缩成 $D\times D$（数值验证）

标准化是对分数做的，而分数对 key 是线性的，所以求和可以提前做完。记 $u_n=W_Qq_n$，$\bar k=\frac1c\sum_lm^c_l\mathbf K_l$，

$$
\tilde{\mathbf K}_l=\frac{m^c_l\,(\mathbf K_l-\bar k)}{\sqrt D},\qquad \Sigma=\frac1c\,\tilde{\mathbf K}^\top\tilde{\mathbf K}\in\mathbb{R}^{D\times D},\qquad P=H^\top A\,\operatorname{diag}(\gamma)\,\tilde{\mathbf K}\in\mathbb{R}^{D\times D},\qquad r_0=H^\top A\,(m^c\odot\beta)\in\mathbb{R}^{D}
$$

则

$$
\boxed{\,\operatorname{Inj}(q_n)=m^q_n\Big(q_n+\lambda\,W_O\Big[\frac{P\,u_n}{\sqrt{u_n^\top\Sigma\,u_n+10^{-5}}}+r_0\Big]\Big)\,}
$$

推导只有一步：$m^c_l(s_{nl}-\bar s_n)=u_n^\top\tilde{\mathbf K}_l$，所以 $\varsigma_n^2=u_n^\top\Sigma u_n$，$\zeta_n=\operatorname{diag}(\gamma)\tilde{\mathbf K}u_n/\sqrt{u_n^\top\Sigma u_n+10^{-5}}+m^c\odot\beta$，再代入 $\sum_lw_{nl}H_l=\lambda H^\top A\zeta_n$。

验证：`scripts/check_linear_form.py` 用随机张量（双精度，小尺寸）比较三种写法的完整输出，含 $W_O$、残差和 query 掩码：（二）的逐 token 写法、（三）的矩阵写法、上面的方框式。最大绝对误差 $8.9\times10^{-16}$。有效 context 数为 0 和 1 的窗口也比过（对应 $c=\max(1,\cdot)$），三种写法相等。同一个脚本还检查了下面第 2 条：把 $u_n$ 放大 1000 倍，检索到的向量只变化 $8\times10^{-6}$。

这个脚本验证的是"几种写法互相等价"，不是"代码等于公式"。后者要在服务器上用真实模块和固定 batch 来比，还没有做（STATUS 第六节（二）J 行）。

由这个式子直接读出：

1. **整段 context 对一个 query 的作用，被压缩成每个窗口的三个量 $(\Sigma,P,r_0)$。** 一个 $D\times D$ 的二次型，一个 $D\times D$ 的线性映射，一个偏置向量。
2. **注入的向量只取决于 $u_n$ 的方向，不取决于它的长度**（忽略 $10^{-5}$）。查询状态变大，注入的量不跟着变大。
3. **$r_0$ 与 query 无关。** 同一个窗口里所有 query，不分设备，得到同一个加性向量 $\lambda W_Or_0$。
4. **计算量**（一个窗口、一次注入、一次网络调用的乘加次数；是数出来的，没有实测）。逐 token 写法：算分数和最后求和各 $NLD$，序列混合 $NL^2$，合计约 $NL^2+2NLD\approx2.7\times10^{9}$。先算 $\mathbf K,\tilde{\mathbf V}$：每次调用约 $2NLD\approx1.5\times10^{8}$，另加每个窗口一次性的 $L^2D\approx3\times10^{8}$。收缩式：每次调用约 $4ND^2\approx9\times10^{6}$，一次性的部分相同。每次网络调用有三处这样的计算（两个注入和一个读出）。

## 十、读出

代码：`DualTowerModel._metadata_context_repr`（2722–2746）、`_metadata_attention_temporal_weight`（2775–2832）、`_query_conditioned_decoder` 的 MAHV 分支（3089–3115）；`QueryTowerDenoiser.denoise`（226–234）。

### （一）MAHV 读出

MAHV 是 metadata attention hypernetwork。Key 用 context 的**元数据**（设备、时间、读数），不用 $H$：

$$
\kappa_l=m^c_l\Big(E_{\text{dev}}(d_l)+\phi(\tau_l;t_a,\rho_c)+W_{\text{val}}\tilde v_l+b_{\text{val}}\Big)
$$

$$
\tilde q_n=W_Q^r\bar q_n+b_Q^r,\qquad s_{nl}=\frac{\tilde q_n^\top\,(W_K^r\kappa_l+b_K^r)}{\sqrt D},\qquad \zeta_n=\operatorname{mzs}_{\gamma^r,\beta^r}(s_n),\qquad \omega_n=\lambda\big(A^r\zeta_n+b^r\big)
$$

$$
\hat y^{\text{MAHV}}_n=w_p^\top\Big(\sum_{l=1}^{L}\omega_{nl}\,H_l\Big)+b_p
$$

$A^r,b^r$ 零初始化。结构与注入相同，差别有五处：key 来自元数据，不来自 $H$；Q、K 的投影有偏置；序列混合多一个偏置 $b^r$；没有 $W_O$ 和残差，换成标量投影 $w_p,b_p$；旁边并联一个直接头（见（二））。读出要求 query 长度恰好是 548、context 长度恰好是 2149。

"超网络"的含义：$\omega_n\in\mathbb{R}^{L}$ 是为每个 query 生成的一组"对 context 各位置的线性读出权重"，替换掉 TimeMixer 原来那个固定的 `Linear(2149, 548)`。

### （二）直接头与网络输出

$$
\boxed{\,f_\theta(x_t,t;c)_n=m^q_n\Big(\hat y^{\text{MAHV}}_n+w_d^\top\bar q_n+b_d\Big)\,}
$$

$w_d,b_d$ 零初始化。输出在 S 坐标里。

### （三）读出同样可以收缩（数值验证）

记 $u_H=Hw_p\in\mathbb{R}^{L}$，$\tilde{\mathbf K}^r,\Sigma^r$ 的定义同第九节（四），只是 key 换成 $W_K^r\kappa_l+b_K^r$：

$$
\hat y^{\text{MAHV}}_n=\lambda\Big[\frac{\pi^\top\tilde q_n}{\sqrt{\tilde q_n^\top\Sigma^r\tilde q_n+10^{-5}}}+a_0\Big]+b_p
$$

$$
\pi=\tilde{\mathbf K}^{r\top}\operatorname{diag}(\gamma^r)\,A^{r\top}u_H\in\mathbb{R}^{D},\qquad a_0=(m^c\odot\beta^r)^\top A^{r\top}u_H+b^{r\top}u_H
$$

验证：同一个脚本。逐 token 写法对收缩式，检索向量的最大绝对误差 $6.7\times10^{-16}$，标量输出 $1.4\times10^{-15}$。逐 token 写法对上面的 $\pi,a_0$ 标量式，$4.4\times10^{-16}$。

### （四）两个输出头都有界

对固定的窗口和固定的参数：

1. **MAHV 读出有界，并且对 $\tilde q_n$ 的缩放近似不变。** 上式的分式是"向量在一个方向上的投影除以它的长度"，按柯西不等式不超过 $\sqrt{c}\thinspace \lVert m^c\odot\gamma^r\odot(A^{r\top}u_H)\rVert$，与 $\tilde q_n$ 无关。缩放不变只在 $\tilde q_n^\top\Sigma^r\tilde q_n\gg10^{-5}$ 时成立；$\tilde q_n$ 很小时分式趋于 0。脚本里随机取了 2000 组跨 9 个数量级的 $\tilde q$，都没有超过这个上界。
2. **直接头也有界。** $\bar q_n$ 是 LayerNorm 的输出，去掉偏置后长度不超过 $\sqrt D\thinspace \lVert\gamma_{\text{out}}\rVert_\infty$，所以 $\lvert w_d^\top\bar q_n\rvert\le\sqrt D\thinspace \lVert w_d\odot\gamma_{\text{out}}\rVert+\lvert w_d^\top\beta_{\text{out}}\rvert$。
3. **从 $x_t$ 到输出的每一条路都经过末端的 LayerNorm。** 两个输出头在 query 一侧的输入只有 $\bar q_n$。注入和读出里的分数标准化是另外加上去的归一化。

结论：**$f_\theta$ 是 $x_t$ 的有界函数，不含与 $x_t$ 成正比的项。** 这对各个实验臂意味着什么，见第十一节（六）。

## 十一、去噪器

代码：`casas/query_denoiser.py` 的 `QueryTowerDenoiser`。全部在 S 坐标里。

### （一）起点、路径、回归目标

$$
x_0=m^q\odot(\ell+\sigma_0\,\varepsilon),\qquad \varepsilon\sim\mathcal N(0,I)
$$

$$
x_t=(1-t)\,x_0+t\,\tilde y,\qquad t\sim\mathcal U[0,1)\ \text{，每个窗口一个}
$$

| 参数化（`param`） | 回归目标 $u$ |
|---|---|
| `velocity` | $u=\tilde y-x_0$ |
| `x1` | $u=\tilde y$ |

$\sigma_0=0.5$ 的单位是"这个设备在本窗口 context 里的标准差"。窗口内事件不足 2 条或读数恒定的设备 $\sigma=1$，这时噪声是 0.5 个训练期标准差（Z 坐标）。代码：`x0`（237–242）、`loss`（255–275）。

### （二）损失

$$
\mathcal L=\frac{1}{\lvert\mathcal V\rvert}\sum_{(b,n)\in\mathcal V}\Big(\sigma_{bn}\big[f_\theta(x_t,t;c)_{bn}-u_{bn}\big]\Big)^2
$$

$\mathcal V$ 是 batch 里全部有效 query。$\sigma_{bn}$ 不参与反向传播（`loss_space: fixed_train_z`）。代码：`loss`（276–279）。

**这个损失等于"隐含的终点预测"在 Z 坐标下的均方误差。** 因为 $y=\sigma\tilde y+\mu$，

$$
\sigma\,(f-u)=\hat y^{\text{impl}}-y,\qquad \hat y^{\text{impl}}=\begin{cases}\sigma\,(x_0+f)+\mu & \text{velocity}\\ \sigma\,f+\mu & \text{x1}\end{cases}
$$

这里的 $x_0$ 是训练时抽到的起点，$f$ 是在训练路径上的 $x_t$ 处算的。所以 $\hat y^{\text{impl}}$ 不是采样器给出的预测；两者只在 R5（$t=0$，一步，没有噪声）下相同。

三点后果：

1. 损失与指标在同一个单位里。
2. 每个 query 的权重是 $\sigma_{bn}^2$：context 里波动大的设备权重大。
3. 求平均是把 batch 里所有 query 合在一起，query 多的窗口权重大。

### （三）采样

对每个窗口抽 $R$ 份噪声，各自走 $K$ 步欧拉法，$t_k=k/K$：

$$
x^{(0)}=x_0,\qquad x^{(k+1)}=\begin{cases}x^{(k)}+\dfrac1K\,f_\theta\big(x^{(k)},t_k;c\big) & \text{velocity}\\[2mm] x^{(k)}+\dfrac{1}{K-k}\Big(f_\theta\big(x^{(k)},t_k;c\big)-x^{(k)}\Big) & \text{x1}\end{cases}
$$

还原并取均值：

$$
\hat y_{n,r}=x^{(K)}_{n,r}\,\sigma_n+\mu_n,\qquad \hat y_n=\frac1R\sum_{r=1}^{R}\hat y_{n,r}
$$

代码：`sample`（284–337）。采样必须在 `eval()` 下进行。`aggregate: mean`。

### （四）各实验臂的公式差异

基准是 `R1_last_velocity`。每个臂只有表里写的差异（配置差异已逐个 `diff` 核对）。各臂跑到了哪一步，见本小节末尾的第二张表。

| 臂 | 起点 $x_0$ | 回归目标 | 训练时的 $t$ | 测试 $R\times K$ | 验证 $R\times K$ | 其他 |
|---|---|---|---|---|---|---|
| `R1_last_velocity` | $\ell+0.5\varepsilon$ | $\tilde y-x_0$ | $\mathcal U[0,1)$ | 20×10 | 2×3，隔一个 batch 取一个 | — |
| `R2_last_x1` | $\ell+0.5\varepsilon$ | $\tilde y$ | $\mathcal U[0,1)$ | 20×10 | 同上 | — |
| `R3_noise_query_velocity` | $\varepsilon$ | $\tilde y-x_0$ | $\mathcal U[0,1)$ | 20×10 | 同上 | 中途被终止，没有测试结果 |
| `R4_noise_mid_velocity` | $\varepsilon$ | $\tilde y-x_0$ | $\mathcal U[0,1)$ | 20×10 | 同上 | query 嵌入 $e_n$ 不在输入处相加；每个查询塔块之后、注入之前加 $g_ie_n$，$g_i$ 是零初始化的标量。没有训练 |
| `R5_last_deterministic` | $\ell$ | $\tilde y$ | 恒为 0 | 1×1 | 1×1，全部 batch | — |
| `S300_R1_last_velocity` | 同 R1 | 同 R1 | 同 R1 | 同 R1 | 同 R1 | $T_{\text{span}}=300$ 秒 |
| `S300_R5_last_deterministic` | 同 R5 | 同 R5 | 同 R5 | 同 R5 | 同 R5 | $T_{\text{span}}=300$ 秒 |

R5 把上面的公式代进去就是一个确定性回归：

$$
\hat y_n=\sigma_n\,f_\theta(\ell,0;c)_n+\mu_n,\qquad \mathcal L=\frac{1}{\lvert\mathcal V\rvert}\sum\big(\hat y_n-y_n\big)^2
$$

另外两个不属于去噪器的参照臂（训练入口是 `train.py`，本文没有逐行核对它们的损失）：

| 臂 | 网络输入 | 预测（Z 坐标） |
|---|---|---|
| B（`R0_B_reference`） | $q^{(0)}_n=e_n$；没有 $x_t$、$\psi(t)$、历史标志和直接头 | $\hat y_n=\sigma_n\thinspace g_n+\mu_n$，$g_n=\hat y^{\text{MAHV}}_n$ |
| last_residual（`R0_last_residual`） | 同 B | $\hat y_n=z_{l^*(n)}+\sigma_n\thinspace g_n$ |

各臂的运行状态（来源：各自输出目录的 `progress.json`、`training_summary.json` 和队列状态文件）：

| 臂 | 训练到第几个 epoch | 最好的 epoch | 状态 | 数字从哪里来 |
|---|---|---|---|---|
| `R1_last_velocity` | 20 | 11 | 训练完成；训练后的导出没有完成（`progress.json` 停在 `exporting`） | `diag_eval.py` 用最好的 checkpoint 重新评估，`output/R1_last_velocity/diag/` |
| `R2_last_x1` | 16（早停） | 6 | 完成 | `training_summary.json`、`best_model_*_metrics.json` |
| `R3_noise_query_velocity` | 12（被终止，退出码 −15） | 10 | 没有导出 | 只有验证集的选模值 |
| `R4_noise_mid_velocity` | 没有训练 | — | 开训前检查没有通过（退出码 1），配置文件名带 `.skipped` | — |
| `R5_last_deterministic` | 20 | 19 | 完成 | 同 R2 |
| `S300_R1_last_velocity` | 18（上限 20，被停） | 11 | 没有导出 | `diag_eval.py` 用最好的 checkpoint 评估，`output/S300_*/diag/` |
| `S300_R5_last_deterministic` | 18（上限 20，被停） | 17 | 没有导出 | 同上 |

### （五）由公式直接得到的结论

1. **x1 参数化下，$K$ 步采样的最终输出只是最后一次网络调用的输出。** 取 $k=K-1$：

$$
x^{(K)}=f_\theta\big(x^{(K-1)},\tfrac{K-1}{K};c\big)
$$

   前面的步只决定最后一次调用的输入。实验：R2 在 hh103 上 $K$ 从 1 加到 10，误差单调变差（数字见 STATUS 第三节）。
2. **x1 参数化下，初始噪声在状态里的权重是 $(K-k)/K$。** 由递推 $x^{(k+1)}=\big(1-\tfrac{1}{K-k}\big)x^{(k)}+\tfrac{1}{K-k}f$ 得到。到最后一次调用时只剩 $1/K$，样本之间的差别主要来自网络对输入的敏感度。实验：R2 的 80% 区间覆盖率随 $K$ 增大而塌缩。
3. **Last 值到输出有没有恒等通路。** velocity：$x^{(K)}=x_0+\frac1K\sum_kf$，$x_0=\ell+\sigma_0\varepsilon$ 原样进入输出。last_residual：有，在输出端相加。x1 和 R5：没有，$\ell$ 只能经过 $w_x$、查询塔和有界的输出头影响结果。
4. **在"样本均值的均方误差"这个指标下，流模型相对确定性回归没有结构上的优势。**（推断）均方误差下最优的点预测是条件均值 $\mathbb E[y\mid c]$。确定性回归直接以它为目标；流模型的样本均值估计的是同一个量，还多了采样噪声和离散化误差。流模型能多给的是分布（区间、CRPS），不是更准的均值。实验与此一致：在验证集上 R5 与 R2 持平，R1 更差（数字和各自的采样预算见 STATUS 第三节）。

### （六）有界输出头对各臂的影响

（结构是已核对的；对实验现象的解释是推断。）

velocity 参数化下，最优的回归函数是

$$
f^*(x_t,t;c)=\mathbb E[\tilde y-x_0\mid x_t,c]=\frac{\mathbb E[\tilde y\mid x_t,c]-x_t}{1-t}
$$

它含有 $-x_t/(1-t)$。在 $t=0$ 时，$x_0$ 里的噪声与 $\tilde y$ 独立，上式就是 $\mathbb E[\tilde y\mid c]-x_0$：**对 $x_0$ 的斜率恰好是 $-1$。** 这一项的作用是把起点里的 $\ell+\sigma_0\varepsilon$ 减掉。

而第十节（四）说明 $f_\theta$ 不含与 $x_t$ 成正比的项，只能在有限范围内近似这条斜线。再加上 $w_x$ 的初始化标准差只有 0.01，训练开始时 $x_t$ 对 token 的改变不到 1%。

如果网络学不出这个 $-x_0$：一步采样的结果是 $x_0+f\approx\ell+\sigma_0\varepsilon+\text{偏移}$。对 $R$ 个样本求平均后，噪声的标准差降到 $\sigma_0/\sqrt R$（S 坐标下，$R=20$ 时 0.11，$R=10$ 时 0.16，$R=2$ 时 0.35），没有消失。剩下的是"Last 加一个偏移，再加一点残余噪声"。11-10 的诊断在 R1 上看到的正是这个形状。

由此还有一点：样本数 $R$ 不同的评估，残余噪声不一样大，不能直接比。残余噪声在 R1 的误差里占多少，估算见 STATUS 第四节（一）。

验证办法（未做）：取训练好的 R1，固定窗口，令 $x=\ell+\delta$，画 $f_\theta(x,0;c)$ 对 $\delta$ 的曲线，看斜率离 $-1$ 有多远。

对 x1 和 R5：目标 $\tilde y$ 本身没有上界（第五节（三）第 5 条），有界的输出头够不到那些很大的目标值。这一点的实际影响没有量过。

## 十二、训练与选模

代码：`train_denoiser.py`。

| 项 | 取值 | 代码位置 |
|---|---|---|
| 优化器 | `torch.optim.Adam`，学习率 $8\times10^{-6}$，`weight_decay` 0.05 | `main`（334–335） |
| 学习率调度 | `StepLR`，每 10 个 epoch 乘 0.1，按 epoch 走 | 336、364–365 |
| epoch 上限 | 20；验证指标连续 10 个 epoch 不改善就停 | 345、368–369 |
| 梯度裁剪 | 全局范数 1.0 | `train_epoch`（89） |
| batch、seed | 64；2 | 配置 |
| 初始化 | 从头训练；配置里禁止加载任何 checkpoint | `validate_config`（46–48） |
| 每个 epoch 的步数 | 约 3,455（221,114 个训练窗口 ÷ 64） | — |

三点要说明：

1. **这里的 weight decay 是耦合的 L2。** `Adam` 的 `weight_decay` 是把 $0.05\thinspace w$ 加到梯度上，再做 Adam 的归一化；它不是 AdamW。梯度裁剪只裁损失的梯度，$0.05\thinspace w$ 是裁剪之后加上去的，不受限制。配置里的 `optimizer.name` 没有被读取。
2. **训练开始时，绝大多数参数的损失梯度恰好是 0。** $A^{(1)},A^{(2)},A^r,b^r,w_d,b_d$ 都是零初始化，所以第 0 步的输出恒等于 $b_p$。此时损失梯度不为 0 的只有 $A^r,b^r$、$b_p$ 和 $w_d,b_d$；查询塔、两个注入、context 塔、所有嵌入的损失梯度都是 0，只受到 $0.05\thinspace w$ 这一项的作用。`preflight` 检查了名字以 `backbone.metadata_` 和 `direct_head.` 开头的两组参数的梯度之和不为 0（244–258）；$b_p$ 不在检查范围里。
3. **参数能走多远有上限。**（估计，没有实测）Adam 每步对每个参数的移动量大致不超过学习率。前 10 个 epoch 是 $8\times10^{-6}$，之后是 $8\times10^{-7}$。一个零初始化的权重 20 个 epoch 最多走 $3455\times10\times(8\times10^{-6}+8\times10^{-7})\approx0.30$。

选模：每个 epoch 结束后在验证集上采样，算合并 nRMSE（第十三节），严格变小就保存 `best_model.pt`。验证用缩减的预算（第十一节（四）的表）。缩减预算下的选模值是有偏的，方向随参数化不同：velocity 臂被 2 个样本的残余噪声抬高（第十一节（六）），x1 臂在步数少时偏好（第十一节（五）第 1 条）。所以选模值不能跨臂比较，也不等于完整预算下的验证指标。训练结束后载入最好的 checkpoint，用完整预算导出验证集和测试集。

随机数有四路：

1. 训练：全局种子 `control.seed` = 2。
2. 每个 epoch 的验证采样、训练后的验证集导出：`evaluation_seed` = 20261021。
3. 测试集导出、`context_zero`、3 步的那次评估：20261121（加 100）。
4. 任何一次评估里为算损失抽的噪声：该次评估的种子加 1。

评估时的 `context_zero` 诊断：把 $H$ 整个置零再采样。此时两个注入为 0，MAHV 读出退化成常数 $b_p$，输出只剩 $b_p+w_d^\top\bar q_n+b_d$，也就是只走查询塔的那条路。

## 十三、评估口径 P1

口径改变后，数字默认不可比；可以对照的例外要逐项写明理由（本节（四））。改口径要导师批准，并写决策记录（规范第五节（四））。

### （一）定义

| 项 | P1 的规定 |
|---|---|
| 名称 | 目标房屋训练期统计校准的留房屋评估 |
| 训练数据 | 五栋源房屋（hh101、102、104、105、106）的训练段，`multi_loo_hh103_d30_train.csv` |
| 验证数据（选模用） | 五栋源房屋的验证段，`multi_loo_hh103_d30_val.csv`。只含见过的房屋 |
| 测试数据 | hh103 的测试段，`single_hh103_d30_test.csv`（2013-06-04 到 06-08） |
| Z 坐标的统计量 | 源房屋的设备：源房屋训练段。**hh103 的设备：hh103 自己的训练段**（`single_hh103_d30_train.csv`，训练期最后 30 天） |
| 样本构造 | 第四节；$T_{\text{hist}}$ = 6 小时，$T_{\text{span}}$ = 30 分钟，$L$ = 2149，$N$ = 548，query 取最早的 |
| 评分对象 | 测试集每个窗口的每个有效 query |
| 主指标 | 合并 nRMSE，见下 |
| 采样设置 | 第十一节（四）的表；`evaluation_seed` 固定 |
| seed | 目前只有 seed = 2 的单次结果 |

规模：训练 221,114 个窗口；验证 33,739 个窗口、2,784,118 个 query；测试 2,311 个窗口、62,583 个 query。$T_{\text{span}}$ 不同就是不同的查询集合：S300 的数字不能与 30 分钟的数字直接比。

### （二）指标

对一组（窗口，query）对 $G$，在 Z 坐标里：

$$
\mathrm{nRMSE}_G=\sqrt{\frac{1}{\lvert G\rvert}\sum_{(b,n)\in G}\big(\hat y_{bn}-y_{bn}\big)^2}
$$

- "n" 的意思只是"在 Z 坐标里"，即每个设备的误差除以了它训练期的标准差。没有再除以别的量。
- 分组：全部（合并）；按房屋（设备名里冒号前的部分）；按设备。
- 同时输出原始单位的 RMSE、经验 CRPS、"80% 区间"的覆盖率和宽度。区间取 $R$ 个样本的 10% 和 90% 分位数，CRPS 也由这 $R$ 个样本估计，都在 Z 坐标里。
- 样本少时这两个量都有偏。区间偏窄：即使模型的分布完全正确，覆盖率也到不了 80%，按次序统计量估算大约是 72%（$R=20$）、66%（$R=10$）、27%（$R=2$）。CRPS 偏大，多出 $\mathbb E\lvert Y-Y'\rvert/(2R)$，这里 $Y,Y'$ 是从模型分布独立抽的两个样本（只在本条使用）。$R=1$ 时两者都退化。所以不同 $R$ 的覆盖率和 CRPS 不能直接比。
- 合并指标按 query 数加权，事件多的房屋、设备和时段权重大。

对一个 query 的 $R$ 个样本，按从小到大排成 $\hat y_{(1)}\le\dots\le\hat y_{(R)}$，经验 CRPS 是

$$
\widehat{\mathrm{CRPS}}=\frac1R\sum_{r=1}^{R}\lvert\hat y_{(r)}-y\rvert-\frac1{R^2}\sum_{r=1}^{R}(2r-R-1)\thinspace\hat y_{(r)}
$$

报告值是它在全部有效 query 上的平均。

代码：`train_denoiser.py` 的 `ForecastMetrics`（106–172）、`evaluate`（175–232）。

### （三）三个同批基线

三个基线都在与模型完全相同的 query 上计算，都在 Z 坐标里。

| 基线 | 预测 | 状态 |
|---|---|---|
| Last | $\hat y_n=z_{l^*(n)}$；没有历史时取 0 | 每次评估自动算（`last_nrmse`） |
| 设备均值常数 | $\hat y_n=0$，即该设备的训练期均值 | P1 下没有重算；可以从导出的预测文件直接算 |
| 均值收缩 | $\hat y_n=(1-\beta_{\text{shr}})\thinspace z_{l^*(n)}$，一个系数，**在源房屋验证集上**用最小二乘拟合 | 11-10 手工算过一次，没有落盘的脚本 |

均值收缩的系数只能在源房屋上拟合。在被评估的集合上拟合得到的数只能当上界，不能当基线。

### （四）与严格口径的差别

| 项 | 严格口径（9-23 定） | P1（10-3 起使用） |
|---|---|---|
| 模型能否用到 hh103 的读数统计 | 不能。hh103 训练段的逐设备统计量只用于离线评分，不进入任何模型 | 能。这组统计量进入 hh103 样本在推理时的固定标准化和还原；hh103 没有训练样本，所以不进任何训练损失 |
| 指标的分母 | hh103 自己训练段的逐设备标准差 | 相同 |
| 被评分的查询集合 | 62,583 个 query | 相同（两边导出的 `query_identity_hash` 一致） |
| 能否称"零样本" | 能 | 不能；准确的说法是"用目标房屋的无标签历史做了尺度校准" |
| 数字能否与另一个口径放在一起比 | — | Last 和常数基线可以对照；模型的数字不能直接比，因为模型拿到的信息不同 |

说明：两个口径的指标单位相同，差别在模型拿到了什么。对窗口内事件不少于 2 条且有波动的设备，模型的输入与这组统计量无关（第五节（三）第 1 条）。所以 P1 相对严格口径多给模型的，实际影响的是这几类 query 的输入尺度和还原：context 里这个设备不足 2 条事件、读数恒定（只按训练期单位减均值）或没有历史。

### （五）这个口径下已知的局限

1. hh103 的测试段只有 4 天、8 个被评分的设备、2,311 个窗口，而且窗口高度重叠。
2. 同一段测试数据已经被用来做了十轮以上的方法取舍，只能当开发集用。
3. 验证集不含没见过的房屋，选模选的是"在见过的房屋上好"的 checkpoint。
4. P1 是否经导师确认，没有记录。见 STATUS 第六节（五）。

### （六）诊断里用到的几个量

**分块。** 把 query 的时间范围按 $\Delta_{\text{blk}}$ = 300 秒切成 6 块。第 $n$ 个 query 属于第 $m_n$ 块（从 0 起）：

$$
m_n=\min\Big(\max\Big(\Big\lceil\frac{\tau_n-t_a}{\Delta_{\text{blk}}}\Big\rceil-1,\ 0\Big),\ 5\Big)
$$

**分块 rollout。** 依次预测第 $m=0,\dots,5$ 块。预测第 $m$ 块时，锚点移到 $t_a+m\Delta_{\text{blk}}$；context 是原来的 context 事件接上前面各块的 query 事件，只保留新锚点之前 $T_{\text{hist}}$ 以内、最新的 $L$ 条，仍然左侧补齐；query 只有本块的事件，移到序列开头。样本内标准化按新的 context 重算。接上去的读数有两种：

| 名称 | 前面块的读数用什么 |
|---|---|
| 自由 rollout | 模型自己对那些事件的预测（$R$ 个样本的均值） |
| 喂真值的 rollout | 那些事件的真值 |

对照的"一次预测"（结果文件里叫 `joint`）就是平时的做法。代码：`diag_rollout.py` 的 `block_index`、`build_block_batch`、`rollout`。

**用真值更新的 Last。** 对第 $m_n$ 块里的 query，如果同一窗口更早的块里有同一设备的 query，取其中最晚那一块的最后一个真值；否则取 context 里的 Last。它用到了未来的真值，只能当参照。代码：`diag_blocks.py`，从预测导出离线计算；它按 $\lfloor(\tau_n-t_a)/\Delta_{\text{blk}}\rfloor$ 分块，只在恰好落在块边界上的事件处与上式不同。

**按变化量分档和各档贡献。** 分档变量是 $\lvert y_n-\ell^{Z}_n\rvert$，$\ell^{Z}_n$ 是 Z 坐标里的 Last 值；Z 坐标的单位就是该设备训练期的标准差 $\sigma$。界限是 0.25 和 0.5，没有历史的 query 单列一档。第 $k$ 档对"模型减 Last 的合并均方误差之差"的贡献是

$$
\Delta_k=\frac1{\lvert G\rvert}\sum_{(b,n)\in G_k}\Big[(\hat y_{bn}-y_{bn})^2-(\ell^{Z}_{bn}-y_{bn})^2\Big]
$$

$G_k\subset G$ 是落在第 $k$ 档的 query。注意：分档变量就是 Last 自己的绝对误差，所以小变化档里 Last 的误差天然很小，这个分档只能描述输赢落在哪里，不能单独说明原因。分档的出处是 10-23 的诊断脚本，本地没有该脚本的代码，上式按它的结果表复述。

## 十四、已核对的实现事实与偏差

### （一）参数清单

按代码结构逐项手算，合计 43,682,172，与 `preflight` 报告的总数相同；每一行都由另一个核查者按构造函数独立重算过，全部一致。要说明的是，这个相等有一部分是凑出来的：$E=1536$ 最初是由总数反推的。独立的旁证有两个。生成脚本给出 $E=4\times384$（第七节（一））。`output/R0_B_reference/model_config.json` 记录 B 的可训练参数是 43,665,331，加上冻结的 8,200 和去噪器外壳的 8,641，正好是 43,682,172。`preflight` 的输出本身没有保存在结果目录里。

| 模块 | 参数量 | 形状绑定序列位置或长度 | 收到梯度 |
|---|---|---|---|
| TimeMixer 两个 PDM 块的季节混合 $A_j,B_j$ | 2 × 4,546,107 | 是 | 第 1 块有，第 2 块没有 |
| TimeMixer 两个 PDM 块的趋势混合 $C_j,D_j$ | 2 × 9,096,246 | 是 | 有 |
| TimeMixer 两个 PDM 块的 $W_a,W_b$ | 2 × 33,088 | 否 | 有 |
| TimeMixer PDM 块里没被调用的 LayerNorm | 256 | 否 | 没有 |
| TimeMixer `predict_layers`（第 0 层在被丢弃的解码器里执行，其余不执行；读出只读它的形状） | 2,209,536 | 是 | 没有 |
| TimeMixer 值嵌入 $w_v,b_v$ | 128 | 否 | 有 |
| TimeMixer 私有设备表（冻结，被共享嵌入取代） | 8,192 | 否 | 冻结 |
| TimeMixer `projection_layer` $w_p,b_p$ | 65 | 否 | 有 |
| TimeMixer 分类头（在被丢弃的解码器里执行）、`Normalize`（停用） | 65 + 8 | 否 | 没有 |
| 共享设备嵌入 $W_{\text{sem}}$ 与 LayerNorm | 98,432 | 否 | 有 |
| 共享时间编码器 | 6,784 | 否 | 有 |
| 查询塔两个 PDM 块 | 66,560 | 否 | 有 |
| 查询塔 $\mathrm{LN}_{\text{out}}$ | 128 | 否 | 有 |
| 两个注入的 $W_Q,W_K,W_O$ | 24,576 | 否 | 有 |
| 两个注入的 $A$ | 9,236,402 | 是 | 有 |
| 两个注入的 $\gamma,\beta$ | 8,596 | 是 | 有 |
| 读出的 $W_Q^r,b_Q^r,W_K^r,b_K^r$ | 8,320 | 否 | 有 |
| 读出的 $W_{\text{val}},b_{\text{val}}$ | 128 | 否 | 有 |
| 读出的 $A^r,b^r$ | 4,620,350 | 是 | 有 |
| 读出的 $\gamma^r,\beta^r$ | 4,298 | 是 | 有 |
| $r_q$ | 64 | 否 | 有 |
| 建了但不在前向路径上：`metadata_v_proj`、`context_role_emb`、`interaction_layer`、`pred_head` | 4,160 + 64 + 25,472 + 65 | 否 | 没有 |
| 去噪器外壳：$w_x,b_x$、$\psi$ 的 MLP、$E_{\text{flag}}$、$w_d,b_d$ | 8,641 | 否 | 有 |
| **合计** | **43,682,172** | | |

汇总：

- 形状绑定序列位置或长度的参数：43,363,888，占 99.27%。
- 从不收到梯度的参数：6,793,925，占 15.6%。其中 `predict_layers[0]` 和分类头每次 context 前向都被计算，结果丢弃；其余的只增加参数量和 checkpoint 的大小。
- `requires_grad` 为真的参数是 43,673,972 个（冻结的只有 8,200 个）。这个数里包含上一条那些不在损失路径上的参数。
- 真正被训练的 36,888,247 个参数里，36,608,245 个（99.24%）绑定序列位置；与位置无关的只有 280,002 个。

### （二）与序列位置或长度绑定的参数

| 参数 | 形状 | 依赖 |
|---|---|---|
| Context 塔的 $A_j,B_j,C_j,D_j$ 及其偏置 | 最大 $2149\times2149$ | `context_max_len` |
| 两个注入的 $A^{(i)}$、$\gamma^{(i)},\beta^{(i)}$ | $2149\times2149$、$2149$ | `context_max_len` |
| 读出的 $A^r,b^r,\gamma^r,\beta^r$ | $2149\times2149$、$2149$ | `context_max_len` |
| `predict_layers`（计算结果不被使用，但读出用它的形状做长度检查） | $548\times L_j$ | `context_max_len`、`timemixer_pred_len` |

位置 $l$ 的含义是"这栋房屋里第几新的事件"。它对应多久以前、哪个设备，取决于这栋房屋的传感器数量和事件密度。**这些参数是否损害跨房屋泛化，是未验证的假设。** 验证办法见 STATUS 第六节。

补充一点区别：三个零初始化的 $L\times L$ 矩阵（$A^{(1)},A^{(2)},A^r$）的输入和它们乘的 $H$ 在补齐位置都是 0，所以某一列只被"事件足够多、用到了那个位置"的窗口训练。Context 塔里的矩阵不是这样，补齐位置的 token 不为 0（第七节（六）第 3 条）。

### （三）不生效的配置键

下面这些键出现在配置文件里，但在去噪器这条线上不按名字的意思起作用。分四种情况：没有被读取；被代码里写死的值取代；只建出不在前向路径上的模块；只部分生效。改任何一个键之前，先确认代码真的读它。

注意第三种。改这类键不改变网络的函数形式，但会多建或少建模块。模块是按顺序建的，全局种子只设一次，所以在同一个种子下，后面建的参数的初始值和训练数据的顺序都会变，参数量和 checkpoint 的键也会变。

| 键 | 实际情况 |
|---|---|
| `model.context_layers`、`down_sampling_layers`、`down_sampling_window` | 写死在 `TimeMixer.__init__` 里（2、3、2），没有传入 |
| `model.moving_avg` | Context 塔里写死 25；查询塔的 PDM 块里分解结果没有被用 |
| `model.channel_independence` | Context 塔里写死 True；只有查询塔的 PDM 块读它 |
| `model.timemixer_denorm_mode` | `Normalize` 已停用，这个键没有作用 |
| `model.num_sensors` | 配置里是 1，运行时被改写成词表大小 119 |
| `model.query_mlp_hidden` | 部分生效。查询塔的块不用它；共享时间编码器的隐藏宽度是 `max(d_model, query_mlp_hidden)`（`dual_tower_model.py` 1787）。现在两者都是 64：调小不起作用，调到 64 以上会改变 $\phi$ 和参数量。它还决定没被使用的 `interaction_layer` 的前馈宽度 |
| `model.head_mode` | 只建出不用的模块：只影响不在前向路径上的 `pred_head` |
| `model.interaction_mode`、`attention_heads` | 只建出不用的模块：一个不在前向路径上的交叉注意力层 |
| `model.metadata_attn_concat_query` | 只在另一条分支里用到 |
| `model.dropout` | 这个键生效（0.25），但只作用于 TimeMixer 内部；时间编码器的 dropout 固定 0.1，查询塔、注入和读出里没有 dropout |
| `optimizer.name` | 没有被读取，优化器固定是 `Adam` |
| `loss.*` | 去噪器有自己的损失，不读这一节 |
| `control.run_lock`、`batch_size`、`data_name`、`model_name`、`subset`、`num_workers` | `train_denoiser.py` 不读；数据加载的线程数读的是 `dataset.num_workers` |
| `train.val_interval`、`tensorboard`；`checkpoint.save_best` | 不读 |
| `dataset.context_norm_min_events`、`context_norm_std_floor_ratio` | 逐设备标准化下不用 |
| `model.timemixer_decoder_scales` | 只选择被丢弃的那个解码器用哪些尺度 |
| `model.pred_len` | 这条线上只有一处相等检查读它；`predict_layers` 的大小取自 `timemixer_pred_len` |
| `query_config.count_delta` | 决定预测跨度的用法只在 `query_span_sec` 为空时出现（`_get_query_span`），现在不用；`_build_targets` 仍用它算 `target_count`，去噪器不读这个目标 |
| `experiment_note` | 备注，不被读取 |

反过来，有两个键名字像是别的结构留下的，实际是生效的：`model.query_mlp_layers`（查询塔的块数）和 `model.query_tower_mode`（块的类型）。

### （四）已知的实现问题

这些都没有修。按规范，口径相关的问题不能"顺手修掉"，要先登记再决定。

| 编号 | 问题 | 位置 |
|---|---|---|
| 1 | 锚点事件的读数不进 context，也不是目标 | `dataset.py` 640、660 |
| 2 | 长度 2149 是奇数，最新的事件不在粗尺度的输入里 | `timemixer.py` 404–418 |
| 3 | 补齐位置的 token 在 context 塔内部不为 0，PDM 块里没有掩码 | `timemixer.py` 875、228–256 |
| 4 | 相对时间除以本次调用的窗口内最大值；context 侧和 query 侧的尺度不同；query 侧的尺度取自未来的 query 集合 | `time_features.py` 114–132 |
| 5 | 16 个随机频率约 $\mathcal N(0,0.01^2)$ 弧度每小时，在 30 分钟的跨度上几乎是常数 | `time_features.py` 50、143–145 |
| 6 | 样本设备标准化的三种情形没有标志；读数恒定的设备 $\tilde v$ 与补齐位同为 0 | `sample_device_normalization.py` 38–45 |
| 7 | Context 和 query 超长时静默截断 | `dataset.py` 696–697、728–730 |
| 8 | 查询塔 PDM 块：分解没用上、残差翻倍、上采样不看掩码 | `dual_tower_model.py` 756–807 |
| 9 | $\psi(t)$ 在第 1 个块前被加了两次 | `query_denoiser.py` 213、220 |
| 10 | TimeMixer 自带的解码器每次 context 前向都运行（含两个损失和 4 次 `.item()`，并读 `src/config.yml`），结果被丢弃 | `timemixer.py` 806–825、917–955 |
| 11 | `timemixer.py` 先从项目根目录的**上一级**找；语义嵌入是写死的服务器绝对路径；`timemixer.py` 导入时还会读第二个配置文件 `src/config.yml`（`model_debug`、`loss_type`），`loss_type` 不是 `mse` 或 `mae` 时每次前向都会报错 | `dual_tower_model.py` 142–162；`timemixer.py` 5、279、946–954；配置 |
| 12 | R1、R2 选模时验证 batch 隔一个取一个（第 1、3、5 个，依此类推），预算是 2×3；R5 看全部。选模口径在臂之间不一致 | `train_denoiser.py` 302–303、348 |
| 13 | 两个都叫 `train_mse` 的量含义不同：训练 epoch 的在 train 模式下算，验证的在 eval 模式下用固定噪声算 | `train_denoiser.py` 101、168 |
| 14 | 中间快照的标签按 $\operatorname{round}(tK)$ 取步；$K=3$ 时标着"t=0.80"的其实是 $t=2/3$；$K=5$ 时"t=0.80"和"t=0.90"落在同一步 | `query_denoiser.py` 301–302 |
| 15 | 训练结束时的 `context_zero` 用一半的样本数，`--evaluate` 路径用全部 | `train_denoiser.py` 322–323、379–381 |
| 16 | 运行目录里不保存代码版本和环境；checkpoint 里没有优化器、调度器和随机数的状态，配置检查也禁止加载 checkpoint，不能续训 | `train_denoiser.py` 326–333、359–361 |
| 17 | `tests/test_queue.py` 引用了不存在的 `queue_after_b.py`；`tests/test_denoiser.py` 只匹配 `R[1-5]_*.yml`，S300 的配置不在测试范围里；`diag_blocks.py` 写死 1800 秒 | `tests/`、根目录 |
| 18 | 原始读数里的 NaN 被替换成 0；算逐设备统计量时也这样替换 | `dataset.py` 421；`data_module.py` 153 |
| 19 | 设备编号在 context 塔里被截到 127 以内；词表 119，现在不触发 | `dual_tower_model.py` 876 |
| 20 | （已修复）提交 `2d68bc8` 在仓库内运行时会加载仓库根目录的旧 `src/model/timemixer.py`，关闭内部归一化的开关不起作用，`tests/test_denoiser.py` 有 7 项失败。2026-12-03 已修复：改为先查 `Two-tower/src`。修复后仓库内 `tests/test_denoiser.py` 15 项通过。原实验目录不受影响 | `dual_tower_model.py` 的 `_load_src_timemixer_class`（现在先查 `parents[2]/src`） |

关于第 4、5 条的准确说法：query 的 token 不是完全不知道"多少秒之后"。日相位和周相位用的是绝对时间：30 分钟在日相位上对应约 0.13 弧度，在周相位上约 0.019 弧度。16 个随机频率的正弦特征没有除以 $\rho$，是唯一尺度固定的时距特征，但在 30 分钟处幅度只有约 0.005。其余的时距特征都除以了本次调用的最大值。准确的表述是：**"多少秒之后"没有一个幅度够大、尺度固定的特征，只能间接恢复。**

### （五）待核对的优化问题

这些是从代码推出来的担心，没有用训练日志或 checkpoint 验证过。在把"模型赢不了 Last"当成结构上的结论之前，应当先核对。

1. **零初始化的模块走了多远。** 上限约 0.30（第十二节）。应从 checkpoint 里读出 $A^{(i)},A^r,w_d,w_x$ 的范数，与初始化值对比。
2. **weight decay 是否压过了损失梯度。** 对任何"损失梯度小于 $0.05\lvert w\rvert$"的权重，Adam 的更新方向由衰减项决定，权重以大约每步一个学习率的速度向 0 走。Context 塔里的稠密矩阵是默认初始化，初始值的范围从 $\pm0.02$（输入宽度 2149）到 $\pm0.06$（输入宽度 268），衰减项约 $10^{-3}$ 到 $3\times10^{-3}$。应当按参数组记录"梯度范数"和"$0.05\times$权重范数"。
3. **$x_t$ 的通路。** $w_x$ 初始标准差 0.01，而设备嵌入和时间嵌入是 LayerNorm 的输出，范数约 8。应当在训练好的模型上量 $\partial f/\partial x_t$。

这三项都只需要 CPU 和已有的 checkpoint。

## 十五、与旧结构的差异、last value 的用法

"旧结构"指 B（`R0_B_reference`）：双塔加 MAHV 读出，直接回归目标。

### （一）去噪器相对 B 改了什么

| 位置 | B | 查询塔去噪器 |
|---|---|---|
| 查询塔的输入 token | $e_n$ | $w_xx_{t,n}+b_x+\psi(t)+e_n+E_{\text{flag}}[h_n]$ |
| 进每个块之前 | 不加东西 | 再加一次 $\psi(t)$ |
| 两个块、两次注入、末端 LayerNorm | 相同 | 相同 |
| 输出 | $\hat y^{\text{MAHV}}_n$ | $\hat y^{\text{MAHV}}_n+w_d^\top\bar q_n+b_d$ |
| 新增参数 | — | 8,641 个 |
| 一次预测调用网络的次数 | 1 | $R\times K$（Context 塔仍只算 1 次） |
| 预测 | $\sigma g+\mu$ | 第十一节（三） |

新增的模块不都从零开始：$w_d,b_d=0$；$w_x$ 的标准差 0.01；$E_{\text{flag}}$ 的标准差 0.02；$\psi$ 的 MLP 是默认初始化，不接近 0。所以第 0 步时查询塔内部的状态与 B 不同，相同的只有网络的输出（都是 $b_p$）。

### （二）Last 值在各个做法里怎么用

| 做法 | Last 值在哪里进入 | Last 到输出有没有恒等通路 |
|---|---|---|
| B | 不用。网络只能从 $H$ 里自己检索 | 没有 |
| last_residual（10-10 那一轮） | 输出端：$\hat y=z_{l^*}+\sigma g$ | 有 |
| 分类门控（10-10 那一轮） | 输出端的硬选择：分类头判断"不变"就输出 Last，否则输出回归值 | 有（被选中时） |
| R1（去噪器，velocity） | 流的起点：$x_0=\ell+\sigma_0\varepsilon$，网络回归 $\tilde y-x_0$ | 有，$x_0$ 原样进入 $x^{(K)}$；但带着噪声 |
| R2（去噪器，x1） | 流的起点，同 R1；网络回归 $\tilde y$ | 没有 |
| R5（确定性） | 输入值：$x=\ell$，$t=0$，一步 | 没有 |

两点补充：

1. **$\sigma_0>0$ 时，干净的 $\ell$ 从来不是网络的直接输入。** 网络看到的是 $x_t$，里面混着噪声和（训练时的）目标。要用干净的 Last，只能靠检索从 $H$ 里找回来。
2. **历史标志 $h_n$ 只区分"有没有"。** 没有历史时 $\ell=0$，在 S 坐标里它也是"本窗口均值"的值，所以需要这个标志来区分。

## 十六、公式—代码对照表

路径相对 `src/`。

| 内容 | 本文位置 | 文件 | 类或函数（行号） |
|---|---|---|---|
| 锚点集合 | 四（二） | `casas/dataset.py` | `_build_anchor_indices`（584–627） |
| Context 构造 | 四（三） | `casas/dataset.py` | `_build_context`（654–706） |
| Query 与目标 | 四（四） | `casas/dataset.py` | `_future_event_indices`（638–652）、`_build_queries`（708–750）、`_build_targets`（752–821） |
| 固定训练期标准化 | 五（一） | `casas/data_module.py` | `_compute_value_stats_by_sensor`（145–163） |
| 样本设备标准化 | 五（二） | `casas/sample_device_normalization.py` | `normalize_context`（18–48） |
| Last 值 | 六 | `casas/last_prediction.py` | `query_last`（12–43） |
| 补齐 | 四（三）（四） | `casas/single_device_dataset.py`、`casas/dataset.py`、`casas/data_module.py` | `build_single_device_collate_fn`（327–389）、`casas_collate_fn`（824 行起）、`build_event_query_collate_fn`（23–67） |
| 设备文本向量的生成 | 七（一） | `build_semantic_device_embeddings.py` | 脚本主体（88–208） |
| 设备嵌入 | 七（一） | `casas/dual_tower_model.py` | `SharedDeviceEmbedding`（431–527） |
| 时间嵌入 | 七（一） | `casas/time_features.py` | `TimeFeatureEncoder`（39–68、110–157） |
| 多尺度输入 token | 七（二） | `model/timemixer.py` | `__multi_scale_process_inputs`（387–422）、`_multi_scale_process_token_embeddings`（565–594）、`forward`（857–902） |
| Context 塔的 PDM 块 | 七（三） | `model/timemixer.py` | `PastDecomposableMixing.forward`（228–256） |
| Context 塔的输出 | 七（五） | `casas/dual_tower_model.py` | `TimeMixerContextBackbone.forward`（880–934） |
| Query 嵌入 | 八（一） | `casas/dual_tower_model.py` | `embed_queries`（1341–1399） |
| 每个窗口只算一次的条件 | 五（二）、六、七、八（一） | `casas/query_denoiser.py` | `encode`（157–198） |
| 流时间嵌入 | 八（二） | `casas/query_denoiser.py` | `time_embedding`（201–203） |
| 去噪网络的输入与循环 | 八（二）（三） | `casas/query_denoiser.py` | `denoise`（205–234） |
| 查询塔的 PDM 块 | 八（四） | `casas/dual_tower_model.py` | `PastDecomposableMixingBlock`（704–814） |
| 分数标准化 | 九（一） | `casas/dual_tower_model.py` | `_masked_score_zscore`（329–354） |
| 注入 | 九（二） | `casas/dual_tower_model.py` | `MidLayerRetrievalInjection`（1470–1521） |
| 读出的 key | 十（一） | `casas/dual_tower_model.py` | `_metadata_context_repr`（2722–2746） |
| 读出的权重 | 十（一） | `casas/dual_tower_model.py` | `_metadata_attention_temporal_weight`（2775–2832） |
| 读出与直接头 | 十（一）（二） | `casas/dual_tower_model.py`、`casas/query_denoiser.py` | MAHV 分支（3089–3115）；`denoise`（226–234） |
| 起点、目标的标准化、损失 | 十一（一）（二） | `casas/query_denoiser.py` | `x0`（237–242）、`normalize_target`（245–253）、`loss`（255–282） |
| 采样与还原 | 十一（三） | `casas/query_denoiser.py` | `sample`（284–337） |
| 训练循环与选模 | 十二 | `train_denoiser.py` | `train_epoch`（75–103）、`main`（285–396） |
| 指标 | 十三（二） | `train_denoiser.py` | `ForecastMetrics`（106–172）、`evaluate`（175–232） |
| 分块 rollout 与用真值更新的 Last | 十三（六） | `diag_rollout.py`、`diag_blocks.py`（在代码根目录） | `block_index`、`build_block_batch`、`rollout` |
| 配置约束、建模型 | 十二 | `train_denoiser.py` | `validate_config`（39–65）、`build_model`（68–72，在这里把 `num_sensors` 改写成 119） |
| 收缩式的数值验证 | 九（四）、十（三） | `scripts/check_linear_form.py`（本文档包） | — |

## 十七、缩写表

| 缩写 | 全称 | 含义 |
|---|---|---|
| CASAS | Center for Advanced Studies in Adaptive Systems | 数据来源；hh101 到 hh106 是其中六栋单人住宅 |
| LOO | leave-one-house-out | 留一栋房屋做测试 |
| LS | light sensor | 光照传感器，设备名如 `hh103:LS002` |
| PDM | past decomposable mixing | TimeMixer 的编码块 |
| MAHV | metadata attention hypernetwork | 用元数据做 key、为每个 query 生成一组对 context 位置的读出权重 |
| LN | layer normalization | 层归一化 |
| FM | flow matching | 流匹配 |
| nRMSE | normalized root mean squared error | Z 坐标下的均方根误差，定义见第十三节（二） |
| CRPS | continuous ranked probability score | 连续分级概率评分 |
| RFF | random Fourier features | 时间编码里的随机频率正弦特征 |
| Z 坐标 | — | 固定训练期逐设备标准化后的读数 |
| S 坐标 | — | 在 Z 坐标上再做样本内逐设备标准化后的读数 |
| P1 | — | 当前评估口径，定义见第十三节 |
| B | — | 基准结构：双塔加 MAHV 读出，直接回归 |
| R1、R2、R5、S300 | — | 实验臂代号，定义见第十一节（四） |
| Last | — | 取同一设备最近一次读数的基线，定义见第六节 |

## 十八、单序列去噪器

2026-12-16 起的新结构，来自导师 12 月组会的要求。取舍和验证步骤见 [改动说明](../experiments/joint_denoiser_20261216/CHANGE_PROPOSAL.md)。代码：`casas/joint_denoiser.py`。任务、数据、Z 坐标、口径 P1 都不变；第七到第十节（双塔、注入、读出）在这条线上不使用。

### （一）坐标

与第五节（二）相同，只把标准差的下限从 $10^{-5}$ 换成 $\sigma_{\min}=0.1$，并且方差为 0 的设备也用这个下限：

$$
\sigma^+_{b,d}=\begin{cases}1 & n_{b,d}\lt 2\\ \max(\hat\sigma_{b,d},\ \sigma_{\min}) & n_{b,d}\ge 2\end{cases},\qquad
\tilde v_l=\frac{z_l-\mu_{b,d_l}}{\sigma^+_{b,d_l}},\qquad \tilde y_n=\frac{y_n-\kappa_n}{\sigma^+_n}
$$

$\kappa_n$ 是目标的中心：默认取 $\mu_n$；`target_center: last` 时取 Last 值 $z_{l^*(n)}$，没有历史时仍取 $\mu_n$。代码：`normalize_context(..., std_floor)`、`JointDenoiser.encode`。

### （二）token 与序列

$$
c_l=w_v\tilde v_l+b_v+E_{\text{dev}}(d_l)+P(\tau_l)+r_c,\qquad
q_n=w_xx_{t,n}+b_x+E_{\text{dev}}(d_n)+P(\tau_n)+r_q+E_{\text{flag}}[h_n]
$$

$$
S^{(0)}=[\,c_1,\dots,c_L,\ q_1,\dots,q_N\,]\in\mathbb{R}^{(L+N)\times D},\qquad
t_i=\begin{cases}1 & i\in\text{context}\\ t & i\in\text{query}\end{cases}
$$

$E_{\text{dev}}$ 与第七节（一）相同。$P(\tau)$ 是一天和一周两个相位的正弦、余弦经过一个线性层。代码：`JointDenoiser.encode`、`phase`。

`level_input: true`（只有 `joint_noise_level` 打开）时，query token 再加一项：

$$
q_n\leftarrow q_n+W_\ell\,[\,\mu_n,\ \log\sigma^+_n\,]^\top,\qquad W_\ell\in\mathbb{R}^{D\times 2}
$$

这里的 $\mu_n$ 始终是窗口内的设备均值，与 $\kappa_n$ 怎么取无关。

### （三）Transformer 块

$\mathrm{role}(i)$ 是 context 或 query，两种角色各有一个零初始化的线性层；其余参数共用。$\psi(t)$ 是流时间嵌入，末尾带 SiLU。

$$
(s_1,g_1,a_1,s_2,g_2,a_2)_i=\mathrm{Linear}^{(j)}_{\mathrm{role}(i)}\big(\psi(t_i)\big)
$$

$$
S\leftarrow S+a_1\odot\mathrm{Attn}\big(\mathrm{LN}(S)\odot(1+s_1)+g_1\big),\qquad
S\leftarrow S+a_2\odot\mathrm{FFN}\big(\mathrm{LN}(S)\odot(1+s_2)+g_2\big)
$$

$\mathrm{Attn}$ 是 softmax 多头注意力，只屏蔽补齐位。每个头的第 $r$ 对通道按角度 $\omega_r(\tau_i-t_a)$ 旋转 Q 和 K：

$$
\omega_r=\frac{2\pi}{T_r},\qquad T_r=T_{\min}\Big(\frac{T_{\max}}{T_{\min}}\Big)^{r/(D/2H-1)},\qquad T_{\min}=60\ \text{秒},\ T_{\max}=86400\ \text{秒}
$$

代码：`JointBlock`、`rotate`。

### （四）输出、损失、采样

$$
f_\theta(x_t,t;\mathcal C)_n=w_o^\top\Big(\mathrm{LN}(S^{(J)}_{L+n})\odot(1+s_o)+g_o\Big)+b_o
$$

损失和欧拉采样与第十一节（二）（三）是同一份代码（`FlowDenoiser.loss`、`FlowDenoiser.sample`），只把 $\sigma_n$ 换成 $\sigma^+_n$。

| 臂 | 起点 $x_0$ | 流时间 | 网络目标 | 中心 $\kappa_n$ |
|---|---|---|---|---|
| `joint_noise` | $\varepsilon\sim\mathcal N(0,I)$ | $t\sim U[0,1)$ | $\tilde y-\varepsilon$ | $\mu_n$ |
| `joint_det` | $0$ | $t=0$ | $\tilde y$ | $\mu_n$ |
| `joint_noise_dlast` | $\varepsilon\sim\mathcal N(0,I)$ | $t\sim U[0,1)$ | $\tilde y-\varepsilon$ | $z_{l^*(n)}$ |
| `joint_noise_level` | $\varepsilon\sim\mathcal N(0,I)$ | $t\sim U[0,1)$ | $\tilde y-\varepsilon$ | $\mu_n$（另加水平输入，见（二）） |

### （五）由结构直接得到的事实

1. **没有绑定序列位置或长度的参数。** 调换 context 事件的存放顺序、改变补齐的长度或方向，输出不变（`tests/test_joint_denoiser.py`）。
2. **参数量。** $D=128$、$J=4$、4 个头时是 1,840,129 个（`joint_noise_level` 多 256 个），其中 196,608 个是设备文本向量的投影。
3. **第 0 步。** 输出头零初始化，所以 `joint_det` 第 0 步的预测等于 $\kappa_n$。
4. **第五节（三）第 4 条在这里同样成立**：网络不知道 $\mu$ 和 $\sigma^+$。`joint_noise_dlast` 也不例外。`joint_noise_level` 是唯一的例外。
5. **欧拉步数少会让样本分布变窄。** 设条件分布是 $\mathcal N(m,s^2)$，速度完全正确，均匀走 $K$ 步，样本均值等于 $m$，样本标准差与真值之比是
   $$
   \rho_K(s)=\frac1s\prod_{k=0}^{K-1}\Big(1+\frac1K\cdot\frac{t_ks^2-(1-t_k)}{(1-t_k)^2+t_k^2s^2}\Big),\qquad t_k=\frac kK
   $$
   $s=0.2$ 时 $\rho_{10}=0.77$，$\rho_{20}=0.88$，$\rho_{100}=0.98$；$s=0.6$ 时分别是 0.87、0.93、0.99。数值验证：`experiments/joint_denoiser_20261216/synthetic_check.py` 训练出的小模型与此接近。所以 nRMSE 可以用较少的步数，CRPS 和覆盖率要用较多的步数。

## 修订记录

| 日期 | 内容 |
|---|---|
| 2026-12-03 | 第一版。由 11-09 的 Claude 文档《查询塔去噪器 Formulation》扩写，补上数据构造、context 塔、参数清单、评估口径和实现偏差；注入和读出的矩阵写法、收缩式重新对照代码核过 |
| 2026-12-03 | 交叉核查后修订。改正：第十三节（四）两个口径的指标分母其实相同；有事件的设备是 112 个，hh103 是 8 个；读出与注入的差别是五处；各臂的运行状态。补充：网络调用次数、解码器实际执行了什么、覆盖率与 CRPS 在样本少时的偏差、选模值的偏差、四路随机数。验证脚本扩展到完整输出 |
| 2026-12-03 | 第二轮核查后修订。改正：P1 多给模型的不包括损失权重；`predict_layers[0]` 算两遍；query 固定长度补齐的函数；`count_delta` 的用法。补充：R4 的定义、经验 CRPS、分块 rollout、用真值更新的 Last、分档贡献。与已有时序扩散工作的区别还没有并入本套文档 |
| 2026-12-16 | 加第十八节（单序列去噪器）。第五节（三）加第 4 条：模型看不到被归一化去掉的均值和标准差 |
| 2026-12-16 | 第十八节加第四个臂 `joint_noise_level` 的水平输入 |
