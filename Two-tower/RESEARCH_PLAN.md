# 研究定位、Claims 与实验计划

> 最后更新：2026-07-04
> 用途：沉淀论文定位 / claims / story / 实验计划 / 关键结果，防止上下文遗失。
> 维护方式：每次新增实验或结论后更新对应章节，并在文末"更新记录"追加一行。

---

## 一、定位（一句话）

**面向异步异构传感器流的 query-based any-device any-time 预测方法论。**

- 输入：混合多设备的 (device, time, value) event token 序列（不重采样、不对齐网格）。
- 输出：对任意 (device, time) query 的值预测；输出维度不绑定设备数量与预测步数。
- 核心机制：**Context-Layout-Aware HyperNetwork（MAH, metadata_attention_hypernetwork）**——
  query 对 context 的 metadata（device embedding + relative time embedding）做 attention，
  将 attention score 向量经 `Linear(LayerNorm(a_q))` 直接映射为对 `context_hidden` 的投影权重（direct-score 变体，当前最优）。
- Intro 结尾式总结："我们提出一个 query-based 框架，将异步异构传感器流的预测统一为任意 (device, time) 查询问题，
  通过 context-layout-aware hypernetwork 即时生成随输入布局自适应的解码权重，
  单一模型无需重训即可覆盖单设备到多设备的全部预测口径，并可跨房屋联合训练。"

### 架构措辞：two-tower 怎么提（2026-07-04 决定）

- **可以说 dual-tower**，架构事实成立：context tower 编码事件流全程不看 query，query tower 编码 (device, time) 不看 context，交互只发生在最后的解码层（MAH 属于塔顶 late interaction，未破坏两塔解耦）。
- 实质好处绑定 Claim 2 写：context 表示 query-independent，一个 anchor 编码一次、任意多 query 复用，这是 any-device any-time 接口便宜、C1/C2/C3 免重训的结构基础。
- 限定 1：检索意义上严格的 two-tower 隐含点积 late interaction（可建 ANN 索引）；我们的交互更重（metadata attention → hypernetwork 权重 → 加权组合），严格说属于 "late interaction" 家族。不要 claim 可索引等点积塔特有好处。
- 限定 2：用作架构描述词，不作框架命名/主卖点（避免 novelty 被锚定为 "bi-encoder + 新头"）。推荐句式："a dual-tower design that decouples context encoding from query encoding, with a lightweight layout-aware hypernetwork as the late interaction"。
- query tower 很轻（embedding + MLP / identity），行文别暗示两塔对称等重。

## 二、五条 Claims（对比对象 / 说法 / 证据现状）

### Claim 1：原生建模异步 event 流，不需要重采样
- 对比对象：规则网格模型（PatchTST、iTransformer、DLinear、原版 TimeMixer）。
- 说法：网格模型要求固定采样率对齐序列；event 流重采样要么丢事件、要么产生巨大稀疏网格。我们直接吃 event token。
- 证据现状：**零外部证据，P0 最优先。** 需要：重采样+网格模型 baseline、ISMTS baseline（GRU-D/mTAN/SeFT/Raindrop 选 2-3）、persistence/EMA 朴素基线、设备 event 间隔分布统计图。
- 风险：这是 motivation 的地基，没有外部 baseline 前不要写成主贡献。

### Claim 2：query 式解码——train once，任意输入×输出口径一个接口
- 对比对象：固定 horizon / 固定输出通道的 forecaster；多数 ISMTS 方法（固定通道集分类或固定 horizon 预测）。
- 说法：预测 = 给定 (device, time) query 输出该值；一次 M2M 训练免重训覆盖 **2×2 口径矩阵**
  （input {单设备, 多设备} × output {单设备, 多设备}）：C1 单→单、C2 多→单、C3 多→多、C4 单→多。
  论文建议画成 "one checkpoint, four regimes" 矩阵图，单输出格附 ST specialist 对照。
- 证据现状：4 格已有 3 格（C1 0.5962 / C2 0.6227 / C3 0.5412）。
  **headline：两个单输出格里免重训模型均胜过逐设备专门训练的 ST（C1: 0.5962 vs 0.6230；C2: 0.6227 vs 0.6318）——"一个 checkpoint ≥ 16 个 specialist"。**
  C4 待补：`crosstest_eval.py --context-sensors LSxxx --query-sensors all`，16 条 eval-only 命令，无需改代码。
- **口径陷阱（2026-07-04 实测，见 4.6#8）：当前 C3 数值与 C2 不可直接比。**
  query 间无交互 ⇒ 同 (context,query) 对预测逐位相同，C2/C3 精度上本是同一事物的两种切法；
  但现行 C3 沿用训练构造（union first-16 截断），其点集是 C2 的偏近端子集
  （覆盖 49%，每设备中位 horizon 约减半，>900s 点 15% vs 34%），15/16 设备 C3 RMSE 更低（至 −28%）。
  **C3 0.5412 < C2 0.6227 反映采样偏易，不是"多到多更强"。**
  修法：C2/C3 共用同一样本集（eval 按设备取全量窗内事件，不做 union 截断），或待网格协议统一 query 集；
  届时 C3 精度列 ≡ C2，C3 的独立叙事改为"一次前向同时出全部设备"的使用形态/吞吐。
- 诚实性红线：
  - 多→单与多→多是同一 forward 不同 query 集，"架构上支持"trivially true；有信息量的说法是"免重训 + 精度不塌/胜过 specialist"，主打实证。
  - 精度上有信息量的轴只有两条：context 覆盖（单设备流 vs 全屋流）× 查询目标（本设备 vs 跨设备）；
    2×2 矩阵图保留为"使用形态枚举"，但精度对比只在 C1 vs C2（含 ST 对照）与 C4 上做文章。
  - 对比分对象：网格多变量模型 M2M 训练后也能只读一个输出通道（多→单不稀奇），但其输入通道维度固定、缺设备须插补或重训——**input 轴任意子集（缺设备=少 token）才是对网格模型的真差异**；SeFT/mTAN 等 set-based ISMTS input 侧也容忍缺失，对它们差异化落在 any-time query 解码 + 免重训跨口径。
  - C4 本质难（单设备历史预测其他设备），讲法是 graceful degradation / partial observability（传感器掉线、冷启动部署），不要讲成"单到多也很准"。
- 措辞注意：mTAN 也能在任意时间点 attention 插值，要强调"预测未来事件值 + 设备身份条件化 + 免重训跨口径"，不要 claim "首个任意时间查询"。
- 延伸：2×2 只是四个角，接口真正覆盖"任意 context 子集 → 任意 query 集合"连续统；P1 设备 dropout 是 input 轴扫描（C4 = 移除 15/16 的极端点）；可选 16×16 设备可预测性矩阵（对角线=C1），兼作可解释性素材。

### Claim 3：context-layout-aware 权重生成，无手工空间先验
- 对比对象：(a) 需要预定义邻接图的 spatio-temporal GNN；(b) 自家 RoomMasked（固定房间分组 × 时间 bin slot）。
- 说法：投影权重由 query 对 context metadata 的 attention 即时生成，自动适应每次输入的设备构成与时间布局；换房子零配置。
- 证据现状：**内部消融已有。** macro 下 RoomMasked C3 略好（0.5387 vs 0.5412）但 C1 崩（0.7532 vs 0.5962）；
  换 pooled 主指标后 C3 也是 MAH 更好（0.5140 vs 0.5367），"手工 slot 无净收益"论点更干净。
- 待补：测试时随机移除 k 个 context 设备的鲁棒性实验（预期 MAH 平滑退化、RoomMasked 明显掉）。
- 待补（mentor 建议，定位=展示/分析非核心）：混房 context 注入测试——把两房事件倒进同一 context，
  看各房预测是否不掉点 + attention 是否忽略外房设备；与设备移除实验合成"删除+注入"完整鲁棒性轴。

### Claim 4：跨房屋可扩展
- 对比对象：单场景训练方法；小心 Moirai 等 any-variate 基础模型（它们是规则采样序列，不是异步 event 流——related work 主动写清）。
- 说法（当前可写）：多房联合训练互不伤害（两房各降幅 <1.3%）。
- 说法（待实验后）：目标房数据稀缺时联合训练有增益；新房少样本适应。
- 证据现状：hh104+hh105 联合结果支持前半句。**做完 P1 前不要写 transfer/generalization 字样。**
- 注意：device embedding 按 vocab 查表，新房零样本进不来，claim 严格限定为 joint training。

### Claim 5：异构流的公平评价协议
- 对比对象：直接用 pooled raw RMSE 的工作。
- 说法：设备 scale 差异使 raw RMSE 被大 scale 设备主导；提出 per-device 归一化 macro RMSE + horizon 等频分层汇报（测试集前 1 分钟占 1/6 预测点，均值指标被近 anchor 样本主导）。
- 证据现状：**已全部有**，写出来即贡献。

### 不要犯的错
- 不要 claim "多到多别人做不了"——网格多变量模型本来就 M2M；独特性 = "异步 event 流 + 任意 query" 组合，全文带上这两个限定词。
- 没有外部 baseline 前不把 Claim 1 写成主贡献。
- 目前只有 LS 光照单一 modality，"heterogeneous" 指设备间 scale/频率异构，措辞别暗示多模态（除非后续加温度/motion）。
  补强路径（2026-07-04 定）：(a) motion/ambient/door 作 context-only 输入（P1，优先——独有能力且可能提精度）；
  (b) 温度设备加入 query 目标成真双模态（协议 v2，分族事件量阈值）。选 LS 起步不损 novelty：
  数值回归任务天然圈定数值通道（PhysioNet 工作同理），CASAS 全设备工作均为分类/next-event 而非数值回归。
- headline 结果多为 seed2 单 seed，主表必须补 3 seeds。

## 三、Story 叙事结构（Intro 流程）

1. 问题：智能家居等场景的传感器流是异步、事件驱动、设备集合可变的；预测需求是"任意设备任意时刻"。
2. 现有方法缺口：网格模型需重采样（丢信息/稀疏爆炸）；ISMTS 方法多为固定通道集与固定口径；GNN 需手工图；固定 slot（RoomMasked）绑定布局。
3. 方法：dual-tower + MAH。query 对 context metadata attention → 布局自适应投影权重 → 解码。
4. 结果主线（banner："train once, serve everywhere"，双轴 = 口径泛化 Claim 2 + 部署泛化 Claim 4）：
   - 一模型免重训覆盖 2×2 口径矩阵 C1/C2/C3/C4，单输出格胜过 ST specialist（Claim 2）；
   - 优于网格重采样与 ISMTS baseline（Claim 1，待做）；
   - layout-agnostic 优于手工先验（Claim 3 + 设备 dropout 鲁棒性）；
   - 多房联合训练不掉点 + 低资源增益（Claim 4，后半待做）；
   - 公平评价协议 + 分层分析（Claim 5）。
5. 分析章节素材（现成的两个反直觉发现 + 可解释性）：
   - 近 anchor 的预测更难（等频 Q1 0.6711 → Q6 0.4653）；
   - 满 16 设备 context 反而最差（0.8996），12 设备最好（0.3559）；
   - attention 可视化解释 direct-score：metadata-only key 的 score 向量本质是 context layout 描述子。

## 四、当前关键结果汇总

评价指标（2026-07-04 改定）：**主指标 = pooled normalized RMSE = sqrt(mean_points((err/train_std_dev)²))**
（等价于 sqrt(Σ n_d·(RMSE_d/std_d)² / Σ n_d)），越低越好。
理由：(a) 与训练 loss（pooled normalized MSE）完全对齐，消除审计 #2 的目标/指标失配；
(b) 与 ISMTS 文献惯例（全观测点 pooled）一致，外部 baseline 免换算；
(c) 稀设备 RMSE 估计噪声不再被 macro 等权放大。
**护栏：macro normalized RMSE = mean_d(RMSE_d/std_d) 作次要指标 + 逐设备表进附录**——
pooled 按点数降权稀设备，若模型系统性放弃稀设备只有 macro/逐设备表能暴露（any-device claim 必需）。
本节 4.x 各表数字为 macro 时代结果；4.1 已补双指标重算，其余表待协议 v2 重跑时统一换算。
除特别说明外均为 hh105 16 设备（排除 LS020）、test split、seed2。

### 4.1 架构对比（C1/C2/C3）

双指标版（2026-07-04 从各 run 预测文件统一重算；**pooled 为主指标**，括号内 macro 供参照；
与旧表 ±0.003 内的出入来自数据源统一为预测 CSV/crosstest JSON）：

| 架构 | C1 单到单 | C2 多到单 | C3 多到多 |
|---|---|---|---|
| ST / TimeMixer direct（逐设备单模型） | 0.5526 (0.6230) | 0.5826 (0.6318) | n/a |
| E3a HyperReg（query_temporal_weights_only） | 0.6486 (0.7154) | 0.5939 (0.6366) | 0.5825 (0.5883) |
| **MAH direct-score** | **0.5314** (0.5962) | 0.5699 (0.6226) | **0.5140** (0.5412) |
| RoomMasked semantic slot（no-LS020） | 0.6861 (0.7531) | **0.5618** (0.6025) | 0.5367 (0.5386) |

结论：headline 在两种指标下均成立（C1/C2 免重训 MAH 胜 ST specialist）；
**指标切换唯一翻转 C3——macro 下 RM 略好，pooled 下 MAH 明显更好（0.5140 vs 0.5367）**，
RM 的 C3 优势集中在稀设备、按点数加权后消失 → MAH 变为 C1+C3 双最优，C2 居 RM 之后第二。
（raw pooled RMSE 参考：MAH C3 5.3349，E3a 16dev 6.1478。）

⚠️ 口径注意（2026-07-04）：C3 列样本集偏近 horizon（union first-16 截断），
数值系统性低于 C2，**同一行内 C2 vs C3 的差不承载信息**；跨行（架构间）同列对比仍有效
（各架构同口径）。细节见 Claim 2 口径陷阱与 4.6#8。C1 列另因 anchor 条件不同，
每设备点数为 C2 的 71%–98%（稀设备差最多），跨列比较同样只看趋势不抠小数。

### 4.2 MAH 五变体（20260703 训练，hh105）

- V1 `MAH_meta_honly`：key=device+time，weight=Linear(h_q)
- V2 `MAH_meta_hq`：key=device+time，weight=Linear([q,h_q])
- V3 `MAH_value_honly`：key=+value，weight=Linear(h_q)
- V4 `MAH_value_hq`：key=+value，weight=Linear([q,h_q])
- **V5 `MAH_direct_score`：key=device+time（不带 value），weight=Linear(a_q)——最优**
- 机制：`K_i = device_emb + relative_time_emb`；`a_q = softmax(QK/√d)`；`w = delta_scale · Linear(LayerNorm(a_q))`；`decoded = Σ w_i · context_hidden_i`。

### 4.3 多房实验（MAH direct-score，macro norm RMSE，test）

| 训练设置 | 在 hh104 上 | 在 hh105 上 |
|---|---|---|
| 仅 hh104（2012, 24LS） | **0.8811**（24 dev） | 未评估（vocab 不兼容） |
| 仅 hh105（2015, 16LS） | 未评估 | **0.5412**（16 dev） |
| hh104+hh105 联合 | 0.8926 | 0.5446 |

- 联合训练两房各自降幅 <1.3% → "互不伤害"。
- 数据构造：`src/merge_houses.py`，d_name 加 `hh104:`/`hh105:` 前缀纵向拼接为单一事件流；dataset 无房子概念，
  样本不混房靠的是**隐式时间隔离**（hh104=2012、hh105=2015，间隔 844 天 ≈ 6h 窗口的 3400 倍），
  每个样本的 context/query 均为纯单房；batch 内两房样本混合（联合梯度），
  设备 embedding 与归一化统计按前缀独立。
  **地雷**：扩展到时间段重叠的房子时隐式隔离失效，context 会静默混房；
  解法 (a) 合并前按整天数平移各房时间到不重叠区间（改动最小），(b) data module 按房建 dataset 再 ConcatDataset，
  或 (c) 下载新房 raw 时主动选互不重叠的年份窗口（零代码）。
- **年份窗口是下载时选的，不是官方边界**（2026-07-04 确认）：raw 文件名即请求窗口
  （`hh104.20120101-20121231_...`）；hh106 在 2012 和 2014 两个窗口都能下到整年数据，
  官方采集为多年连续（CASAS 纵向数据 2007-2024）。含义：
  (i) hh104=2012 / hh105=2015 的隔离是下载副产品，不可依赖；
  (ii) 已下载 hh103=2015 与 hh105 几乎全重叠，加入前必须先解决混房（或换窗口重下）；
  (iii) 当前多房结论混着"年份/季节分布差异"变量，可下载同年窗口做干净对照；
  (iv) 2026-07-02 第一批 raw（含 hh101/102/103/104/106/107）无 LS 事件，疑为下载未勾选 light 传感器族，
  07-03 重下的 hh103/104/105/106 才有 LS——判断某房"没有 LS"前先确认下载参数。
- `hh105:LS020` 不在 query/context（只出现在 raw CSV 和 normalization 统计中）；`hh104:LS020` 是 hh104 自己的传感器，正常参与。
- 细节：multi 与单房的训练样本数差 33（multi train 778,915 vs 单房相加 778,882）——原因是 anchor 生成用合并后的全局时间边界（hh104 末尾 +25、hh105 开头净 +8，另有 2 个同时间戳 tie 排序差异），不是数据内容差异。

### 4.4 分层分析（MAH direct-score，hh105 C3 test）

等宽 horizon 分箱（5 分钟一档）：

| 层 | 点数 | macro norm RMSE |
|---|---|---|
| 0-5m | 215,205 | 0.6010 |
| 5-10m | 109,201 | 0.4920 |
| 10-15m | 69,655 | 0.4742 |
| 15-20m | 35,942 | **0.4539** |
| 20-25m | 20,671 | 0.4828 |
| 25-30m | 13,936 | 0.4663 |

等频 horizon 分箱（每箱 77,435 点）：

| 层 | horizon 边界 | macro norm RMSE |
|---|---|---|
| Q1 | 1-64s | 0.6711 |
| Q2 | 64-179s | 0.5753 |
| Q3 | 179-341s | 0.5147 |
| Q4 | 341-568s | 0.4937 |
| Q5 | 568-854s | 0.4733 |
| Q6 | 854-1800s | **0.4653** |

→ 越近 anchor 越难；且 horizon 分布极不均（前 ~1 分钟占 1/6 预测点）→ 评价协议贡献点。

按 context 内 unique 设备数分箱：

| 层 | 点数 | macro norm RMSE |
|---|---|---|
| 1 | 5,271 | 0.4582 |
| 2-4 | 12,003 | 0.4650 |
| 5-8 | 23,646 | 0.5160 |
| 9-12 | 69,857 | **0.3999** |
| 13-16 | 353,833 | 0.5519 |

exact count：12 设备最好（0.3559）；16 设备最差（0.8996，43,079 点）→ 不是设备越多越好，"中高覆盖不过满"最稳。

### 4.5 统一训练口径

6h history → 30min future；`context_per_device_cap=32`；`context_max_len=512`；`pred_len=16`；
`query_mode=first`（train/val/test 一致）；per-device normalization；Adam lr=8e-6；dropout 0.25；
weight_decay 0.05；StepLR(10, 0.1)；20 epochs，patience 10；seed2。

### 4.6 训练设置与数据构造审计（2026-07-04）

无泄漏类硬伤：context 严格 < anchor < query；归一化/vocab 仅用 train split；按时间分文件切分。
发现的偏差（按重要性）：

1. **`query_mode=first` 的 horizon 偏斜 + 活动度混淆**（最优先）：
   train 集实测 horizon 中位 250s，55% query <5min，≥25min 仅 1.4%；每锚点 first-16 中位只铺到 619s。
   事件密集期（活动）first-16 挤在头几分钟，稀疏期（夜间）才铺满 30min → 长 horizon 监督几乎全来自安静时段，
   "长 horizon=没变化" 的混淆；"近 anchor 更难" 的发现部分可能源于此。
   代码已支持 `random`（train 全窗口随机抽）/ `linspace`（eval 等距铺满），改配置即可测。
2. **训练目标 vs headline 指标的设备不均衡失配**（✅ 2026-07-04 从指标侧解决）：
   loss 为 pooled normalized MSE，scale 已拉平但样本数没有（LS019 43,922 events vs LS008 4,181，10.5×；
   query 占比 18.7% vs 1.6%）。原 headline（macro）设备等权 → 与优化目标失配。
   **主指标改为 pooled normalized RMSE 后，headline 与训练目标严格一致，失配消除**；
   稀设备公平性由次要指标（macro）+ 逐设备附录表监控。
   P1 的设备均衡训练相应降级：从"对齐 headline"改为"any-device 公平性分析"（macro/逐设备口径下做）。
3. **any-time claim vs event-time-only 监督**：只在未来真实事件时刻有监督，事件间任意 t 无监督。
   建议加"均匀网格 + LOCF 目标"评估协议（光照 LOCF 合理），兼作与网格 baseline 公平对比的共同考场。
4. hh104/multi context 静默截断：24 设备 ×cap32=768 > `context_max_len=512`，只留最近 512 token，
   与 hh105 政策不一致；多房实验建议 768 重跑对照。
5. 值分布长尾（skew 1.8–2.6，零值最高 22%）：`log1p` 后归一化值得一测。
6. 锚点冗余：每事件皆锚点，相邻事件中位间隔 11s，context 几乎全重合；anchor stride（如 1/4）
   大概率不掉点且 epoch 提速数倍。
7. 优化器小疑点：lr 8e-6 异常低 + 20 epochs + 第 10 epoch 衰减 10×，可能欠训练；
   补 seeds 时顺带试 lr 3e-5 + cosine。
8. **C1/C2/C3 评测样本集不同源（#1 在 eval 侧的对应物，2026-07-04 实测）**：
   三口径的 anchor 条件与 query 截断各不相同——C2-d 要求"未来 30min 内 d 有事件"、取 d 自己 first≤16；
   C3 只要求任意设备有事件、取 union first-16。模型侧 query 间无交互，同 pair 预测逐位相同（已验证
   C3 每设备点集 ⊂ 对应 C2 点集），故列间差异纯粹来自采样：C3 覆盖仅 C2 的 49%（46.5万/95.4万），
   每设备中位 horizon 约减半（LS008 240s vs 593s），>900s 远端点 15.2% vs 34%，15/16 设备 C3 RMSE
   偏低（至 −28%）；C1 每设备点数为 C2 的 71%–98%（LS008/LS010 差最多）。
   同行跨列比较（如 C2 vs C3）不承载能力信息；架构间同列对比有效。
   修法：eval 侧按设备全量取窗内事件（去 union 截断）统一三口径样本集，或并入网格+LOCF 协议一并解决。

## 五、实验计划

**数据资产与默认口径**（下方〔数据〕标注引用此处简称）：

| 简称 | 文件/来源 | 说明 |
|---|---|---|
| hh105-16dev | `data/data_2015_17LS_{train,val,test}.csv` | **主考场**。17 设备 CSV + config 过滤 LS020（context/query 均排除）；train_std 取自本房 train split |
| hh104-24dev | `data/data_2012_24LS_{train,val,test}.csv` | 第二房，24 设备；注意 24×cap32=768 > ctx512 有截断（审计 #4） |
| multi-2h | `data/multi_hh104_hh105_{train,val,test}.csv` | 两房联合（前缀命名 + 隐式时间隔离） |
| hh106（待生成） | raw 已下载（2014 窗口）→ `prep_house.py` → `data_2014_?LS_*` | 与现有两房无时间重叠，prep 后可直接进 merge |
| hh103（待处理） | raw 已下载（2015 窗口） | 与 hh105 时间重叠，须先按房建 dataset 或换窗口重下才能用 |
| 外部数据集（待选） | PhysioNet-2012 / MIMIC / USHCN | 写 reader 转成 `ts,d_name,d_value` 三列即可复用全管线 |

默认评估：test split + pooled normalized RMSE 主指标（train_std 按房按设备取自对应 train CSV）。
**未标注数据的实验项一律 = hh105-16dev**（与 headline 数字同考场）。

**hh105 数据血缘（前人处理链考古，2026-07-04）**：
- **Stage A（前人，父仓库 `src/dataset/preprocess.py`）**：CASAS raw txt → 取 date/time/d_name/d_value 四列、
  秒级时间戳 → `data_wash_dict` 11 步清洗（丢 Button 的 TAP_COUNT/HOLD/RELEASE；ON/OFF/OPEN/CLOSE→1/0；
  丢 ZB/HOME 系统通道；ButtonUp/Down→0/1 并归名 Button；灯具 L0xx 值 100→1；丢一切非数值行）→
  输出 `preprocessed/hh105/`：`all/` + `year/data_2015.csv`（**59 设备、165.5 万事件、全年**）+
  `year/device/` 逐设备 + `env.csv`（设备→房间/功能映射，房间名手工维护）。
  **支线发现：`common_ts/` 是 5 分钟网格 LOCF 重采样**（`interp1d(kind='previous')`, freq=300s）——
  旧 dual-tower 网格时代（72h→24h）的数据源，与 P0 网格+LOCF 协议同源同参，可直接引作先例。
- **Stage B（Two-tower 侧手工选择，无脚本存档）**：设备子集谱系
  LS001+LS002（最早 dev 对）→ 10LS（事件量 top-10 但**排除 LS001/LS002，无书面理由**；含 LS020）→
  18LS_full = LS003–LS021（全部 20 LS 减 LS001/LS002）→ 先 80/10/10 按事件数切、再各 split 删 LS021
  （915 事件）→ 17LS（2026-06-16 生成，行数核对吻合）→ 16dev（config 过滤 LS020，文件不动）。
  LS001/LS002 排除自 10LS 起贯穿至今、无数据质量依据（确证 v2 扫描的"历史遗留"判断），换协议无包袱。
- 质量事实：17LS 已排序、秒级时间戳、完全重复行 1 条、**同秒同设备多值 813 条（0.3%）**——
  网格 LOCF 需定 tie-break（取同秒最后一条）；raw txt 前人已删但 2026-07-02 重新下载
  （`autodl-tmp/casas_hh_raw/hh105.2015...txt`），血缘可复现。
- **含义：v2 数据源直接用 `year/data_2015.csv`（清洗已完成、全设备保留），不必回 raw。**

**时间窗口的文献惯例（2026-07-04 调研）**：绝大多数 CASAS 论文用官方打包的固定时段数据集
（Aruba 219 天 / Milan 92 天 / Cairo 56 天；hh101-hh130 打包版多为 1-2 个月标注段），整包全用、包内切分，
窗口选择由 CASAS 官方打包时完成、作者不自选；纵向原始档案（Zenodo，2007-2024，189 homes）2025 年才发布，
基于它自选窗口的工作还很少。含义：
(i) 我们的任务（LS 数值预测）没有现成 standard split，评价协议由我们定义——并入 Claim 5，机会也是义务；
(ii) 论文明写窗口选择规则（如"取 LS 在线的完整自然年"）+ 各房 requested/actual span 表 + 公开 prep 脚本，
杜绝 cherry-pick 嫌疑（规则简单 > 规则最优）；
(iii) 全年跨度远长于打包版 1-2 个月，季节覆盖是相对优势，实验设置里点一句。

**选房与窗口标准（2026-07-04 正式化；此前无成文标准）**：
历史事实：hh105/2015 为项目初始数据（选择理由无记录）；hh104/2012 出自 07-02/03 盘点
（`/root/autodl-tmp/casas_hh_raw/inspect/house_inventory.md`，盘了 hh101-hh107），
"为何 hh104/2012" 无成文决策，可推断理由 = 盘点表中总事件量最大（202 万）+ 窗口恰与 hh105 错开。
正式标准（新房入选需全满足）：
1. hh 系列单住户（排除 hh107/hh121 等双住户，控制变量）；
2. 有数值型 LS 光照传感器且覆盖完整自然年 → 窗口 = 该自然年（下载时确认勾选 light 传感器族，07-02 教训）；
3. LS 设备数 ≥ 10 且逐设备事件 >5000（`prep_house.py --min-events`，与 hh104/105 口径一致）；
4. 有平面图（可解释性 / 空间分析备用）；
5. 联合训练组合内窗口互不重叠（混房地雷见 4.3；hh106 第二批改请求 2014 恰好满足）。
已验证（2026-07-04）：hh106@2014、hh103@2015 第二批 raw 均含数值 LS 事件；hh106 可直接 prep，
hh103 与 hh105 同年，待混房方案落地或换窗口重下。
论文写法：上述 1-5 即公开的"选房与窗口规则"，配各房 requested/actual span 表。

### 5.0 数据协议 v1 冻结清单（开始系统实验前必须关闭）

> 约定：标 ✅ 的已冻结；标 ⏳ 的在注明的条件达成后立即冻结。冻结后任何修改必须升版本号（v1→v2）
> 并在更新记录注明影响哪些已跑实验。

| 层 | 规则 | 状态 |
|---|---|---|
| 房子选择 | 五条标准（见上"选房与窗口标准"） | ✅ |
| 时间窗口 | LS 在线完整自然年；联合组合内互不重叠 | ✅ |
| 传感器族 | 仅 LS 数值型（`d_func=light`） | ✅ |
| 设备事件量 | 逐设备 >5000 事件/年（≈14 条/天），`prep_house.py --min-events` | ✅ |
| 设备信号类型 | **剔除开关型双峰设备：median > mean 且零值占比 > 0.15**（2026-07-04 规则化）。hh105 恰好只命中 LS020（复现现有 16dev 口径），hh104 全 24 设备不命中。⚠️ 仅限 v1 存量结果口径：**v2 已决定删除本条**（5.0b），LS020 随 v2 重训升为 QUERY 设备，双峰性降为分析维度 | ✅(v1) |
| 清洗 | 继承 `data_wash_dict`：ON/OFF→1/0、去 ZB/HOME、去非数值、时间戳 floor 到秒 | ✅ |
| 切分 | 80/10/10 按**事件数**时序切（非按时间），split 间无 context 跨越 | ✅ |
| 归一化 | per-device z-score，统计仅取 train split | ✅ |
| 样本构造 | 6h→30min、cap32、ctx512、pred16、anchor=每事件（stride 仅作 P1 效率手段不改主口径） | ✅ |
| query_mode | 现行 first；**P0 消融（first vs random/linspace）跑完立即冻结** | ⏳ |
| 评估指标 | **pooled normalized RMSE 主指标（2026-07-04 改定，与训练 loss 对齐）** + macro 次要指标 + 逐设备附录表 + horizon 等频分层报告 | ✅ |
| 网格评估协议 | 均匀网格 + LOCF 目标；**网格间隔建议 1min/5min 两档，P0 实现时冻结** | ⏳ |

### 5.0b 数据协议 v2 提案：设备性质准入制（2026-07-04，待 mentor 确认后替代 v1 设备层）

动机：v1 的"仅 LS 族"+人工特例（LS020）是按传感器类型名一刀切，解释性弱；
改为**纯数据性质准入**，规则不含任何族名，可直接迁移到新房与跨域数据集。

两级准入（对全部设备族统一扫描）：
- **QUERY 级**（可作预测目标，四条全满足；2026-07-04 晚定稿——原判据 3"开关双峰排除"删除，见下）：
  1. 连续数值型：unique 值数 ≥ 10；
  2. 事件量 ≥ 2000/年（≈5.5 条/天；只负责保证测试点统计量）；
  3. 窗口覆盖：月覆盖 ≥ 11/12（防中途安装/下线 → test 段缺数据）；
  4. 自身 context 密度（在事件时刻算前 6h 同设备事件数）：中位数 ≥ 2 且零历史占比 ≤ 20%。
- **CTX 级**（只进 context 不作 query）：数值可编码且 ≥500 事件/年（含 motion/ambient/door/lamp/battery 等二值与低频通道；不要求密度——battery 这类日报型通道零历史 99% 仍可作 context）。

**判据"开关双峰排除"的删除（2026-07-04 决定，配合主指标改 pooled）**：
动机=更 general——准入只剩数量/覆盖/密度纯量判据，无任何按分布形状的人工裁量；
双峰性从排除规则降为**分析维度**（LS020 主表单列讨论，作异构性展示素材）。
可行性实测（用 17dev 训练的 ST/E3a checkpoint 预览）：LS020 normalized RMSE 1.00–1.12，
处设备分布高端但不出格（16dev 最差 1.275）；占 hh105 测试点 7.8%，纳入后 pooled 整体抬高 8–11%，
各架构同步抬升，相对结论不变。注意 nuniq≥10 仍拦住 motion/door 等真二值通道，general 不等于无门槛。

判据 4（密度）的由来（2026-07-04，回应"2000/年摊到 6h 才 1.4 条"的质疑）：
年总量摊平算的是**随机时刻**密度，但 query 只发生在事件时刻、事件成簇，
故 query 时刻的自身 6h 历史远比摊平值富——实测 hh105 LS008（4,845/年）中位 7 条、零历史 7.5%；
**极端反例 hh104:LS019：年总量 2,792（候选最低）但中位 25 条、零历史 2.3%，比多数 1.5 万+/年的设备还密。**
结论：年总量不是密度的好代理，直接把密度写成判据；此例亦可入论文数据分析节，
佐证"均匀重采样不适合事件流"。最稀是温度（中位 2–4、零历史 4–16%），
恰好提供"无自身历史、靠跨设备推断"的展示场景。

两房扫描结果（`src/device_eligibility_scan.py`，JSON 存 `output/device_eligibility_*.json`；
存档 JSON 为五判据版，删判据 3 后的差异仅 LS020 升级，无需重扫）：
- hh105@2015：**QUERY=24（18 LS + LS020 + 5 T）**；删判据 3 前 LS020 为 CTX，现升 QUERY。
  密度判据边缘：T101/T103 中位恰 2、零历史 14–16%，通过。
  **发现：LS001/LS002 满足准入但被现行 17LS 口径排除——历史遗留，无数据质量理由。**
- hh104@2012：QUERY=26（25 LS + T107），删判据 3 无影响（唯一双峰 LS027 本就死在月覆盖 3/12）；
  BATP/BATV 自动 CTX（密度判据亦拦：零历史 99%+），无需人工特判。
  **发现：现行 24LS 中的 LS011 月覆盖仅 9/12，v2 降为 CTX 级。**
- 密度判据对两房 QUERY 集零改动，作用是把"context 够不够密"从隐忧变成显式规则，
  并为跨域数据集提供现成的稀疏度闸门。
- 松紧旋钮：若收紧到中位 ≥5 / 零历史 ≤5%，温度全部出局、hh105 退回 16 LS（且与现行 16dev 成员不同：
  LS008/LS010 出、LS001/LS002 进）——主协议取宽松档保双模态，紧档进附录敏感性。

版本规划：
- **v2.0 主协议**：QUERY 级设备作 context+query（**hh105=24dev，hh104=26dev**；context_max_len 相应调整 24×32=768 / 26×32=832）；
- **v2.1（=P1 异构 context 实验）**：v2.0 + CTX 级设备进 context（motion/ambient 等），作受控对照；
- 原 P2 "温度双模态扩展"被 v2.0 吸收，撤项。
- 层级倒转：设备准入规则 → 时间窗口（QUERY 设备 ≥K 的完整自然年）→ 房子准入（五条标准改为推论）。
- **LS020 纳入只能随 v2 重训落地**：现有 MAH/RM checkpoint 训练时 context+query 均排除 LS020，
  其 device embedding 未被训练，eval-only 补测无效；ST/E3a（17dev 训练）可先出 17dev 参考数。

切换时机与成本：P0 的 3 seeds / 外部 baseline 尚未开跑，**现在切 v2 几乎零额外成本**；
既有 seed2 结果降级为"开发期结果"（内部可比），论文主表在 v2 下重跑。
阈值敏感性（nuniq≥10 / ≥2000 / 11-12月 / 密度中位≥2 与零历史≤20%）附录报一版扫描。
**待办：与 mentor 确认——v2.0 主表任务从"光照预测"变为"数值传感器预测"
（含温度 + LS020 这类开关型数值通道），主指标从 macro 改为 pooled normalized RMSE，是否接受。**

### P0 —— 不做论文立不住

**数据集原则（2026-07-04 定）**：主表不能只有一个房——hh105 是开发集（全部架构/超参在其上调出），
只报开发集有"对单数据集过拟合"嫌疑，也是 reviewer 最常攻击的单数据集弱点。
**主表 = 2-3 房**（hh105-16dev + hh104-24dev + hh106，各房当独立数据集报，类比 ETTh1/h2），
hh104/hh106 定位为"确认集"（方法未在其上调过——实验设置一节明写，是加分项）；
**消融类实验留 hh105 单房**（学界通行：主表多数据集、消融单数据集），控制成本。

- [ ] 前置：跑 `prep_house.py` 生成 hh106 训练 CSV（raw 已下载，分钟级成本）
- [ ] 外部 baseline（各房自己的设备协议、同一 test split，**每房各跑一遍**）：
  - [ ] ISMTS：GRU-D、mTAN、SeFT/Raindrop 中选 2-3 个〔直接吃事件流三列 CSV〕
  - [ ] 网格重采样 + PatchTST / DLinear〔各房重采样生成 1min/5min 网格版；
        与我们的对齐经"网格+LOCF 协议"共同考场〕
  - [ ] 朴素基线：persistence（最后值保持）、EMA〔同一 test 事件点直接计算，无需训练〕
  - [ ] 数据统计图：各设备 event 间隔分布〔hh105 + hh104 + hh106 都画，支撑"重采样不可行"〕
- [ ] 我方方法在 hh104 / hh106 上补齐主表条目（MAH direct-score 单房训练；hh104 已有 seed2 结果）
- [ ] 主表补 3 seeds（seed1/2/3），报 mean±std〔主表全部条目；MAH hh105 重训 seed1/3；RoomMasked 已有 3 seeds〕
- [ ] MAH 消融系统化：现有 5 变体 + key 只用 device / 只用 time 两个新 ablation〔hh105-16dev 重训〕
- [ ] C4（单→多）crosstest eval：补全 2×2 口径矩阵〔hh105-16dev，现有 MAH direct-score seed2 checkpoint，
      逐 context 设备 16 条 eval-only 命令；讲法=graceful degradation；E3a/RoomMasked 可选跑齐同表〕
- [ ] query_mode 消融（审计 #1，零代码）：train=random / eval=linspace vs 现行 first-first〔hh105-16dev 重训一版〕
- [ ] 均匀网格 + LOCF 目标评估协议（审计 #3）〔在各房 test 上实现；网格 baseline 公平对比的前提〕

### P1 —— 把 scalability 从"不降"升级为"有增益"
- [ ] 房子数量扩到 3-5 个 CASAS home，画"每房性能 vs 联合房子数"曲线
      〔数据：hh104-24dev + hh105-16dev + hh106（先 prep 生成）逐步扩 merge；hh103 须先解混房；
      评估 = 各房各自 test split〕
- [ ] （可选）同年窗口对照：剥离"年份/季节分布差异"混杂变量
      〔数据：重下 hh104 的 2015 窗口 raw（若该年 LS 在线）→ prep → 与 hh105 同年 merge〕
- [ ] held-out house：N-1 房联合预训练 → 新房 0%/10%/25%/100% 数据微调适应曲线
      〔数据：如 hh104+hh105+hh106 联合预训练，hh103（解混房后）当新房；
      新房子集按事件数取时序前缀，val/test 恒用新房完整 split；
      注意：新房设备 embedding 是全新 vocab 条目，0% 起点 = 随机 embedding + 共享主干，论文里要写清〕
- [ ] 低资源：hh105 只留 10%/25% 训练数据，单房训练 vs 与 hh104 联合训练（迁移增益）
      〔数据：data_2015_17LS_train 时序前缀 10%/25% + hh104-24dev train 全量；val/test 恒用 hh105 完整 split〕
- [ ] 鲁棒性：测试时随机移除 k 个 context 设备，MAH vs RoomMasked（支撑 Claim 3）
      〔数据：hh105-16dev test，eval-only，crosstest `--context-sensors` 随机子集多次采样〕
- [ ] 跨域数据集（2026-07-04 定：自 P2 提前，方法论会议需要跨域证据）：非智能家居 irregular TS 一个
      〔PhysioNet-2012 / MIMIC / USHCN 选一；写 reader 转 `ts,d_name,d_value` 三列后全管线复用〕
- [ ] 异构 context 增益（=协议 v2.0 → v2.1 受控对照）：CTX 级设备（motion/ambient/door 等）进 context，query 恒 QUERY 级
      〔hh105：15 motion（53 万事件）+ 5 ambient（70 万事件），ON/OFF 已清洗为 0/1；
      motion 需单独 per-device cap 防挤占 context；独有能力实验——单设备模型与网格 baseline 均无法做〕
- [ ] 设备公平性分析（审计 #2，2026-07-04 降级：主指标改 pooled 后失配已消，本项从"对齐 headline"改为
      any-device 公平性消融）：频率倒数加权 MSE 或重采样，在 macro/逐设备口径下看稀设备是否受益〔hh105 重训〕
- [ ] 多房 context 截断修复（审计 #4）：context_max_len=768 重跑对照〔multi-2h + hh104-24dev〕
- [ ] log1p 值变换（审计 #5）+ anchor stride 提速（审计 #6，为多房大实验腾算力）〔hh105-16dev 重训对照〕

### P2 —— 拔高到"方法论"
- [ ] 效率对比：参数量 / 推理延迟 vs baselines〔hh105-16dev，用现有 checkpoint，无需新训练〕
- [ ] attention 可视化 + case study（解释 direct-score 机制）〔hh105-16dev test 样本 + 现有 checkpoint〕
- [ ] 16×16 设备可预测性矩阵（对角线=C1），兼作可解释性素材
      〔hh105-16dev test，eval-only，16×16 组合 crosstest，现有 checkpoint〕
- [ ] 混房 context 注入 demo（mentor 建议，展示性质）：测各房预测掉点幅度 + 外房 attention 质量
      〔数据：hh104-24dev + hh105-16dev test，hh104 事件按 time-of-day 平移 3 年注入；独立 eval 脚本，
      context_max_len 临时加大（40dev×cap32=1280）；若掉点明显则引出"训练时混房增强"消融〕
- [ ] 多预测窗口：MAH 补 6m/1h/6h（RoomMasked 已有口径可对照）〔hh105-16dev，改 query_span_sec 重训〕
- [x] ~~双模态扩展（协议 v2）：温度设备加入 query 目标~~（2026-07-04 撤项：被 5.0b 协议 v2.0 直接吸收，
      温度经性质准入自动进入 QUERY 级，无需单独实验）
- [ ] 显著性检验 / 逐设备胜率〔现有各实验 best_model_test_predictions.csv，无需新训练〕
- [ ] （可选）MAH 的 C1 单设备 fine-tune（对照 RoomMasked 的 RMFT 系列）〔hh105-16dev，逐设备 finetune〕

## 六、关键 Artifact 路径

模型代码：
- `src/casas/dual_tower_model.py` —— `metadata_attention_hypernetwork` 模式（开关：`metadata_attn_use_value` / `metadata_attn_concat_query` / `metadata_attn_direct_score`）
- `src/crosstest_eval.py` —— C1/C2/C3 eval-only
- `src/merge_houses.py` / `src/prep_house.py` —— 多房数据构造
- `src/device_eligibility_scan.py` —— 协议 v2 设备性质准入扫描（QUERY/CTX 分级，阈值可调；
  已存结果：`output/device_eligibility_hh105_2015.json`）

实验目录（均在 `output/` 下）：
- `exp_metadata_attn_hyper_16ls_20260703/` —— MAH 5 变体 + `crosstest_c1c2/`（含 `mah_c1c2_summary.json`）
- `exp_mah_hh104_2012_20260703/` —— 仅 hh104 训练
- `exp_mah_multi_hh104_hh105_20260703/` —— hh104+hh105 联合
- `exp_roommasked_16ls_20260702/` —— RoomMasked（含 `e3a_baseline_16dev.json`、`crosstest_roommasked_nols020_seed2_gpu/`）
- `exp_eq_e3a_hyper_reg_perdev32_20260624/` —— E3a HyperReg（含 `crosstest/` C1/C2）
- `exp_eq_singletower_17ls_perdev32_20260623/` —— ST 基线（`ST_singlectx_*` / `ST_multictx_*`）
- `exp_roommasked_finetune_c1_20260702/` —— RoomMasked C1 fine-tune（RMFT，部分完成）

数据：
- hh105：`data/data_2015_17LS_{train,val,test}.csv`（16 设备口径排除 LS020）
- hh104：`data/data_2012_24LS_{train,val,test}.csv`
- 联合：`data/multi_hh104_hh105_{train,val,test}.csv`

结果表格（Cursor canvas）：
- `hh105-architecture-normalized-loss.canvas.tsx` —— 架构 × C1/C2/C3
- `mah-training-settings-house-loss.canvas.tsx` —— 三种训练设置 × 两房
- `mah-horizon-stratified-loss.canvas.tsx` —— 等宽 horizon 分层
- `mah-horizon-equal-count-loss.canvas.tsx` —— 等频 horizon 分层
- `mah-context-device-count-loss.canvas.tsx` —— context 设备数分层

## 七、更新记录

- 2026-07-04：初版。收录定位、5 条 claims、story 结构、截至今日全部关键结果（架构对比 / 多房 / 三种分层）、P0-P2 实验计划。
- 2026-07-04：定位节新增 two-tower 措辞决定；Claim 2 升级为 "train once 覆盖 2×2 口径矩阵"（C1-C4），P0 增加 C4 eval，P2 增加 16×16 可预测性矩阵。
- 2026-07-04：新增 4.6 训练设置与数据构造审计（7 项发现，含实测统计）；P0 增加 query_mode 消融、网格+LOCF 协议，P1 增加设备均衡训练、多房截断修复、log1p、anchor stride。
- 2026-07-04：确认多房样本构造为隐式时间隔离（不混房）；确认年份窗口是下载时选的而非官方边界（hh106 双年份证据），4.3 补充混房解法 (c) 与 4 条含义，P1 增加同年窗口对照实验。
- 2026-07-04：采纳 mentor 建议——混房 context 注入实验定位为展示/分析（非核心），记入 Claim 3 待补与 P2；与设备移除实验合成"删除+注入"鲁棒性轴。
- 2026-07-04：实验计划补全数据集细节——新增"数据资产与默认口径"表（6 项资产简称），P0-P2 每个实验项标注〔数据〕来源、评估 split 与是否需要重训。
- 2026-07-04：P0 数据集原则修订——主表从 hh105 单房扩为 2-3 房（hh105 开发集 + hh104/hh106 确认集），消融留 hh105 单房；跨域数据集是否提前到 P1 待与 mentor 确认目标 venue。
- 2026-07-04：跨域数据集正式提前至 P1；调研并记录 CASAS 时间窗口文献惯例（其他工作用官方打包固定时段、不自选窗口；纵向档案自选窗口无先例），据此在数据资产节新增窗口选择规则三条含义。
- 2026-07-04：还原两训练集时间来历（hh105/2015=项目初始无记录；hh104/2012=盘点后选定但无成文决策），正式化五条选房与窗口标准；验证 hh106@2014、hh103@2015 raw 均含数值 LS。
- 2026-07-04：新增 5.0 数据协议 v1 冻结清单（12 层规则，10 项已冻结）；LS020 排除规则化——先验判据"median>mean 且零值>0.15 的开关型双峰设备"，经验证恰好复现 hh105 16dev / hh104 24dev 现有口径，已跑实验无需重跑；余下待冻结项：query_mode（P0 消融后）、网格间隔（协议实现时）。
- 2026-07-04：论证 LS-only 起步不损 novelty（数值回归天然圈定数值通道；CASAS 全设备工作均为分类而非回归）；定 heterogeneous 补强路径——P1 加 motion/ambient context-only 增益实验（hh105 有 15 motion 53 万事件），P2 加温度双模态扩展（协议 v2，分族阈值）。
- 2026-07-04：新增 5.0b 协议 v2 提案（设备性质准入制，QUERY/CTX 两级，四条无族名判据）；两房实扫验证——hh105 QUERY=23（18LS+5T，发现 LS001/LS002 被历史误排）、hh104 QUERY=26（发现 LS011 月覆盖 9/12 应降级）；层级倒转为设备规则→窗口→房子；P2 双模态撤项并入 v2.0；待 mentor 确认后于 P0 前冻结。
- 2026-07-04：回应"2000/年是否太稀"质疑——实测 query 时刻自身 6h 历史密度，发现年总量与簇内密度脱钩（hh104:LS019 年仅 2,792 但中位 25 条）；QUERY 级增设判据 5（密度中位 ≥2 且零历史 ≤20%），两房 QUERY 集零改动，脚本已更新并重扫存档。
- 2026-07-04：发现并记录 C2/C3 口径陷阱（审计 #8）——query 间无交互故同 pair 预测相同，但 C3 沿用训练构造（union first-16），点集为 C2 的偏近端子集（覆盖 49%、中位 horizon 减半、远端点 15% vs 34%），C3 数值偏低是采样偏易而非"多到多更强"；Claim 2 增加口径陷阱与精度轴收窄（context 覆盖 × 查询目标），4.1 表加跨列比较警告；修法并入网格协议或 eval 去截断。
- 2026-07-04：**主指标改为 pooled normalized RMSE**（与训练 loss 对齐、合 ISMTS 惯例、稀设备噪声不被放大），macro 降为次要指标 + 逐设备附录表作 any-device 护栏；4.1 双指标重算——headline 两指标下均成立，唯一翻转 C3（pooled 下 MAH 0.5140 明显优于 RM 0.5367），MAH 成 C1+C3 双最优；审计 #2 就地关闭，P1 均衡训练降级为公平性分析。
- 2026-07-04：**协议 v2 删除"开关双峰排除"判据**（更 general：准入只剩数量/覆盖/密度四条纯量判据），LS020 升为 QUERY 级、双峰性降为分析维度；hh105 QUERY=24（18LS+LS020+5T），hh104=26 不变；ST/E3a（17dev 训练）实测 LS020 normalized RMSE 1.00–1.12 不出格、占测试点 7.8%、pooled 抬高 8–11% 但各架构同步；MAH/RM 现有 checkpoint 因 LS020 embedding 未训练不能 eval-only 补测，纳入随 v2 重训落地。
