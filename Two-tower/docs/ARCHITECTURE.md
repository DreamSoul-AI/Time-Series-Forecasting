# 系统结构 Architecture

| 项 | 内容 |
|---|---|
| 日期 | 2026-12-03 |
| 起草 | AI 助手（Claude Code）对照代码起草，待负责人逐图核对；核对完成后改写本行 |
| 对应代码 | 仓库提交 `2d68bc8`（目录 `Two-tower/`），原样来自服务器 `/root/autodl-tmp/hh103_query_denoiser_20261101/` |
| 数学定义 | 每张图对应的公式在 [FORMULATION.md](FORMULATION.md)，对照表见第十节 |

**要点。** 去噪器这条线分成"每个窗口算一次的编码"和"可重复调用的去噪网络"两段（图 3）；实验是在服务器上的一个非 Git 目录里跑的，代码在 12-03 原样提交进了仓库；实际只有 R2、R5 两个臂走完了训练加导出。没有画的东西在各图的读图说明里注明。

## 一、怎么读这份文档

图按"从外到内"的顺序排列，每一层只画这一层需要的东西：

1. 系统全景：数据、代码、输出之间的关系（图 1）。
2. 数据：一个样本是怎么切出来的（图 2）。
3. 模型：总览（图 3），再分别放大 context 塔（图 4）、查询塔的一层与注入（图 5）、读出（图 6）。
4. 时序：训练的一步和采样的循环各调用了什么（图 7、图 8）。
5. 代码：哪些文件在这条线上（图 9）。
6. 运行：从配置到结果文件（图 10）。
7. 实验谱系：各轮实验之间的关系（图 11）。
8. 事实存放在哪里：现状与目标（图 12、图 13）。

约定：

- 节点里方括号是张量形状。$B$ = 64 是一个 batch 的窗口数；$M$ 是送进去噪网络的行数。训练时等于 $B$；采样时样本每 4 个一块送入，$M=B\times\min(4,\ \text{剩下的样本数})$。
- Z 坐标是固定训练期逐设备标准化后的读数；S 坐标是再做样本内逐设备标准化后的读数。
- 图不代替公式。图 1 到图 8 里模型和数据的方框能在 FORMULATION.md 里找到定义；图 9 到图 13 画的是代码、流程和历史，不都有公式。
- 缩写：MAHV 是 metadata attention hypernetwork（元数据注意力超网络，即读出模块）；PDM 是 Past Decomposable Mixing（TimeMixer 的过去分解混合块）。写在实验里的 B 指实验臂 `R0_B_reference`（直接回归），和表示 batch 大小的 $B$ 不是一回事。

## 二、系统全景

```mermaid
flowchart LR
    subgraph DATA["数据（服务器磁盘）"]
        CSV["切分文件 CSV<br/>训练、验证：五栋源房屋<br/>测试：hh103 的测试段<br/>hh103 的训练段：<br/>只用来算标准化统计量"]
        NPZ["设备文本向量 npz<br/>119 个设备<br/>每个 1536 维，冻结"]
    end
    CFG["配置文件<br/>configs/臂名.yml"]
    subgraph RUN["一次运行"]
        DM["数据模块<br/>CasasDataModule"]
        MODEL["模型<br/>QueryTowerDenoiser<br/>4368 万参数"]
        TRAIN["训练与评估<br/>train_denoiser.py"]
    end
    subgraph OUT["输出目录 output/臂名/"]
        CKPT["best_model.pt"]
        MET["指标 JSON"]
        PRED["预测导出 csv.gz"]
    end
    DIAG["诊断脚本<br/>diag_eval · diag_rollout<br/>diag_bias · diag_blocks"]
    CSV --> DM
    NPZ --> MODEL
    CFG --> DM
    CFG --> MODEL
    CFG --> TRAIN
    DM -->|"batch 张量"| TRAIN
    MODEL --> TRAIN
    TRAIN --> CKPT
    TRAIN --> MET
    TRAIN --> PRED
    CKPT --> DIAG
    PRED --> DIAG
```

图 1 的读法：从左到右是一次运行。配置文件同时决定数据怎么切、模型怎么建、训练怎么跑。hh103 的训练段不用来训练，只用来算 hh103 各设备的标准化统计量，这就是口径 P1（FORMULATION 第十三节）。设备文本向量由 `src/build_semantic_device_embeddings.py` 离线生成；1536 维是按这个脚本读出来的，没有打开向量文件核对。

诊断脚本都不训练，分两类。`diag_bias.py` 和 `diag_blocks.py` 只读一个预测导出文件，结果打印到终端，不落盘。`diag_eval.py` 和 `diag_rollout.py` 除了 checkpoint 还要读配置和切分文件，重建模型，只做推理，结果写到 `output/臂名/diag/`。为了图面简单，后两条输入没有画。

## 三、数据流

```mermaid
flowchart TB
    A["CSV 的每一行：时刻、设备名、读数"]
    B["按时刻和行号排序，按房屋分组<br/>CasasDataset"]
    S["固定训练期统计量<br/>每个设备的均值和标准差<br/>来自 normalization_stats_csv 列出的文件"]
    C["读数换到 Z 坐标<br/>z = (v − 均值) / 标准差"]
    D["每条事件做一次候选锚点，<br/>保留满足三个条件的：<br/>① 不在这栋房屋本切分的<br/>前 6 小时和最后 30 分钟内<br/>② 之前 6 小时内<br/>有 context 设备的事件<br/>③ 之后 30 分钟内<br/>有 query 设备的事件"]
    E["Context：锚点前 6 小时的同房屋事件<br/>取最新的 ≤2149 条，左侧补齐"]
    F["Query：锚点后 30 分钟的同房屋事件<br/>取最早的 ≤548 条，右侧补齐"]
    G["context_sensor [B,2149]<br/>context_value [B,2149,1]，Z 坐标<br/>context_time [B,2149]<br/>context_mask [B,2149]，True 为补齐"]
    H["query_sensor · query_time · query_mask [B,548]<br/>target_reg [B,548,1]，Z 坐标<br/>mask_reg [B,548]"]
    I["anchor_time [B]"]
    A --> B --> C --> D
    S --> C
    D --> E --> G
    D --> F --> H
    D --> I
```

图 2 的读法：从上到下是一个样本的产生过程。锚点事件自己的读数不在 context 里，也不是目标。Context 最新的事件在序列末端，query 最早的事件在序列开头。补齐是在组 batch 的时候做的（`single_device_dataset.py`、`dataset.py`、`data_module.py` 里的三个 collate 函数）。公式见 FORMULATION 第四、五节。

## 四、模型

### （一）总览

```mermaid
flowchart TB
    BATCH["一个 batch<br/>context [B,2149]<br/>query [B,548]"]
    subgraph ONCE["① encode"]
        NORM["样本内逐设备标准化<br/>context 读数换到 S 坐标<br/>每个 query 的 μ 和 σ"]
        CT["Context 塔<br/>TimeMixer<br/>4 个尺度，2 个 PDM 块"]
        HH["H = context_hidden<br/>[B,2149,64]"]
        LAST["Last 值 ℓ，S 坐标<br/>历史标志 h<br/>[B,548]"]
        QE["Query 嵌入 e [B,548,64]<br/>设备嵌入 + 时间嵌入<br/>+ 角色向量"]
    end
    XT["当前状态 x_t [M,548]<br/>和流时间 t"]
    subgraph STEP["② denoise"]
        TOK["输入 token [M,548,64]<br/>x_t 的线性映射 + ψ(t)<br/>+ e + 历史标志嵌入"]
        B1["查询塔块 1 和注入 1"]
        B2["查询塔块 2 和注入 2"]
        LN["LayerNorm<br/>得到 q̄ [M,548,64]"]
        RO["MAHV 读出 + 直接头"]
    end
    F["网络输出 f [M,548]<br/>S 坐标"]
    USE["③ 训练：与目标比较，算损失<br/>③ 采样：欧拉更新 x_t"]
    BATCH --> NORM
    BATCH --> QE
    NORM --> CT --> HH
    NORM --> LAST --> XT --> TOK
    QE --> TOK
    TOK --> B1 --> B2 --> LN --> RO --> F --> USE
    HH -->|"检索"| B1
    HH -->|"检索"| B2
    HH -->|"加权求和"| RO
    NORM -->|"context 的设备、<br/>时间、读数<br/>构成读出的 key"| RO
```

图 3 的读法：模型分成三段。① 每个窗口只算一次，产出 $H$、query 嵌入和 Last 值。② 是去噪网络，输入是当前状态 $x_t$，$H$ 从三处进入。③ 是怎么用网络输出：训练时只抽一个 $t$，调用一次去噪网络，直接算损失（图 7）；采样时从 Last 加噪声出发，用网络输出更新 $x_t$ 再送回 ②，重复 $K$ 步，最后还原到 Z 坐标并对 $R$ 个样本取均值（图 8）。为了让图保持单向，采样的回环没有画在这张图上。

三个实验臂在这张图上的差别（定义见 FORMULATION 第十一节）：

| 臂 | 起点 | 网络输出的含义 | $R\times K$ |
|---|---|---|---|
| `R1_last_velocity` | Last 加噪声 | 终点减起点 | 20×10 |
| `R2_last_x1` | Last 加噪声 | 终点 | 20×10 |
| `R5_last_deterministic` | Last，不加噪声 | 终点 | 1×1 |

### （二）Context 塔

```mermaid
flowchart TB
    IN["S 坐标的读数 [B,2149,1]<br/>设备嵌入、时间嵌入 [B,2149,64]<br/>掩码"]
    P["三样各自做<br/>带掩码的成对平均，做 3 次<br/>2149 → 1074 → 537 → 268"]
    TOK["每个尺度的 token =<br/>读数的线性映射<br/>（过 dropout）<br/>+ 设备嵌入 + 时间嵌入"]
    T0["尺度 0 的 token<br/>[B,2149,64]"]
    T1["尺度 1 的 token<br/>[B,1074,64]"]
    T2["尺度 2 的 token<br/>[B,537,64]"]
    T3["尺度 3 的 token<br/>[B,268,64]"]
    subgraph PDM["PDM 块，共 2 个"]
        DEC["每个尺度做滑动平均分解<br/>窗口 25<br/>得到季节项和趋势项"]
        SM["季节混合：由细到粗<br/>按序列位置索引的<br/>稠密矩阵"]
        TM["趋势混合：由粗到细<br/>按序列位置索引的<br/>稠密矩阵，最大 2149×2149"]
        MLP["每个尺度：<br/>X + MLP（季节 + 趋势）"]
    end
    OUT["取尺度 0，补齐位置置零<br/>H [B,2149,64]"]
    IN -->|"尺度 0：不做平均"| TOK
    IN --> P
    P -->|"尺度 1 到 3"| TOK
    TOK --> T0 & T1 & T2 & T3
    T0 & T1 & T2 & T3 --> DEC
    DEC --> SM --> MLP
    DEC --> TM --> MLP
    MLP -->|"第 2 个块之后"| OUT
```

图 4 的读法：两个 PDM 块结构相同，参数不共享。尺度 0 直接用原序列，尺度 1 到 3 是成对平均的结果；读数、设备嵌入、时间嵌入各自平均，再加成 token。序列的位置是"这栋房屋里第几新的事件"，所有设备混排。在尺度 0 上，季节和趋势加回去正好是原来的 token，所以在块内部，一个 token 主要通过粗尺度的趋势接收别的位置的信息（推断；限定条件见 FORMULATION 第七节（四））。TimeMixer 自带的解码器每次前向也会运行，结果被丢弃，图上没有画。公式见 FORMULATION 第七节。

### （三）查询塔的一层与注入

```mermaid
flowchart TB
    QIN["上一层的查询状态 q<br/>[M,548,64]"]
    ADD["加上流时间嵌入 ψ(t)"]
    PDMQ["查询塔的 PDM 块<br/>沿 query 槽位做<br/>3 个尺度的混合"]
    HCTX["H [M,2149,64]<br/>每个窗口只算一次"]
    subgraph INJ["注入"]
        WQ["W_Q 作用于 q<br/>[M,548,64]"]
        WK["W_K 作用于 H<br/>[M,2149,64]"]
        SC["分数 = 内积 ÷ 8<br/>[M,548,2149]"]
        MZ["带掩码的标准化<br/>逐位置的增益 γ 和偏置 β<br/>[M,548,2149]"]
        AM["序列混合：乘 λ·A<br/>A 是 2149×2149<br/>零初始化<br/>[M,548,2149]"]
        SUM["用这组权重<br/>对 H 加权求和<br/>[M,548,64]"]
        WO["W_O<br/>[M,548,64]"]
    end
    QOUT["q 加上检索结果<br/>补齐位置置零<br/>[M,548,64]"]
    QIN --> ADD --> PDMQ --> WQ --> SC --> MZ --> AM --> SUM --> WO --> QOUT
    HCTX --> WK --> SC
    HCTX --> SUM
    PDMQ -->|"残差"| QOUT
```

图 5 的读法：这一层重复两次。注入对应代码里的 `MidLayerRetrievalInjection`。查询塔的 PDM 块里，从输入到输出的恒等通路上的系数在 2 到 3 之间，另外加上门控过的混合项（FORMULATION 第八节（四））。查询状态自上而下走；$H$ 从两处进入注入，一处用来算分数，一处被加权求和。注入框里只依赖 $H$ 的两个量（$W_K$ 作用于 $H$ 的结果，以及 $A$ 的转置乘 $H$）可以每个窗口先算好，这就是"K、V 先算，再乘 Q"的写法；还可以进一步收缩成 $64\times64$ 的量。公式见 FORMULATION 第八、九节。

### （四）读出

```mermaid
flowchart TB
    QB["q̄ [M,548,64]，已过 LayerNorm"]
    META["Context 元数据的 key [M,2149,64]<br/>设备嵌入 + 时间嵌入 + 读数的线性映射"]
    HCTX["H [M,2149,64]"]
    SC["分数：两边各过一个带偏置的线性层，内积 ÷ 8<br/>[M,548,2149]"]
    MZ["带掩码的标准化<br/>[M,548,2149]"]
    AM["序列混合：λ·(A·ζ + b)<br/>A 是 2149×2149，零初始化<br/>得到每个 query 对 context 各位置的权重 ω"]
    SUM["用 ω 对 H 加权求和<br/>[M,548,64]"]
    WP["投影成标量<br/>[M,548]"]
    DH["直接头：q̄ 的线性映射，零初始化<br/>[M,548]"]
    F["网络输出 f = 两者相加 [M,548]，S 坐标"]
    QB --> SC
    META --> SC
    SC --> MZ --> AM --> SUM --> WP --> F
    HCTX --> SUM
    QB --> DH --> F
```

图 6 的读法：读出和注入是同一种结构，差别有五处：key 来自元数据，不来自 $H$；Q、K 的投影有偏置；序列混合多一个偏置 $b^r$；没有 $W_O$ 和残差，换成标量投影 $w_p,b_p$；旁边并联一个直接头。两个输出头的输入 $\bar q$ 都过了 LayerNorm，读出里另有分数标准化，所以输出是 $x_t$ 的有界函数。公式见 FORMULATION 第十节。

### （五）单序列去噪器（2026-12-16 起）

`configs/joint_*.yml` 走这条路，不经过上面的双塔、注入和读出。

```mermaid
flowchart LR
    N["高斯噪声 ε<br/>[B, N]"] --> Q["query 事件<br/>噪声状态、设备、时刻<br/>[B, N, D]，t 从 0 到 1"]
    Q --> S["拼成一条序列<br/>[B, L+N, D]"]
    A["context 事件<br/>读数、设备、时刻<br/>[B, L]"] --> C["线性投影<br/>[B, L, D]，t = 1"]
    C --> S
    S --> T["Transformer × J<br/>全注意力 + RoPE（真实秒数）<br/>AdaLN（流时间、角色）"]
    T --> O["只取 query 位置<br/>输出速度 [B, N]"]
    O -->|"欧拉法走 K 步"| Q
    O --> Y["R 个样本取平均<br/>还原到 Z 坐标 [B, N]"]
```

从左到右是一次预测。context 始终干净，只有 query 那一段被反复更新。`joint_noise_level` 这个臂在 query 事件上多输入一项：窗口内的设备均值和标准差。公式见 FORMULATION 第十八节。

## 五、训练与采样的时序

```mermaid
sequenceDiagram
    participant L as DataLoader
    participant E as encode
    participant D as denoise
    participant O as 优化器
    L->>E: 一个 batch，64 个窗口
    E->>E: 标准化，Context 塔，Query 嵌入，Last 值
    E->>D: 条件 c 和加噪状态 x_t，每个窗口抽一个 t
    D->>O: 损失，Z 坐标下的均方误差
    O->>O: 反向传播，梯度裁剪 1.0，Adam 更新
```

图 7 的读法：训练的一步。Context 塔和去噪网络各调用一次。

```mermaid
sequenceDiagram
    participant V as evaluate
    participant E as encode
    participant S as sample
    participant D as denoise
    participant M as 指标
    V->>E: 一个 batch
    E->>S: 条件 c，只算一次
    V->>D: 为算损失调用 1 次，噪声另抽
    loop R 个样本，每 4 个一组
        S->>S: 起点 x0 等于 Last 加噪声
        loop K 步
            S->>D: 当前状态 x 和 t = k/K
            D->>S: 网络输出 f
            S->>S: 欧拉更新
        end
    end
    S->>M: 还原到 Z 坐标，对样本取均值
    V->>M: 同一批 query 上的 Last 基线
    M->>V: nRMSE，CRPS，区间覆盖率
```

图 8 的读法：评估一个 batch。Context 塔仍只调用一次。去噪网络为采样调用 $\lceil R/4\rceil\times K$ 次：R1、R2 测试时 50 次，每次 $64\times4$ 行；验证时 3 次，每次 $64\times2$ 行；R5 是 1 次。为算损失还要再调用 1 次。公式见 FORMULATION 第十一、十二节。

## 六、代码模块

```mermaid
flowchart TB
    subgraph ENTRY["代码根目录"]
        RQ["run_queue.py"]
        DE["diag_eval.py<br/>diag_rollout.py"]
    end
    subgraph SRC["src/"]
        TD["train_denoiser.py<br/>检查配置、训练、评估"]
        TR["train.py<br/>读配置、建数据模块<br/>建骨架模型、调度器"]
    end
    subgraph CASAS["src/casas/"]
        QD["query_denoiser.py<br/>去噪器外壳"]
        DATA["data_module.py<br/>dataset.py<br/>single_device_dataset.py"]
        DTM["dual_tower_model.py<br/>双塔、注入、读出<br/>3556 行"]
        AUX["sample_device_normalization.py<br/>last_prediction.py<br/>flow_matching.py"]
        TF["time_features.py"]
    end
    subgraph MODELPKG["src/model/"]
        TMX["timemixer.py<br/>Context 塔的主体"]
    end
    LEG["不在这条线上：<br/>src/ 顶层其余 67 个脚本<br/>casas/ 里的 dualtower2、<br/>dlinear、evaluate 等"]
    RQ -->|"子进程"| TD
    DE --> TD
    TD --> TR
    TD --> QD
    TR --> DATA
    TR --> DTM
    QD --> DTM
    QD --> AUX
    DTM --> TF
    DTM -->|"按路径动态加载"| TMX
    style LEG stroke-dasharray: 5 5
```

图 9 的读法：箭头是"调用或导入"，从上到下越来越底层。实线框是去噪器这条线会执行到的文件。虚线框是同在 `src/` 里、这条线到不了的代码；`casas/` 里还有 `context_metadata_self_attention`、`separate_objectives`、`data_reader`、`utils`。`diag_bias.py` 和 `diag_blocks.py` 只读预测导出，不导入 `src/`，没有画。

有几个文件图上没有画，移动或删除文件之前要知道：

- `src/casas/dualtower1.py`：它的类没有被使用，但 `casas/__init__.py` 第 7 行在导入包时会导入它。要移走它，先改 `__init__.py`。同样被顺带导入的还有 `casas/tfmixer_backbone.py`、`casas/losses.py`、`casas/metrics.py`。
- `src/casas/task.py`：`casas/__init__.py` 第 2 行导入它，`train.py` 建 query 配置时调用其中的 `apply_task_config`。
- `src/prediction_comparison.py`：`train.py` 在模块顶层导入它（第 32 行）。这条线不调用它的函数，但缺了它 `train.py` 导入失败；它还让 matplotlib 成为必需的依赖。
- `src/config.py`：`timemixer.py` 第 5 行 `from config import cfg`，导入时会读第二个配置文件 `src/config.yml`。
- `src/model/model.py`：**没有**被导入。`timemixer.py` 里的 `from .model import init_param` 被 `dual_tower_model.py`（164–191）临时搭的一个替身模块接住。`init_param` 只在没被使用的工厂函数里调用，所以 context 塔用的是 PyTorch 的默认初始化。

各文件的职责：

| 文件 | 职责 | 对应的 FORMULATION 小节 |
|---|---|---|
| `src/train_denoiser.py` | 配置检查、开训前检查、训练循环、评估、指标 | 十二、十三 |
| `src/train.py` | 读配置、建数据模块、建 B 的骨架模型、学习率调度器、随机种子 | 十二 |
| `src/casas/query_denoiser.py` | 去噪器外壳：`encode`、`denoise`、`loss`、`sample` | 八（二）（三）、十（二）、十一 |
| `src/casas/joint_denoiser.py` | 单序列去噪器：`encode`、`denoise`；损失和采样继承 `query_denoiser.py` 的 `FlowDenoiser` | 十八 |
| `src/casas/dual_tower_model.py` | 设备嵌入、context 塔的包装、查询塔、注入、MAHV 读出 | 七（一）（五）、八、九、十 |
| `src/model/timemixer.py` | TimeMixer：多尺度输入、PDM 块 | 七（二）到（四） |
| `src/casas/time_features.py` | 时间嵌入 | 七（一） |
| `src/casas/sample_device_normalization.py` | 样本内逐设备标准化 | 五（二） |
| `src/casas/last_prediction.py` | Last 值；另有旧实验的门控和残差函数 | 六 |
| `src/casas/dataset.py`、`data_module.py` | 事件流、锚点、context 和 query 的构造、固定训练期标准化 | 四、五（一） |
| `src/casas/single_device_dataset.py` | 这条线只用到其中组 batch 的补齐函数（context 左侧补齐） | 四（三） |
| `src/config.py`、`src/config.yml` | 第二个配置文件，`timemixer.py` 导入时读取 | 十四（四）第 11 条 |
| `src/build_semantic_device_embeddings.py` | 离线生成设备文本向量；不在训练流程里 | 七（一） |

要知道的三件事：

1. **`dual_tower_model.py` 里有很多这条线不会执行的分支。** 它保留了历次实验的模式开关。读的时候从 `query_denoiser.py` 的 `encode` 和 `denoise` 出发，只看被调用到的函数。
2. **`timemixer.py` 是按路径动态加载的**，先在项目根目录的上一级找，再在项目内找（`_load_src_timemixer_class`）。目录摆放不同，加载到的可能不是同一个文件。
3. **规模。** 整个代码目录有 112 个 Python 文件（`src/` 99 个，根目录 8 个，`tests/` 5 个）。从 `train_denoiser.py` 出发，`src/` 里被导入的是 20 个文件、11,343 行；加上 7 个根目录脚本是 27 个文件、11,913 行。统计口径见 [STATUS.md](STATUS.md) 第四节（三）。

## 七、运行流程

```mermaid
flowchart TB
    A["make_configs.py<br/>由 B_reference.yml<br/>生成 R1 到 R5 的配置"]
    B["configs/臂名.yml"]
    C["run_queue.py 臂名 …<br/>最多 2 个并行<br/>两次启动间隔 240 秒<br/>有 12 GB 空闲显存才启动"]
    D["开训前检查 --preflight"]
    X["这个臂标记为 failed"]
    E["训练 --train<br/>每个 epoch：训练，<br/>缩减预算的验证，存最好的"]
    F["载入最好的 checkpoint<br/>用完整预算导出<br/>验证集和测试集"]
    G["output/臂名/"]
    H["diag_eval.py<br/>换步数和样本数<br/>重新评估"]
    I["diag_bias.py<br/>diag_blocks.py<br/>离线分析预测导出"]
    J["diag_rollout.py<br/>分块 rollout"]
    A --> B --> C --> D
    D -->|"退出码为 0"| E --> F --> G
    D -->|"失败"| X
    G --> H
    G --> I
    G --> J
```

图 10 的读法：从上到下是一个实验臂正常走完的流程。`make_configs.py` 只生成 R1 到 R5；两个 S300 配置由 `make_configs_s300.py` 从 R1、R5 生成；R0 的两个配置是手工文件。

`run_queue.py` 启动时检查：同名队列没有在跑（锁文件和状态文件）、每个臂的配置文件存在、输出目录不存在。启动每个臂之前检查：并行数不超过 2、距上一次启动满 240 秒、空闲显存大于 12 GB。开训前检查的退出码是 0 才训练。它不检查实验卡，不记录代码版本。

一次训练正常结束后，在 `output/臂名/` 下留下的文件：

| 文件 | 内容 |
|---|---|
| `config.json` | 运行时实际使用的配置 |
| `normalization.json` | 每个设备的固定训练期均值和标准差，以及各量的单位 |
| `training_history.json` | 每个 epoch 的学习率、训练损失、验证指标 |
| `checkpoints/best_model.pt` | 验证指标最好的那个 epoch 的权重和配置 |
| `best_model_val_metrics.json`、`best_model_test_metrics.json` | 完整预算下的指标，含逐房屋、逐设备分组和 Last 基线 |
| `best_model_val_predictions.csv.gz`、`best_model_test_predictions.csv.gz` | 每个有效 query 一行：目标、预测、Last，Z 坐标和原始单位各一份 |
| `best_model_test_context_zero_metrics.json` | 把 $H$ 置零后的测试指标。训练结束时的这一次只用一半的样本数（R1、R2 是 10 个）；`--evaluate` 路径用全部 |
| `best_model_test_steps3_metrics.json` | 采样 3 步的测试指标（只有 $K>3$ 的臂有） |
| `training_summary.json`、`progress.json` | 汇总与进度。进程被杀时 `progress.json` 不会更新，不能当作最终状态 |

实际只有 R2 和 R5 走完了这个流程。R1 在导出阶段中断，S300_R1 和 S300_R5 在导出前被停，R3 被终止，R4 没有通过开训前检查（状态表见 FORMULATION 第十一节（四））。R1 和两个 S300 的指标在 `output/臂名/diag/`，由 `diag_eval.py` 生成，文件名是 `<切片>_steps<K>_samples<R>_metrics.json`。

B 和 last_residual 两个参照臂走另一条路：`run_r0.py` 调用 `src/train.py`，再用 `src/casas/evaluate.py` 离线打分。

## 八、实验谱系

```mermaid
flowchart TB
    S0["9-24 严格口径第二轮<br/>Last 0.478（改正后 0.484）· 常数 0.647<br/>单房屋 0.753 · 联合 0.787<br/>留出 0.831"]
    N1["10-3 逐设备的固定训练期标准化<br/>0.593"]
    BB["10-9 B：再加样本内逐设备标准化<br/>0.558，11-01 复跑 0.578"]
    GG["10-10 分类门控<br/>0.540，本地没有结果文件"]
    LR["10-10 last_residual<br/>11-01 复跑 0.496"]
    FMH["10-21 在 B 外面接流匹配头<br/>0.675"]
    QD["11-01 查询塔去噪器"]
    R1["R1：起点 Last 加噪声，回归终点减起点<br/>0.503"]
    R2["R2：起点 Last 加噪声，回归终点<br/>10 步 0.788，1 步 0.595"]
    R5["R5：确定性一步<br/>0.546"]
    R3["R3 纯噪声起点：<br/>第 12 个 epoch 被终止<br/>R4：开训前检查没通过"]
    S3["11-30 五分钟单块 S300<br/>查询集合不同，Last 是 0.435<br/>S300_R1 0.446 · S300_R5 0.479"]
    RO["11-30 分块 rollout<br/>自由 rollout 比一次预测差"]
    S0 -->|"口径改成 P1"| N1 --> BB
    BB --> GG
    BB --> LR
    BB --> FMH
    BB --> QD
    QD --> R1 & R2 & R5 & R3
    R1 --> S3
    R5 --> S3
    R1 --> RO
    R5 --> RO
```

图 11 的读法：从上到下是时间顺序，箭头表示"在它的基础上改"。数字都是 hh103 测试集的合并 nRMSE，单次结果。口径 P1、30 分钟跨度下 Last 是 0.485：在 30 分钟的查询集合上，10-3 之后的每一个模型数字都高于它。S300 是另一个查询集合，它的两个数要和它自己的 Last 0.435 比，也都高于。第一行是严格口径：它的 Last 和常数基线可以与后面对照，模型的数字不能直接比（FORMULATION 第十三节（四））。

图上没有画的：严格口径 9-23 的首轮，单房屋、联合、留出是 1.155、1.743、2.124（旧分母，按 9-24 的分母重算是 0.875、1.235、1.470）；9-25 的第三轮把训练段加到 90 天，只跑了单房屋，0.803 对常数 0.590（分母又不同）；10-9 那一轮除了 B（0.558）还有一个不做模型内归一化的臂，0.564。数字的来源见 [STATUS.md](STATUS.md) 第八节。

各轮对应的服务器目录：

| 轮次 | 目录 |
|---|---|
| 9-23 严格口径首轮 | `/root/autodl-tmp/smart_home_nightly_20260923/` |
| 9-24、9-25 严格口径第二、三轮 | `/root/serverC_two_tower/output/exp_strict_hh103_tail_ctx_20260924/`、`exp_strict_hh103_d90_tail_ctx/`；`hh103_diag_20260925` 是之后的诊断 |
| 10-3 | `hh103_per_device_train_norm_20261003` |
| 10-5 | `hh103_inverse_affine_20261005`，10-9 那一轮的代码基线；它自己的结果没有核对 |
| 10-9 B | `hh103_norm_ablation_20261009` |
| 10-10 门控与 last_residual | `hh103_b_round2_20261010`；`hh103_separate_gate_expert_20261011` 是之后的一轮，没有产出合并的预测 |
| 10-21 流匹配头 | `hh103_flow_matching_20261021` |
| 11-01 起 | `hh103_query_denoiser_20261101` |

## 九、事实存放在哪里：现状与目标

```mermaid
flowchart LR
    subgraph SERVER["AutoDL 服务器"]
        D1["按日期命名的代码目录，每轮一份<br/>smart_home_nightly_20260923<br/>hh103_diag_20260925<br/>hh103_per_device_train_norm_20261003<br/>hh103_inverse_affine_20261005<br/>hh103_norm_ablation_20261009<br/>hh103_b_round2_20261010<br/>hh103_separate_gate_expert_20261011<br/>hh103_flow_matching_20261021<br/>hh103_query_denoiser_20261101，在用，不在 Git 里"]
        D2["serverC_two_tower<br/>EXPERIMENT_LOG.md，停在 9-25<br/>METHOD_FORMULATION.md，写于 8-13<br/>设备文本向量"]
        D3["Smart-Home-Assistant-pushu<br/>Git 工作区，停在 10-11 的快照"]
        D4["数据切分文件"]
    end
    GH["GitHub 远端<br/>分支 smart-home-dual-tower"]
    FS["飞书文件夹<br/>会议纪要、周报、总结"]
    CD["Claude 文档<br/>11-09 的公式文档"]
    MEM["AI 助手的记忆和对话记录"]
    D3 --> GH
    D1 -.->|"手工抄数字"| FS
    D1 -.->|"手工抄公式"| CD
    D1 -.-> MEM
```

图 12 的读法：这是现状。同一条事实可能出现在四五个地方，彼此之间靠手工同步（虚线）。在用的代码和 Git 没有连线。

```mermaid
flowchart TB
    OLD["旧的按日期命名的目录<br/>只读"]
    REPO["Git 仓库<br/>Time-Series-Forecasting<br/>里的 Two-tower/ 目录<br/>代码 · 配置 · 文档<br/>实验卡 · 结果小文件"]
    WS["服务器工作目录<br/>仓库的克隆<br/>唯一可写的代码目录"]
    DATA["数据切分文件<br/>清单在 data/MANIFEST.yaml"]
    RUNS["runs/<br/>checkpoint 和预测导出<br/>不进 Git"]
    FS["飞书：周报和会议材料<br/>只转载仓库里已有的数字<br/>写明提交号"]
    OLD -.->|"在 EXPERIMENT_LOG.md 里各登记一行，不合并"| REPO
    REPO -->|"克隆"| WS
    WS -->|"提交"| REPO
    DATA --> WS
    WS --> RUNS
    REPO -->|"转载"| FS
```

图 13 的读法：这是目标。仓库是唯一的事实来源，其他地方只引用它。迁移步骤见 [STATUS.md](STATUS.md) 第六节（一），目录规则见 [PROJECT_STANDARD.md](PROJECT_STANDARD.md) 第二节。

## 十、图与公式的对应

| 图 | 内容 | FORMULATION 的小节 | 主要代码 |
|---|---|---|---|
| 图 1 | 系统全景 | — | `train_denoiser.py` 的 `main` |
| 图 2 | 样本构造 | 四、五（一） | `casas/dataset.py` |
| 图 3 | 模型总览 | 五（二）、六到十一 | `casas/query_denoiser.py` |
| 图 4 | Context 塔 | 七 | `model/timemixer.py` |
| 图 5 | 查询塔的一层与注入 | 八（三）（四）、九 | `casas/dual_tower_model.py` 的 `PastDecomposableMixingBlock`、`MidLayerRetrievalInjection` |
| 图 6 | 读出 | 十 | `casas/dual_tower_model.py` 的 `_metadata_attention_temporal_weight` |
| 图 7 | 训练的一步 | 十一（一）（二）、十二 | `QueryTowerDenoiser.loss`、`train_epoch` |
| 图 8 | 采样 | 十一（三） | `QueryTowerDenoiser.sample`、`evaluate` |
| 图 9 | 代码模块 | 十六 | — |
| 图 10 | 运行流程 | 十二 | `run_queue.py`、`train_denoiser.py` |
| 图 11 | 实验谱系 | 十一（四）、十五 | — |
| 图 12、图 13 | 事实存放在哪里 | — | — |

## 修订记录

| 日期 | 内容 |
|---|---|
| 2026-12-03 | 第一版 |
| 2026-12-03 | 交叉核查后修订。图 1 补 hh103 训练段的用途；图 2 补锚点的第三个条件；图 4 改成尺度 0 不做平均；图 8 补损失调用；图 9 改正不在这条线上的文件名单，补四个没有画的文件；图 10、图 11 按实际运行状态改正；输出文件表注明只有 R2、R5 走完 |
| 2026-12-03 | 第二轮核查后修订。图 3 补读出 key 的来源；图 2 说明改为三个 collate 函数；图 9 补 `casas/task.py`；图 11 标明三个模型各是哪个，补旧分母和第三轮；目录表和图 12 补 9-23 首轮的目录；补缩写 |
| 2026-12-16 | 加单序列去噪器：第四节（五）和模块表一行 |
