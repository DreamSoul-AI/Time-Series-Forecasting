# AI 助手硬规则 Agent Rules

给 AI 助手（Claude Code、Codex 等）的硬规则。人也适用。完整规范在 `docs/PROJECT_STANDARD.md`，本文件只写必须先知道的事。`CLAUDE.md` 只写一行：`@AGENTS.md`。

## 1. 项目一句话

用六栋 CASAS 住宅（hh101 到 hh106）的光照传感器事件流，预测未来 30 分钟内每个真实事件的读数；重点是没见过的房屋（现在留出 hh103）。模型是双塔 TimeMixer 加 MAHV 检索读出，外面包一层查询塔去噪器。

## 2. 开工前按顺序读

1. 本文件。
2. `docs/STATUS.md`：现在在哪，导师要什么，下一步是什么。
3. `docs/PROJECT_STANDARD.md`：完整规范。
4. `docs/FORMULATION.md`：模型在数学上算了什么。任何关于模型的说法以它和代码为准。
5. `docs/ARCHITECTURE.md`：模块、数据流、运行流程。
6. 要动的那个实验的 `experiments/<实验目录>/CARD.md`。

你的记忆和上一次对话不是事实来源。引用数字前先打开对应的结果文件。

## 3. 硬规则

1. **没有实验卡不训练。** 预计超过 2 个 GPU 小时的运行，必须先有填好的 `CARD.md`、通过的开训前检查和负责人的同意。
2. **改数学先写公式。** 改变模型、损失、采样或训练过程的数学，先写改动说明（`docs/templates/CHANGE_PROPOSAL.md`），负责人确认后才写代码。同一次提交里更新 `docs/FORMULATION.md`。
3. **不许悄悄改口径。** 数据切分、归一化统计来源、查询集合、指标定义、基线定义，只有导师能批准改。发现口径有问题就写进 `docs/STATUS.md`，不要自己"顺手修掉"。
4. **不复制目录，不复制文件。** 新一轮实验是一个分支加一个 `experiments/` 目录。不新建 `xxx_v2.py`、`xxx.bak`，不把整份配置复制一遍再改一行。
5. **一次只改一个因素。** 实验配置只写与基准的差异。差异超过一处就拆成两个实验。
6. **基线同批。** 报任何模型数字，旁边必须有同一批查询上的 Last、设备均值常数和均值收缩三个基线。见过的房屋和没见过的房屋分开报。
7. **如实记录。** 负结果、被打断的运行、单个 seed、没做的事，都写进实验卡和 `docs/EXPERIMENT_LOG.md`。不删失败记录，不只报好的结果。
8. **负责人是人。** 你起草的公式、图和结论，要标注出处（文件加函数名），让负责人能逐条核对。负责人复述不出来的内容不进汇报。
9. **结论要落盘。** 对话结束后还需要的东西写进仓库文件，不留在对话里。

## 4. 可以直接做的事

读代码和文档；跑测试和开训前检查；不改变输出的重构（要验证固定 batch 上输出逐位一致）；对已有导出文件做离线分析；起草公式、结构图、实验卡。

## 5. 必须先问负责人的事

启动超过 2 个 GPU 小时的运行；二级及以上改动的代码实现；`git push`；修改飞书或其他共享文档；删除或移动服务器上的任何目录。

## 6. 命令

服务器上 `python` 不在 PATH，用 `/root/miniconda3/bin/python`（下面记作 `$PY`）。所有命令在代码根目录执行。

```bash
# 测试。现在能跑的是 test_denoiser.py 和 test_joint_denoiser.py（单序列模型）；test_queue.py、test_flow.py、test_loss_space.py
# 依赖本地代码副本里没有的文件（queue_after_b.py、configs/flow_velocity.yml），很可能跑不过
$PY -m pytest tests/test_denoiser.py -q

# 开训前检查：一个 batch 的前向、反向、采样，只打印不落盘（默认动作）
$PY src/train_denoiser.py --config configs/<臂名>.yml

# 训练：输出目录已存在时会拒绝启动
$PY src/train_denoiser.py --config configs/<臂名>.yml --train

# 用已有 checkpoint 重新评估到一个新目录
$PY src/train_denoiser.py --config configs/<臂名>.yml --evaluate <ckpt> --output <新目录>

# 诊断（只推理）
# --runs 必填，每项是一组逗号分隔的设置，可用的键：steps、samples、context_zero、export、stride
$PY diag_eval.py --config configs/<臂名>.yml --checkpoint <ckpt> --output <目录> --split val --runs steps=1,samples=20,export=1
$PY diag_bias.py <predictions.csv.gz>
$PY diag_blocks.py <predictions.csv.gz>
$PY diag_rollout.py --config configs/<臂名>.yml --checkpoint <ckpt> --output <目录>

# 推送：服务器的代理变量会让 push 失败，要去掉
env -u HTTP_PROXY -u HTTPS_PROXY git -c http.version=HTTP/1.1 push
```

后台任务不要写成 `cd X && cmd &`，会让 ssh 挂住；用 `nohup` 加 pid 文件。无卡开机只有 0.5 个 CPU 核，不要在无卡模式下跑整批推理。

## 7. 过渡期的现状（迁移完成后删除本节）

截至 2026-12-03：

- 实验是在服务器的 `/root/autodl-tmp/hh103_query_denoiser_20261101/` 里跑的，这个目录**不是** Git 仓库。里面的代码已原样提交为 `2d68bc8`。
- Git 工作区在 `/root/Smart-Home-Assistant-pushu`（远端 `DreamSoul-AI/Time-Series-Forecasting`，公开仓库，分支 `smart-home-dual-tower`）。
- 仓库内加载错 TimeMixer 的问题已在 12-03 修复。仓库内 `tests/test_denoiser.py` 15 项通过；其余测试里还有 19 项失败和 `test_shapes.py`、`test_queue.py` 两个收集错误，原因没有逐个查。
- 迁移完成前：不在非 Git 目录里做新的模型改动；不再新建按日期命名的代码目录；已有的按日期命名的目录只读。迁移步骤见 `docs/STATUS.md` 第六节。

## 8. 容易踩的坑

- context 是左侧补齐，最新事件在序列末端（下标 2148）；query 是右侧补齐。
- 锚点事件自己的读数既不在 context 里，也不是预测目标。
- `nRMSE` 是"固定训练期 z 空间"里的 RMSE，没有再除以别的量。hh103 的 z 空间用的是 hh103 自己训练段的均值和标准差，所以现在的口径是"目标房屋训练期统计校准"，不是严格的零样本。
- 配置里有不少键在去噪器这条线上不生效（见 `docs/FORMULATION.md` 第十四节）。改一个键之前，先确认代码真的读它。
- `train_denoiser.py` 不保存代码版本。在 `run_meta.json` 落地之前，每次运行手工把提交号写进实验卡。

## 9. 什么叫做完

- 能跑的测试全过（现状见第 6 节；跑不过的在实验卡里写明）。
- 改了数学就改了 `docs/FORMULATION.md`，改了结构就改了 `docs/ARCHITECTURE.md`。
- 实验卡的结果和判读已填，`docs/EXPERIMENT_LOG.md` 加了一行。
- `docs/STATUS.md` 里对应的待办已更新。
- 向负责人报告时写清：做了什么、没做什么、哪些没验证。
