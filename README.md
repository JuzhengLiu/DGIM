# DGIM：定制 RepViT 与训练期 DINOv3 引导

当前版本 **v34**。新启动的预训练和微调默认使用 PyTorch AdamW，权重衰减为 0.1。[作者代码](https://github.com/LotrL/DGIM) · [版本记录](CHANGELOG.md)

v23 及更早版本已完成的 CAdamW 实验保留原优化器和权重衰减 0.01。复现历史结果时使用对应版本和运行目录中的配置；开始 AdamW 对照时使用新运行目录，以便独立保存两阶段权重和逐轮评测。

### v34 固定 D13 第 6 轮的论文实验

主模型固定为 v31 D13 微调第 6 轮，来自 A3 LSNet 预训练第 20 轮。DGIM 对照只加载作者的 `dgim_512.ckpt`。训练设置见 [v34_train.yml](configs/v34_train.yml)，沿用 batch 4、AdamW、种子 66 和原数据顺序。W01 从门控输入移除双向仿射残差，W02 移除精匹配窗口的四个峰形特征。P08 和 P40 仅将负向修正上限设为 0.8 和 4.0，复用 1.6、2.4、3.2。各组微调 8 轮，固定第 6 轮比较。Z256 单独从头训练 20 轮后再微调，缓存、数据清单、检查点与 512 分开。

在各自的 tmux 窗口中运行前两行，两卡完成后再运行第三行。默认每张卡串行，显存允许时在前两行末尾加 `--jobs 2`。相同命令可从已完成轮次继续。小测另指定运行目录并加 `--smoke-pairs 8`。

```bash
python tools/run_v34_train.py --gpu 0 --run-dir ../DGIM_outputs/training/v34 --arms W01 P08
python tools/run_v34_train.py --gpu 1 --run-dir ../DGIM_outputs/training/v34 --arms W02 P40
python tools/run_v34_train.py --gpu 0 --run-dir ../DGIM_outputs/training/v34 --arms Z256
```

[公开评测说明](tools/v34_external/README.md)列出各模型的代码和权重、计时范围以及可视化命令。评测按匹配置信度最多取 4096 对，在同一 512 坐标系内使用 5 像素阈值，每对图像至少 20 个正确匹配才算成功。主指标在图对上等权平均。

### v33 四组 DINOv3 引导的 LSNet 微调

使用 [v33_full.yml](configs/v33_full.yml) 从相同的 A3 P20 独立微调。两张卡各并行两组，每组 batch 4、AdamW、种子 66，8 轮中每轮均保存权重并在同卡评测 890 对。先在本机路径配置中确认 `v30_lsnet_pretrain_dir` 和 `teacher_cache_dir`，在训练环境的仓库根目录执行以下命令。

```bash
bash scripts/start_v33_tmux.sh ../DGIM_outputs/training/v33_finetune_20261218
tmux attach -t xipipei
```

恢复时沿用原运行目录。每卡的 `gpu0` 或 `gpu1` 下保存总日志 `tmux.txt`、各组 `finetune.txt` 和 `epoch_metrics.xlsx`，两卡共用 `best_epochs.xlsx`。完整权重由各卡 `paths.yml` 中的 `checkpoint_dir` 定位。

| 显卡 | 组别 | 相对 D13 的改动 |
|---|---|---|
| GPU 0 | T1 | 两图独立选用 5、9、13 格邻域，先取两侧共有邻居，再单侧补齐。 |
| GPU 0 | T2 | 在可信邻居中蒸馏粗置信度与可靠性相乘后的相对拟合权重。粗置信度不接受蒸馏梯度。 |
| GPU 1 | T3 | 在可信集合内重新分配相同的总权重。教师建议降低双向中心投影的平均像素误差且拟合稳定时，才蒸馏该组相对权重。 |
| GPU 1 | T4 | 以 0.08 乘以错误候选的软拦截率来调整 94% 正确峰保留约束。该倍率停止梯度。 |

T2–T4 采用 N03 自适应邻域。T1、T4 沿用 D13 的蒸馏目标。四组读 DINOv3 ConvNeXt-Large 缓存的强度均为 0.5、1、1、1、1、0.5、0、0。`teacher: false` 只关闭旧版预训练教师。评测不读教师与几何真值作为模型输入。

逐轮表中 `geo_teacher_fraction` 为实际接受蒸馏的比例，`geo_eligible_fraction` 为验证前比例。`geo_kl_grad` 是按候选统计的未加权 KL 对邻居分数的梯度范数均值。T3 的 `geo_student_px`、`geo_proposal_px` 在可验证的相同候选上比较，`geo_gain_px` 只统计采纳建议的候选。T4 的 `gate_weight` 已含 0.08。所有这些训练统计均按批次记录，再按批量大小汇总。

### v32 从 LSNet P20 开始的 D13 改进与消融

本轮使用 v31 D13 的邻域几何与邻居蒸馏结构。16 组均从 A3 预训练第 20 轮独立初始化，各自只微调 8 轮。按 [v32_full.yml](configs/v32_full.yml) 同时启动两张卡，每卡每批并行两组。详见[各组改动、动机和评测方法](docs/D13_v32.md)。

在 `configs/paths.local.yml` 确认 `v30_lsnet_pretrain_dir` 指向已保存 A3 P20 的目录，`teacher_cache_dir` 指向干净图像的 DINOv3 ConvNeXt-Large 缓存。激活训练环境，在项目根目录执行以下命令。中断后恢复沿用同一目录。

```bash
bash scripts/start_v32_tmux.sh ../DGIM_outputs/training/v32_finetune_20261217
tmux attach -t xipipei
```

两卡的逐轮权重、同卡评测、Excel、日志和综合最佳轮选择沿用下方 v31 规则。跨组比较时也要查看 D13 同轮的正确点保留、错误放行和覆盖格数。

### v31 从 LSNet P20 开始的 16 组微调

在 [paths.yml](configs/paths.yml) 或本机 `configs/paths.local.yml` 的 `v30_lsnet_pretrain_dir` 中指定 v29 A3 的 P20 权重所在目录。所有组都从这份匹配器独立初始化，微调 8 轮，每轮保存完整状态，随后在同卡评估 890 对。使用 [v31_full.yml](configs/v31_full.yml) 中的 AdamW、batch 4、种子 66、正常亚像素梯度。第 1–5 轮学习率 0.000125，第 6–8 轮 0.0000625。

| 批次 | GPU 0 同时运行 | GPU 1 同时运行 |
|---|---|---|
| 1 | M01 邻域几何、M07 分层抽窗 | M02 窗口可行性、M06 逐图精度与正确点保留 |
| 2 | M04 单向粗冲突排序、M09 局部仿射对齐 | M12 外观扰动、M03 窗内三峰纠错 |
| 3 | D13 邻居权重蒸馏、M11 动态分支低学习率 | D14 共视蒸馏、M08 双端相关面回归 |
| 4 | D15 难负例排序蒸馏、M10 局部自相似 | D16 跨增强分布蒸馏、M05 端点冲突分配 |

D13、D14、D15、D16 分别对应 M01、M02、M04、M12。四组独立使用干净图像的 DINOv3 ConvNeXt-Large 缓存。教师损失系数分别为 2.0、0.065、0.0038、0.0045，再乘当轮强度 0.5、1、1、1、1、0.5、0、0。第 7 轮起不读取缓存。推理只使用学生。各组的 `teacher: false` 关闭旧版预训练引导。逐轮损失中 `guide/fine_aux` 已包含 `loss_teacher`。

在训练环境和仓库根目录执行。恢复时沿用原目录，跳过已完成组并从各自检查点继续。单组失败不阻断其他组。

```bash
bash scripts/start_v31_tmux.sh ../DGIM_outputs/training/v31_finetune_20261216
tmux attach -t xipipei
```

在运行目录查看 `best_epochs.xlsx` 和 `best_epochs.json`。按每组已完成的第 1–8 轮动态选出综合最佳轮，另列最高 Pre 轮及全部记录。先选 Pre 严格高于 A1 F11 且平均正确数、成功对数、RMSE 均不退步的轮次。同一档按综合分排序，Pre 每高出参照一个百分点加一分，平均正确数每少 100、成功对每少 5、RMSE 每多 0.05 px 各扣一分，按实际差值连续计算。成功率与成功对数只计一次。参照值和权重在 `selection` 中，综合分是本次实验的选优约定。

两卡各自的 `gpu0/`、`gpu1/` 包含 `tmux.txt`、`queue.txt`、各组的 `finetune.txt` 和 `epoch_metrics.xlsx`。权重位置见各卡 `paths.yml`。评估在匹配完成后利用真值诊断。窗口与选峰统计按截断前的离散网格计算，亚像素修正按 5 px 判断。最终指标、16×16 源图覆盖和四档校准误差按至多 4096 点计算。逐对 JSON 保存按置信度降序排列的正确标记位，便于后续按相同输出量比较。

### v30 只微调 LSNet 的八组细匹配实验

用 [v30_full.yml](configs/v30_full.yml) 启动两张卡，每张卡同时训练两组。每组使用正常亚像素梯度、种子 66、batch 4、AdamW、全量数据和 8 轮微调。第 1–5 轮学习率为 0.000125，第 6–8 轮为 0.0000625。每轮保留一份检查点，在本卡排队评测 890 对图像并更新 Excel。

| 显卡 | 第一批并行 | 第二批并行 |
|---|---|---|
| GPU 0 | L2 错误峰值监督、L4 局部描述子幅值校准 | L6 教师加权错误峰值、L5 深浅层自适应融合 |
| GPU 1 | L1 原始微调、L8 局部关系蒸馏 | L3 匹配可靠性预测、L7 跨模态三元组蒸馏 |

将 v29 A3 的 P20 和 P25 放到 [paths.yml](configs/paths.yml) 中的 `v30_lsnet_pretrain_dir`，也可在 `configs/paths.local.yml` 指定现有目录。L1 用 P20，其余组用 P25。首次只加载匹配器，后续每轮恢复本组完整状态。L3 和 L5 的新增分支从恒等映射开始。

L6、L7、L8 按 `fine_study.TEACHER_SCHEDULE` 使用干净图像的 DINOv3 ConvNeXt-Large 缓存，学生接收原有的微调增强。强度依次为 0.5、1、1、1、1、0.5、0、0。最后两轮不读取缓存，L6 继续 L2 的基础监督。各组的 `teacher: false` 只关闭原有预训练教师。推理均无需教师。工作簿的 `guide/fine_aux` 是加权后辅助项，L6 的 `guide/teacher_delta` 是相对同一批无教师困难负样本损失的差值，可为负数。

激活训练环境，在仓库根目录运行以下命令。恢复实验时使用相同目录，修改配置后另选新目录。单组失败时同卡其余实验继续，重启会跳过已完成组。

```bash
bash scripts/start_v30_tmux.sh ../DGIM_outputs/training/v30_finetune_20261216
tmux attach -t xipipei
```

在实验目录的 `gpu0`、`gpu1` 下查看 `tmux.txt`、`queue.txt`、各组的 `finetune.txt` 和 `epoch_metrics.xlsx`。每张卡的 `paths.yml` 记录该批权重的独立存放目录。

### v29 双卡同步切换训练阶段

[六组配置](configs/v29_full.yml) 沿用 v28 的 512×512 灰度输入、FP32、种子 66、AdamW 和无教师设置。两张卡各执行两批实验。每批完成本阶段所有轮次与评测后才进入下一批。

| 显卡 | 第一批并行，各 batch 4 | 第二批单跑，batch 8 |
|---|---|---|
| GPU 0 | A1 RepVGG 和 A2 RepVGG 关闭亚像素梯度 | B2 LSNet＋弱抗混叠＋R2＋R4 |
| GPU 1 | A3 LSNet 和 A4 LSNet 关闭亚像素梯度 | B1 LSNet＋弱抗混叠 |

两张卡都完成全部 25 轮预训练及评测后，再按表中顺序分别从各自 P25 微调 25 轮。提前完成的卡显示 `waiting_for_pretrains`，等待另一卡写完最后一份评估和工作簿。每轮保存检查点并在本卡评测 890 对图像。同卡评测串行，每个并行训练进程的 PyTorch 显存分配额度为整卡的 45%。

B1 和 B2 在 1/4 到 1/8 降采样前混入 12.5% 低通特征。B2 的 R2 根据两层特征调节 1/4 通道，初始为恒等映射。R4 在倒数第二个 1/8 块的局部分支、SE 之前加入一个零系数起步的 7×7 深度卷积。B2 比 B1 多 27,349 个可训练参数。比较这两组可观察 R2 与 R4 的共同作用。

在服务器仓库根目录激活 `ljz` 后运行。续跑使用相同的目录，另开实验请换新目录。

```bash
bash scripts/start_v29_tmux.sh ../DGIM_outputs/training/v29_full_20261214
```

脚本创建 `xipipei:v29-gpu0` 和 `xipipei:v29-gpu1`。实验根目录下的 `protocol.yml` 与 `train.yml` 固定配置和训练清单。每张卡各有 `gpuN/tmux.txt`、`gpuN/state.yml`、`gpuN/epoch_metrics.xlsx`，各实验另有 `pretrain.txt`、`finetune.txt` 和逐轮 `metrics/`。权重保存在 `checkpoint_dir/v29/<实验目录哈希>/<实验名>/<阶段>/gpuN/`。

### v28 亚像素梯度对照与 LSNet 改进

[六组配置](configs/v28_full.yml) 均关闭 DINOv3，使用 512×512 灰度输入、FP32、AdamW、种子 66 和粗匹配层的梯度检查点。每张卡独立按表内顺序完成全部预训练，再按相同顺序微调。各组从头预训练 25 轮，微调从本组 P25 的匹配器参数开始，使用新的优化器再训练 25 轮。

| GPU | 第一组 | 第二组 |
|---|---|---|
| 0 | RepVGG 正常梯度与 `_nograd` 并行，各 batch 4 | LSNet 正常梯度与 `_nograd` 并行，各 batch 4 |
| 1 | LSNet 弱抗混叠，batch 8 | LSNet 跨尺度通道门控，batch 8 |

GPU 0 每组有两个独立进程，各自保存优化器与权重。两路完成当前阶段和评测后才切换到下一组。同卡评测排队执行。每张卡的内层列表指定并发组，显存不足时可以在新实验中把两项拆成两个单项列表。

并发组的 `parallel_memory_fraction: 0.45` 让每路 PyTorch 分配器最多使用整卡的 45%，限制 cuDNN 临时工作区，给另一进程和 CUDA 上下文留出空间。即使同伴已完成或正在评测，训练进程也使用相同额度。若实际张量需求超过进程额度，仍可能出现 OOM。单进程组和推理不设此额度。31.5 GB 仅作整卡记录参考，超过后不会自动停止。

- `no_grad: true` 在两个阶段都设置 `DGIM.FINE.NO_GRAD_MATCH`，覆盖整个 `get_fine_match`。亚像素 MLP 保留前向计算和损失记录，其权重保持初值，亚像素损失也不再回传到上游特征。粗匹配与细匹配置信度损失仍训练。只在同骨干、相同 batch 内比较该开关。
- 弱抗混叠只在 1/4 到 1/8 降采样前混入 12.5% 低通特征，保留细匹配的 1/4 原特征。跨尺度门控使用 1/2、1/4 两层信息调节 1/4 通道，初始为恒等映射。两项分别与相同 batch 的 LSNet 无教师基线比较。

需要启动正式训练时，在仓库根目录激活 `ljz` 后执行以下命令。中断后同一命令可接续，另开实验请更换目录。

```bash
bash scripts/start_v28_tmux.sh ../DGIM_outputs/training/v28_full
```

脚本在 `xipipei` 创建 `v28-gpu0` 和 `v28-gpu1` 窗口。实验目录保存 `train.yml` 和 `protocol.yml`。每张卡的 `gpu0/` 或 `gpu1/` 中有 `tmux.txt`、`state.yml` 和 `epoch_metrics.xlsx`。每组的 `pretrain.txt`、`finetune.txt` 与 `metrics/` 记录实际训练、逐轮损失及 890 对测试结果。每轮检查点存入 `checkpoint_dir/v28/<实验目录哈希>/<组名>/<阶段>/gpuN/`。同卡并行时“训练整卡峰值”包含另一进程的显存。

### v26 双卡八组全量训练

自 v27 起，这组实验根据种子和轮次预先生成该轮的完整图对排列。每轮保存、评测再恢复时，Lightning 重建数据迭代器也会读到相同的排列。

两卡均使用种子 66、batch 8、AdamW。每张卡依下表顺序完成四组预训练，每组 25 轮；随后按同一顺序微调 25 轮，每个模型从自己的 P25 加载匹配器参数并重置微调优化器。开启原版难负例的两组只在预训练第 3 至 8 轮读取 ConvNeXt-Large 缓存。

| GPU | 预训练与微调各自的执行顺序 |
|---|---|
| 0 | R1 浅层无向梯度 → R2 跨尺度通道门控 → R3 最后一次降采样前的弱低通 → R4 单个深层块的 7×7 深度卷积。四组均使用 RepVGG，关闭教师。 |
| 1 | RepVGG 无教师 → RepVGG 原版难负例 → LSNet 无教师 → LSNet 原版难负例。 |

在服务器仓库根目录激活 `ljz` 后运行。一个目录对应一组完整的双卡实验；续跑时使用相同目录。新实验选一个新目录。

```bash
bash scripts/start_v26_tmux.sh ../DGIM_outputs/training/v26_full_20261210
```

窗口为 `xipipei:v26-gpu0` 和 `xipipei:v26-gpu1`。两卡共用根目录的 `train.yml` 和 `protocol.yml`。各卡目录下的 `tmux.txt` 保存队列日志，训练进度在各组的 `pretrain.txt`、`finetune.txt`；`epoch_metrics.xlsx` 与逐轮 JSON 保存 890 对测试图的指标、损失和权重位置。权重保存在机器配置的 `checkpoint_dir/v26/` 下，每个试验根目录使用独立子目录。[八组配置](configs/v26_full.yml)

### v25 小样本教师对照

使用一份 BIT 图对清单比较两种冻结的 DINOv3 教师。ConvNeXt-Large 使用已有的 1/8 教师缓存。ViT-H+/16 缓存最后一层的空间 patch 特征，读取时按两种网格的像素中心对齐，并屏蔽填充边界。在两组中，DGIM 都用同一种原版难负例排序损失。ViT 源码和官方权重的位置由 `configs/paths.yml` 中的 `vith_source_dir`、`vith_checkpoint` 指定，机器上的覆盖值写入 `configs/paths.local.yml`。

在仓库根目录和训练环境中，可用以下命令复现 256 对试验。前两行命令生成清单和 ViT 缓存，最后两行可分别在两张空闲卡的终端执行。两组都训练定制 RepVGG，batch 8，种子 66，预训练 8 轮后微调 2 轮。每轮评测同一份 890 对测试包。两组各自的 `epoch_metrics.xlsx` 保存逐轮指标，试验目录的 `comparison.json` 保存同轮差值。

```bash
run=../DGIM_outputs/training/v25_teachers_256_seed66
python tools/teacher_pair_pilot.py --run-dir "$run" --pairs 256 --prepare-only
CUDA_VISIBLE_DEVICES=1 python tools/prepare_vith_pilot_cache.py --manifest "$run/train.yml"
python tools/teacher_pair_pilot.py --run-dir "$run" --pairs 256 --gpu 0 --arm convnext_large
python tools/teacher_pair_pilot.py --run-dir "$run" --pairs 256 --gpu 1 --arm vith16plus
```

### v24 全量四组对照

新队列选用 `--config configs/v24_full.yml` 和新的运行目录。GPU 0 比较定制 RepVGG 的无教师与原版难负例教师，GPU 1 对定制 LSNet 作同样比较。四组使用 batch 8、种子 66、AdamW，全量预训练 25 轮后分别从自己的 P25 微调 25 轮。各轮权重以及完整 890 对测试的指标独立保存。[四组配置](configs/v24_full.yml)

### v22–v23 全量可复现实验

两张卡各自顺序执行两组实验，每组使用完整 BIT 训练集，从头预训练 25 轮，再从第 25 轮权重微调 25 轮。GPU 0 依次运行 A4 方核 InceptionNeXt 无教师、A4 原版难负例教师。GPU 1 依次运行定制 RepVGG 和定制 LSNet，两组均使用原版难负例教师。DINOv3 ConvNeXt-Large 使用已有缓存，在预训练第 3–8 轮参与训练，峰值系数为 0.015。每轮独立保存权重并在同卡评测 890 个公开测试对，指标和损失写入各队列的 `epoch_metrics.xlsx`。[队列配置](configs/v22_full.yml) · [优化器与学习率](configs/repvgg_ablation.yml)

在服务器仓库目录激活 `ljz` 后执行。脚本在 `xipipei` 会话中建立 `v22-full0` 和 `v22-full1` 窗口，使用当前环境的 Python，固定 OMP、MKL 和 OpenBLAS 线程数为 4、4 和 1，各自追加记录到运行目录中的 `tmux.txt`。中断后使用原运行目录、原批量和种子重启，队列会从最近的完整轮次接续。另起一组种子时，使用新的运行目录并传入 `--seed`。每次运行保存实际路径、数据清单及配置快照。

从 v23 起，两张卡的正式训练和逐轮评测都以 31.5 GB 为整卡显存观测目标。超过目标后继续执行并记录峰值。CUDA 无法分配实际所需显存时仍会报 OOM。可以通过 `--batch` 为新实验指定批量。

```bash
bash scripts/start_v22_tmux.sh 0 ../DGIM_outputs/training/v22_full_dec9/gpu0 --batch 13
bash scripts/start_v22_tmux.sh 1 ../DGIM_outputs/training/v22_full_dec9/gpu1 --batch 10
```

验证脚本从同一清单抽取固定图对，分别记录预训练第 1、2 轮及微调第 1 轮的训练参数、优化器、调度器、损失、首批增强图像摘要及外部固定图对预测。测试教师组时将排名损失从首轮开启，以便短测覆盖教师分支。以下三次命令应依次在同一台机器的同一张空闲卡运行。首个结果作为参照，第二次用同一种子连续训练，第三次仅更换训练种子。

```bash
pilot=../DGIM_outputs/training/v22_verify
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python tools/verify_v22.py --gpu 0 --arm a4_rank --batch 2 --steps 2 --seed 66 --run-dir "$pilot/ref"
python tools/verify_v22.py --gpu 0 --arm a4_rank --batch 2 --steps 2 --seed 66 --continuous --run-dir "$pilot/repeat" --compare "$pilot/ref/verification.json"
python tools/verify_v22.py --gpu 0 --arm a4_rank --batch 2 --steps 2 --seed 67 --run-dir "$pilot/seed67" --compare "$pilot/ref/verification.json" --expect-different
```

### v21 双卡实验与续跑

两张卡各有一个串行队列。v21 历史实验使用同一份 2,409 / 7,227 对 BIT 清单、种子 66、512×512 灰度输入、FP32 和 CAdamW。学生从头训练，同种骨干共享匹配头初值，增强按样本和轮次配对。每轮独立保存权重，在训练所在的 GPU 上评测完整 890 对。[实验分组](configs/v21_experiments.yml) · [基础日程](configs/paired_experiments.yml) · [路径配置](configs/paths.yml)

| GPU | 所有短程组均预训练 10 轮，从第 10 轮微调 4 轮 | 长程续训 |
|---|---|---|
| 0，骨干 | A0 RepVGG、A1 InceptionNeXt、A2 等参宽化版、A3 短核、A4 方核、A5 末两块短核、A6 残差缩放、A7 StripNet、A8 MogaNet、A9 LSNet | A0–A2，A7–A9 选二，A3–A6 选一；有预算时再延长剩余新骨干 |
| 1，教师 | B0/B1 RepVGG、B2/B3 InceptionNeXt，分别关闭和开启原难负例排序；B4 困难图对保护、B5 随机保护对照、B6 临界真点置信度补救、B7 空间分格采样、B8/B9 单侧弱光增强与教师交叉、B10 将选中机制移至 InceptionNeXt | B0–B3，B4/B6/B7 中选定的原组和 B10 |

长程将同一次预训练从第 10 轮续至第 18 轮，从第 18 轮重新开始 8 轮微调。教师使用冻结的 DINOv3 ConvNeXt-Large 干净图像缓存，作用在预训练第 3–8 轮，排序项峰值权重 0.015。B4 将同批粗召回最低四分之一的额外排序项乘 0.25，B5 随机选同样数量的图对。B6 的补救项峰值权重为 0.005。B7 将排序锚点分配到 4×4 格。B8/B9 以 0.25 概率在一侧学生图像上施加相同分布的光照扰动。所有微调关闭教师。

另有 15 个整目录、135 对 BIT 图像用于选型。固定 P10、P10→F4、P18、P18→F2 和 P18→F8 五个终点测试同一批原图和单侧弱光图，按目录等权。晋级先检验短程微调末轮与同批量基线的差异，要求成功对数净损失最多 1 对，Pre 和 NCM 均不下降。再综合预训练粗召回、微调 1 px 精度、弱光 SR 等指标排序。B10 若无达线候选，默认迁移 B4 并标为探索性。890 对的逐轮结果用于报告。

在服务器已有会话中，查看卡 0 用 `tmux attach -t xipipei:backbones-v21`，卡 1 用 `tmux attach -t xipipei:guidance-v21`。以下命令用于在运行目录中复现或接续队列。进入仓库，激活 `ljz`，在各自 tmux 窗口的 Bash 中执行。GPU 0 和 GPU 1 分别设置下面一行。

```bash
# GPU 0 窗口
gpu=0; run=../DGIM_outputs/training/v21_seed66_20261208_backbones
# GPU 1 窗口
gpu=1; run=../DGIM_outputs/training/v21_seed66_20261208_guidance
```

首次运行先校准，两阶段均做真实更新、验证干预及显存，再测 12 对原图与对应弱光图。优先 batch 8，校准目标为整卡不超过 28.35 GB，训练保护线为 28.85 GB。需要 batch 7 时同卡补齐相同物理批量的基线。校准 GPU 1 可追加 `--repvgg-pilot-init 文件 --inception-pilot-init 文件`，给排序与置信度补救提供已有同骨干的粗匹配预测。这两个参数只影响校准。保留此前校准文件时，接续实验直接执行正式队列命令。

```bash
mkdir -p "$run/pilot"
set -o pipefail
python -u tools/calibrate_v21.py --gpu "$gpu" --run-dir "$run/pilot" 2>&1 | tee -a "$run/pilot-tmux.txt"
```

校准后可用一个物理批量验证预训练第 1 轮、恢复到第 2 轮、再载入第 2 轮独立微调的全流程。检查会核对三份逐轮评测、Excel、优化器步数和微调的权重来源，结果保存在 `pilot/handoff-verified.json`。

```bash
python -u tools/check_v21_handoff.py --gpu "$gpu" --run-dir "$run/pilot" --calibration "$run/pilot/calibration.yml" 2>&1 | tee -a "$run/pilot-tmux.txt"
```

正式队列命令如下，同一运行目录可接续已有检查点。

```bash
python -u tools/run_v21.py --gpu "$gpu" --run-dir "$run" --calibration "$run/pilot/calibration.yml" 2>&1 | tee -a "$run/tmux.txt"
```

每张卡的 `epoch_metrics.xlsx` 记录各轮权重路径、损失和 890 对的指标，含过粗阈值的真值数、细窗口数和最终正确点数等诊断。逐图数值在各组 `metrics/` 下，135 对的终点结果在各组 `validation/` 下。训练和选型清单分别为 `subset.yml` 与 `selection_manifest.yml`。查看进度用 `state.yml`，比较固定终点用 `comparison.csv`，交互效应用 `interaction.csv`。运行目录的 `reports/` 保存各组昼夜与弱光图对的成功转移，以及验证集按目录重采样的差值区间。

### 固定三分之一数据的骨干与教师实验

两张卡各自串行使用种子 66 和相同的 2,409 对训练图。GPU 0 比较 InceptionNeXt、PKI-v2 启发的多核卷积、FasterNet、MambaOut 四个定制骨干，并配对比较 RepViT 在 1/8 尺度采用 30 块或 14 块。GPU 1 在 RepVGG 上比较教师核验难负例、粗层几何正例加权、精匹配真值窗口采样，另测仅学生困难负例和优胜方案的打乱教师对照。

在服务器项目目录激活 `ljz` 后，于两个 tmux 窗口分别执行下列命令。校准器覆盖预训练和微调，给各组选择相同条件下可用的物理 batch，并以训练域中的 32 对图像比较教师强度。在复现本次强度试验时，可在校准命令末尾加 `--pilot-initializer /path/to/previous/control-pretrain.ckpt` 指向本次使用的历史自训无教师 RepVGG 检查点。正式实验从随机初值开始。

```bash
# GPU 0
python tools/calibrate_paired.py --gpu 0 --run-dir ../DGIM_outputs/training/backbones_v18/pilot
python tools/run_backbone_experiments.py --run-dir ../DGIM_outputs/training/backbones_v18 --calibration ../DGIM_outputs/training/backbones_v18/pilot/calibration.yml

# GPU 1
python tools/calibrate_paired.py --gpu 1 --run-dir ../DGIM_outputs/training/guidance_v18/pilot
python tools/run_guidance_experiments.py --run-dir ../DGIM_outputs/training/guidance_v18 --calibration ../DGIM_outputs/training/guidance_v18/pilot/calibration.yml
```

日程与参数在 `configs/paired_experiments.yml`。短程预训练 10 轮再微调 4 轮。优胜方案与对应物理 batch 的基线从预训练第 10 轮续到 18 轮，再从第 18 轮重新开始 8 轮微调。每个 epoch 在本卡测完整的 890 对，结果写入运行目录中的 `epoch_metrics.xlsx`，各组日志保存在对应子目录；重用同一运行目录可接续训练。初筛依据固定末轮的 600 对数据，另外 290 对用于复核。

v20 的双卡运行采用 [固定批量配置](configs/paired_batches_v20.yml)。GPU 0 三种物理 batch 分别是 8（InceptionNeXt、FasterNet）、7（PKI、MambaOut）和 3（两种 RepViT），GPU 1 所有组均为 8。配套 RepVGG 对照自动使用相同 batch。两个入口均支持 `--batch-profile`，并通过各卡原有的 `--calibration` 沿用教师权重。以服务器项目目录为起点，在两个 tmux 窗口分别运行：

```bash
# GPU 0
python tools/run_backbone_experiments.py --run-dir ../DGIM_outputs/training/v20_seed66_20261207_backbones --batch-profile configs/paired_batches_v20.yml --calibration ../DGIM_outputs/training/v18_seed66_20261207_backbones/pilot/calibration.yml
# GPU 1
python tools/run_guidance_experiments.py --run-dir ../DGIM_outputs/training/v20_seed66_20261207_guidance --batch-profile configs/paired_batches_v20.yml --calibration ../DGIM_outputs/training/v19_seed66_20261207_guidance_b8/pilot/calibration.yml
```

新目录从头训练，`experiments.yml` 保存该卡指定的各组 batch，`calibration.yml` 保留此前小实验的实测配置。达到 `checkpoint_from_batch` 的组重算 FP32 粗匹配 Transformer 的激活。若某个组达到显存保护线，日志会记录失败并继续后面的组，指定批量保持固定。

GPU 1 的固定 batch 8 方案使用同一组教师系数，在 FP32 训练时重算粗匹配 Transformer 的中间激活。下面的 `old` 指向先前 GPU 1 的结果目录。`old/pilot/calibration.yml` 保存已选系数，`new` 使用独立目录。校准时可加上前述 `--pilot-initializer`。

```bash
old=../DGIM_outputs/training/v18_seed66_20261207_guidance
new=../DGIM_outputs/training/v19_seed66_20261207_guidance_b8
python tools/calibrate_paired.py --gpu 1 --config configs/guidance_batch8.yml --guidance-calibration "$old/pilot/calibration.yml" --run-dir "$new/pilot"
python tools/run_guidance_experiments.py --config configs/guidance_batch8.yml --calibration "$new/pilot/calibration.yml" --run-dir "$new"
```

### 双卡训练与逐轮同卡评测

在服务器的仓库目录，用 `ljz` 环境分别运行以下两条命令。将最后的目录替换为各自的实验目录。同目录重启会接续已有的实验，改变批量时使用新目录。

```bash
python tools/teacher_sweep.py --run-dir /path/to/sweep_batch8
python tools/train_repvit_control.py --run-dir /path/to/repvit_batch3
```

第一条在物理 GPU 0 上串行运行 RepVGG 教师对照，训练 batch 8。第二条在物理 GPU 1 上用全量 BIT 图对训练无教师 RepViT，batch 3，预训练 25 轮，接着从第 25 轮权重开始微调 25 轮。每张卡在预训练和微调阶段都逐轮保存 checkpoint，释放训练显存后在本卡用 FP16 测完整的 890 对图像，更新运行目录中的 `epoch_metrics.xlsx`，再进入下一轮。表中记录 Pre、NCM、成功图对数、SR、RMSE、数据分组与权重来源。[GPU 0 配置](configs/teacher_sweep.yml) · [GPU 1 配置](configs/repvit_control.yml)

### 双卡对照：原版 RepVGG 与 RepVGG 加 DINOv3

在项目根目录执行以下命令，脚本会创建或复用 tmux 会话 `xipipei`，并在独立窗口 `repvgg-ablation` 中启动两组训练。

```bash
conda run --no-capture-output -n ljz python tools/train_repvgg_ablation.py
```

| 物理 GPU | 预训练 25 轮 | 微调 25 轮 |
|---|---|---|
| 0 | DGIM 定制 RepVGG，随机初始化 | 加载本组预训练第 25 轮，使用冻结风格生成器与余弦映射 |
| 1 | 相同 RepVGG，第 1–10 轮用缓存的 DINOv3 ConvNeXt-Large 特征辅助训练 | 加载本组预训练第 25 轮，使用相同的微调流程 |

原论文的匹配器在预训练和微调时每批均使用 4 对图像。本次两组对照各用一张卡，两阶段每批均为 8 对 512 × 512 灰度图像，随机种子为 66，当前默认使用 AdamW（权重衰减 0.1），历史 v12–v23 使用 CAdamW（权重衰减 0.01）。预训练初始学习率为 0.0005，warmup 5 轮。微调重新建立优化器，初始学习率为 0.000125。教师损失峰值权重为 0.03，前 5 轮递增，第 11 轮起停止读取缓存。原论文使用 AdamW 并微调至收敛，此次对照两阶段均固定 25 轮。调整两张卡的批量只需修改 `TRAINER.BATCH_SIZE`，下次启动时生效。[repvgg_ablation.yml](configs/repvgg_ablation.yml)

两张 RTX 5090 同时以 FP32 训练，每组每阶段短测 32 个更新步。batch 7 时，GPU 0 预训练和微调的整卡采样峰值均为 27.06 GB，GPU 1 分别为 28.14 GB 和 28.09 GB。数值包含桌面等后台占用，以十进制 GB 计。上探 batch 8 时，GPU 1 预训练采样达到 29.24 GB，触发短测的 29 GB 停止线。

查看运行用 `tmux attach -t xipipei:repvgg-ablation`。启动时打印的日志目录含两组的训练配置、`repvgg/train.txt` 与 `repvgg_dino/train.txt`。从 v16 起，新启动的对照每轮保存权重。已启动的训练按各自运行目录中的 YAML 快照保存。

每组微调结束后，脚本在同一批 890 对图像上评测本组的预训练与微调末轮。两组共同写入日志目录下的 **`comparison.xlsx`**，包括 Pre、平均正确点数 NCM、成功率 SR、RMSE、分组结果、逐轮损失和配置。测试 ZIP 位置由 `paths.ablation_test_zip` 管理，服务器已有教师缓存由 `paths.teacher_cache_dir` 指定。匹配评测沿用 5 px 正确阈值和 20 个正确点的成功门槛。

### 基线结束后比较 DINOv3 教师引导

在服务器的仓库目录执行，用现有双卡实验的实际日志路径替换 `RUN`，用新目录替换 `QUEUE`。命令会在 `xipipei:teacher-search` 启动后台队列。

```bash
python tools/queue_teacher_experiments.py --after-run RUN --run-dir QUEUE
```

队列持续发现旧实验的已存权重，并在物理 GPU 0 用 FP16 每次推理一对图像。每份完整结果含 890 对的全集与分组指标，位于 `QUEUE/epoch_scores/`。提早停止卡 1 需要至少两个已评测的共同微调轮次。其中严格多数以及教师组最新已存轮次都须出现 Pre 下降至少 5 个百分点、NCM 下降至少 10%。触发后用卡 1 训练全量无教师 RepViT，batch 3，预训练和微调各 25 轮。启动时加 `--control-after-finish` 可让卡 1 在原任务自然结束后也执行这组对照。

卡 0 确认当前无教师 RepVGG 正常完成后，先训练同子集的无教师基线，再串行比较五种目标。历史筛选组使用固定的 2,409 / 7,227 个 BIT 图对、batch 8、FP32 和 CAdamW，复用原有的 DINOv3 ConvNeXt-Large 第 2 个尺度的缓存。筛选日程为 10 轮预训练和 4 轮微调。用预训练第 10 轮在 Expanded MRSI 600 对上的 Pre、NCM、SR、RMSE 选候选，用另外 290 对单独核验。预算允许时，将对照和候选预训练延长至 18 轮，再从第 18 轮起点微调 8 轮，并用其他随机种子成对复验。[队列配置](configs/teacher_sweep.yml)

机时从卡 0 开始子集实验时计。队列根据实测耗时分配 48–72 小时预算，异常实验单独记录，停止新训练后会补评已保存的权重。每个实验的逐轮 JSON 在 `metrics/`，当前对照表在 sweep 目录的 `comparison.csv`，四项均优的核验结果在 `comparison.txt`。用 `tmux attach -t xipipei:teacher-search` 查看状态，详细进度见 `QUEUE/sweep.log`。

### 同时启动第 9 轮权重微调和教师权重 0.15 预训练

在服务器项目目录执行一条命令即可启动：

```bash
conda run --no-capture-output -n ljz python tools/train_parallel.py
```

脚本自动创建或复用 tmux 会话 `xipipei`，在独立窗口 `ft9-pre015` 的两个分屏中并行训练。物理 GPU 0 从原实验的预训练第 9 轮权重开始，重新建立优化器，微调 30 轮。物理 GPU 1 随机初始化，使用已有教师缓存，只预训练 30 轮；教师配置为 `ENABLED: true`、`WEIGHT: 0.15`、`RAMP_EPOCHS: 5`、`STOP_EPOCH: 10`。两个任务均关闭早停、每轮保存权重。训练设置在 [configs/ft9_pre015.yml](configs/ft9_pre015.yml)，机器上的第 9 轮权重位置由 `paths.finetune_epoch9_checkpoint` 指定，可在 `configs/paths.local.yml` 覆盖。

查看两个分屏用 `tmux attach -t xipipei:ft9-pre015`；已经在该会话内可用 `tmux select-window -t xipipei:ft9-pre015`。启动时打印的 `Logs` 目录位于 `paths.log_dir/ft9_pre015_…/`，含 `finetune.txt`、`pretrain.txt` 和本次生效的 YAML。各任务结束后写入自己的 `.exit` 退出码，正常完成还会写入 `finetune-checkpoint.txt` 或 `pretrain-checkpoint.txt`。逐轮权重保存在 `paths.checkpoint_dir/<实验名>/<阶段>/<本次运行名>/`。

### 对比第 25 轮与第 30 轮预训练权重

已有教师缓存时，在项目目录和已激活的训练环境内执行：

```bash
bash tools/train_25_30.sh
```

脚本在物理 GPU 0 上预训练一次，每轮保存归档。第 30 轮完成后，两条微调同时启动，每条分支独立使用一张卡、从头建立优化器。GPU 编号取自 `nvidia-smi`。

| 微调分支 | 加载同一次预训练的权重 | 物理显卡 | 微调上限 |
|---|---|---|---|
| `_from25` | `epoch=025-step=….ckpt` | GPU 0 | 30 轮 |
| `_from30` | `epoch=030-step=….ckpt` | GPU 1 | 30 轮 |

两条微调沿用各自的训练损失早停。终端开头的 `Logs:` 给出本次日志目录，其中 `pretrain.txt`、`finetune_from_25.txt`、`finetune_from_30.txt` 记录各自输出，`train.txt` 汇总整个任务。两条微调权重目录带有对应分支后缀。若预训练中断，可将该次预训练最新 checkpoint 的路径作为脚本的唯一参数继续，继续使用该预训练目录内的归档。

### 单分支串联与分阶段训练

已有教师缓存时，在项目根目录执行 `bash tools/train_both.sh` 即可按顺序完成预训练和微调。脚本使用当前 Python 环境，微调加载本次预训练实际保存的末轮权重。每次运行自动生成新的运行名，并将两阶段的标准输出和错误写入 `paths.log_dir/<运行名>/train.txt`。同一目录内的 `pretrain-checkpoint.txt` 和 `finetune-checkpoint.txt` 记录对应权重的绝对路径。

也可单独手动启动每一阶段。预训练命令如下。

```bash
python train.py --stage pretrain
```

第一阶段结束，确认要加载的权重后，再运行：

```bash
python train.py --stage finetune
```

## 当前模型

学生使用灰度、随机初始化的定制 RepViT，保留 DGIM 的自/交叉注意力、粗匹配、多尺度融合、5×5细匹配和亚像素模块。学生不加载官方 M1.5/M2.3 分类权重；原 RepVGG 仍可用于同条件基线。

| 部分 | 块数与步幅 | 512输入输出 |
|---|---|---|
| stem | 1→64，stride2；64→128，stride1 | 128×256×256 |
| Stage1 | 2个普通块 | 128×256×256，1/2 |
| Stage2 | 首个stride2过渡块＋3个普通块 | 196×128×128，1/4 |
| Stage3 | 首个stride2过渡块＋27个普通块 | 256×64×64，1/8 |
| Stage4 | 2个普通块，SE关/开，无新过渡层 | 256×64×64，1/8 |

Stage3/4的28＋2仅拆分连续的30块。卷积使用Kaiming初始化，通道残差末端BN保留零初始化。196是精确通道数，不执行上游的8倍数取整。估算部署骨干约9.42M参数、56.90 GMAC/512单图；这是静态算术，不是实测速度。

```text
原图 → DGIM灰度/尺寸预处理 → 定制RepViT → 原DGIM匹配后端 → 对应点
                 │               │
                 │               └→ 原始1/8特征 → 训练投影256→384 ┐
                 └→ 灰度复制3通道 → 冻结DINO → 离线1/8缓存 ──────┴→ cosine辅助损失
```

DINOv3 ConvNeXt-Large保持官方RGB接口与全部预训练参数，输入灰度复制三份并使用官方均值/标准差。离线提取原生第二stage（索引1，384通道），只计算前两个stage；没有ViT第23层、没有CLS注意力蒸馏。教师1/8格点中心8i+3.5通过固定双线性采样对齐学生8i，屏蔽插值越界与补边。教师不进入学生训练前向或最终推理模型。

总损失保留原DGIM的 `0.5 L_coarse + 0.3 L_fine + 0.1 L_sub`，另加有权重的教师特征项。按从1开始的轮次计数，第1–5轮教师权重为`0.01/0.02/0.03/0.04/0.05`，第6–10轮为`0.05/0.04/0.03/0.02/0.01`，第11轮起归零并停止读取缓存。初始最大权重0.05尚未经过实验调优。微调阶段始终关闭教师。预训练 30 轮含 5 轮学习率 warmup。微调初始 LR 为 1.25e-4，默认最多 30 轮，并按训练匹配损失早停。

## 服务器获取与更新

首次克隆：

```bash
cd /root/autodl-tmp
git clone https://github.com/JuzhengLiu/DGIM.git
cd DGIM
cp configs/paths.autodl.example.yml configs/paths.local.yml
```

仅首次且没有本机配置时执行`cp`。以后每次更新始终使用：

```bash
cd /root/autodl-tmp/DGIM
git switch main
git pull --ff-only
```

固定本版时，依次执行 `git fetch --tags` 和 `git switch --detach v10`。返回最新版用上面的三行。

## 路径和资源

所有资源位置由 [configs/paths.yml](configs/paths.yml) 管理；机器差异只写入不上传的`configs/paths.local.yml`。相对路径以仓库根目录为准，Windows可写`D:/datasets/...`。`--paths`或`DGIM_PATHS_CONFIG`选择其他YML覆盖默认值。

```yaml
paths:
  train_data_root: /root/autodl-tmp/BIT_training_dataset/BIT_multi-modal_datasets_homography_30_rotation
  teacher_checkpoint: /root/autodl-tmp/DGIM/weights/dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth
  teacher_cache_dir: /root/autodl-tmp/DGIM_outputs/teacher_cache
```

`train_data_root`下一层应为`scene01`等目录。数据自行上传，DINO权重从[官方项目](https://github.com/facebookresearch/dinov3)申请获取后单独上传；程序不自动下载。教师需要官方backbone的原始state_dict，不接收其他框架的任意包装checkpoint。

仓库保留原59张风格图、风格生成器`src/fast_neural_style/weights/epoch5.pth`、sample和assets。数据、DINO/RepViT/DGIM外部权重、新训练checkpoint、教师缓存和本机路径不上传。v3保存的M1.5权重在本版本不使用。

模型设置在`configs/dgim_ds.py`，输入尺寸在`configs/multi_modality_512.py`；两个阶段的训练参数分别在下面的YML中。改变输入预处理、教师权重或教师源码后应使用新的缓存目录重新提取。

## 两阶段配置与权重保存

| 内容 | 配置文件/字段 |
|---|---|
| 预训练轮数、学习率、batch、保存频率、教师权重 | [configs/pretrain.yml](configs/pretrain.yml) |
| 微调轮数、学习率、batch、保存频率、早停 | [configs/finetune.yml](configs/finetune.yml) |
| 第二阶段加载哪个权重 | `paths.finetune_init_checkpoint` |
| 第一阶段可选初始化权重 | `paths.pretrain_init_checkpoint`，默认null |
| 同阶段断点续训 | `paths.pretrain_resume_checkpoint` / `paths.finetune_resume_checkpoint` |
| 权重保存根目录 | `paths.checkpoint_dir` |
| 新实验子目录 | 对应阶段YML中的`TRAINER.RUN_NAME` |

两个阶段都可独立修改，例如：

```yaml
TRAINER:
  RUN_NAME: run01
  MAX_EPOCHS: 30
  BATCH_SIZE: 3
  OPTIMIZER: adamw
  ADAMW_DECAY: 0.1
  LR: 0.000125
  SAVE_EVERY_N_EPOCHS: 5
  SAVE_LAST: true
  EARLY_STOP_ENABLED: true
  EARLY_STOP_PATIENCE: 5
  EARLY_STOP_MIN_DELTA: 0.0001
```

`SAVE_EVERY_N_EPOCHS: 5`表示完成第5、10、15…轮保存；正常末轮或早停轮即使不满5轮也保存。保存发生在完整epoch结束时，不做中途batch恢复。进程被强制中断时，仅能从最近已保存的轮次恢复。`MAX_EPOCHS`是本阶段总轮数上限；恢复训练时它不是额外新增轮数。早停监控`train/epoch_loss_match`，不把逐轮变化的教师损失混入早停判断；设`EARLY_STOP_ENABLED: false`即可固定跑满指定轮数。

默认保存位置：

```text
outputs/checkpoints/repvit_dino/
├── pretrain/run01/
│   ├── epoch=001-step=0001807.ckpt
│   ├── epoch=002-step=0003614.ckpt
│   └── last.ckpt
└── finetune/run01/
    ├── epoch=001-step=0001807.ckpt
    └── last.ckpt
```

轮数从1开始；步数由实际数据量、batch和设备数决定，上面仅为本地BIT数据、单GPU、batch4、无梯度累积的示例。历史归档一直保留，同名冲突会加版本后缀。**只有`last.ckpt`是有意更新的最新副本**，且只在上述保存事件更新；`SAVE_LAST: false`时只保存历史归档。第二阶段可以加载`last.ckpt`，也可以指定任何某轮历史归档。

新实验把`RUN_NAME`改为`run02`；如果已有checkpoint还用同一目录重新开始，程序会直接提示换名或显式resume，不覆盖旧实验。`--resume`继续写入所指定checkpoint的父目录。日志在`log_dir/实验名/阶段/运行名/version_*`，与权重路径分开；checkpoint内保存生效配置、初始化权重来源和运行目录。

第二阶段选择某个第一阶段权重，在`configs/paths.local.yml`中设置：

```yaml
paths:
  finetune_init_checkpoint: outputs/checkpoints/repvit_dino/pretrain/run01/epoch=010-step=0018070.ckpt
```

此处仅初始化匹配器，微调的优化器、学习率和轮数从本阶段重新开始。resume则恢复完整训练状态，并优先于YML中的init路径；不同时使用`--pretrained`和`--resume`。更改`checkpoint_dir`、实验名或`RUN_NAME`后，要同步选择实际的`finetune_init_checkpoint`和推理`matcher_checkpoint`，程序不猜测应该使用哪个实验。

命令行只覆盖明确传入的值，如`--epochs 50 --save-every-n-epochs 2 --run-name run02`。可以通过`--config`选择另一份阶段YML，或在路径YML中修改`pretrain_config`/`finetune_config`；模型/数据配置先合并，阶段YML随后合并，CLI最后覆盖。

从 v4 升级时，将本机 YML 中的 `pretrained_checkpoint` 改为 `finetune_init_checkpoint`，将 `resume_checkpoint` 改为对应阶段的 `pretrain_resume_checkpoint` 或 `finetune_resume_checkpoint`。v4 匹配器 checkpoint 可通过 `--pretrained` 初始化同结构模型。v5 和 v6 的完整续训使用相同的训练元数据格式。要复现 v5 的训练轨迹，请固定 v5 代码，v6 已修正监督和候选选择。

## 后续在服务器执行

### 使用已有教师缓存，在 tmux 中串联训练

在已激活 `ljz` 的服务器终端进入项目根目录。首次创建会话时执行下列命令，`pipe-pane` 会将整个窗格的终端输出追加到路径配置指定的日志目录。

```bash
log_dir=$(python -c 'from src.config.paths import load_paths; print(load_paths()["log_dir"])')
mkdir -p "$log_dir"
tmux new-session -d -s xipipei -c "$PWD" \; pipe-pane -t xipipei "cat >> $(printf '%q' "$log_dir/xipipei.txt")"
tmux attach -t xipipei
```

已有会话直接执行 `tmux attach -t xipipei`。在会话内启动训练：

```bash
conda activate ljz
bash tools/train_25_30.sh
```

使用 Ctrl+B 再按 D 可退出查看，训练和日志继续。两个阶段默认使用 `TRAINER.OPTIMIZER: adamw` 和 `TRAINER.ADAMW_DECAY: 0.1`。`cadamw` 和 `adam` 仍可显式配置。CAdamW 按 GeoAlign 的做法，将梯度更新限制在当前梯度与一阶动量方向一致的坐标，并按有效比例归一化。该优化器的 `CADAMW_DECAY` 默认为 0.01。恢复已有断点时使用原阶段 YAML，保留其优化器、衰减值和 batch。

单卡 RTX 5090 实测使用 36 对 512×512 图像、FP32、batch 3。整卡按 0.1 秒采样的两阶段峰值分别为 26.57 GB、26.55 GB，距 30.5 GB 预算至少还有 3.93 GB。每个阶段还会记录 PyTorch 的分配和预留峰值。串联测试将教师引导缩短到头两轮，覆盖训练中途关闭教师的路径。两种优化器分别预训练 3 轮再微调 3 轮，端到端耗时分别为 CAdamW 79 秒、AdamW 66 秒，包含启动和保存权重。

另用同一批 36 对图、相同种子和学习率、相同权重衰减 0.01 单独比较收敛。每轮 12 次参数更新，指标为每轮按图对数加权的平均匹配损失 `train/epoch_loss_match`。预训练使用正式教师调度，CAdamW 的 6 轮损失均略低，两种优化器都在第 36 步首次观测到损失 ≤2.8，第 72 步首次观测到损失 ≤2.6。单独微调从相同的预训练匹配器权重起步，48 步后 CAdamW 为 2.837，AdamW 为 2.712。这组单种子短测尚未显示 CAdamW 能用更少更新步数达到上述阈值。

### 安装环境

RTX 5090 使用支持 `sm_120` 的 PyTorch CUDA 12.8 构建。在 Python 3.10 的 `ljz` 环境中依次安装 PyTorch、DINOv3 教师依赖、DGIM 训练依赖和微调增强包。

```bash
conda create -n ljz python=3.10 pip -y
conda activate ljz
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-teacher.txt
python -m pip install -r requirements-dgim.txt
python -m pip install --no-deps -r requirements-augmentation.txt
```

增强包复用 OpenCV contrib 提供的 `cv2.ximgproc.guidedFilter`。仓库自带 DINOv3 ConvNeXt 教师源码。复现旧 PyTorch 2.2.2 环境时仍可使用 [requirements.txt](requirements.txt)。

在项目根目录执行下面命令可单独创建一个带完整日志的小样本 tmux 测试。第二个参数指定物理 GPU 编号。输出包含训练与留出场景、两阶段权重、训练损失、每对图片的正确匹配数、3 像素匹配精度和退出码。需要同时评分作者已训练的 512 权重时，先将 `AUTHOR_CHECKPOINT` 环境变量设为其路径。

```bash
bash tools/smoke/start_smoke.sh ../DGIM_server_runs 0
```

需要观察稍大训练预算下的匹配效果时，在同一命令末尾加 `pilot`。两种骨干各用 96 对图像、batch 2，分别预训练 6 轮、微调 2 轮。两种测试都用相同的 8 对留出图和默认匹配阈值。`session.log` 保存命令、训练和评分输出，`test/score-*-summary.yml` 记录匹配数与训练损失。两种测试都将临时配置和权重写入新建的实验目录。

### 1. 生成一次教师缓存

```bash
python prepare_teacher_cache.py
```

默认读取 `configs/pretrain.yml`。若预训练指定了自定义配置，生成缓存时也传入相同的 `--config`、`--model-config` 或 `--data-config`。两者按模型、数据、阶段的顺序合并设置。教师来源、数据和预处理相同的已有缓存可继续使用。

它按训练集引用的去重原图提取干净灰度目标，保存FP16特征和有效mask，并写`manifest.yml`记录教师、预处理和完成状态。相同图片多次用于配对不会重复保存。缓存按数据根目录内的相对路径定位，便于迁移服务器。512输入下8030张图片的裸特征约25.26 GB，另有mask与文件元数据；实际图片数以数据集为准。这是使用教师路线的一次性独立准备命令，训练入口不会自动提取、下载或执行预检训练；无教师对照不需要这一步。

### 2. 预训练学生和匹配后端

```bash
python train.py --stage pretrain
```

默认实验名为 `repvit_dino`，batch 3，单 GPU，从随机参数开始。预训练使用干净图像和已有的教师缓存。学习率 warmup 按实际优化步数计算。

读取`configs/pretrain.yml`。默认输出：`outputs/checkpoints/repvit_dino/pretrain/run01/last.ckpt`。第一阶段结束即退出；`finetune_init_checkpoint`默认指向这里，供随后手动启动的第二阶段使用。

### 3. 微调

```bash
python train.py --stage finetune
```

读取`configs/finetune.yml`和`finetune_init_checkpoint`中的同结构匹配器参数；恢复原随机风格/余弦强度增强，冻结生成器。默认`NUM_WORKERS: 0`，使风格生成器留在训练主进程，与训练模型使用同一设备。输出：`outputs/checkpoints/repvit_dino/finetune/run01/last.ckpt`。

需要延长微调上限时用`--epochs 50`。早停耐心和阈值在配置中调整，不把训练loss收敛等同于验证集最优。

### 4. 恢复中断或运行对照

恢复同一阶段，保留优化器、学习率和步数：

```bash
python train.py --stage pretrain --resume outputs/checkpoints/repvit_dino/pretrain/run01/last.ckpt
```

只换骨干、不用教师：

```bash
python train.py --stage pretrain --no-teacher
python train.py --stage finetune --no-teacher --pretrained outputs/checkpoints/repvit/pretrain/run01/last.ckpt
```

原RepVGG同条件基线：

```bash
python train.py --stage pretrain --backbone repvgg --no-teacher
python train.py --stage finetune --backbone repvgg --no-teacher --pretrained outputs/checkpoints/repvgg/pretrain/run01/last.ckpt
```

这些对照不需要教师缓存。已发布作者权重只能用于原RepVGG，不能作为定制学生的严格整网初始化。不要把恢复训练与微调阶段的模型参数初始化混用。

### 5. 推理

```bash
python demo.py --no-show
```

从`matcher_checkpoint`读取模型配置及匹配器参数，转换为部署结构后推理，不加载教师和辅助头。默认路径指向新模型微调的`last.ckpt`。原作者checkpoint没有v4配置元数据，演示仍按原RepVGG结构加载，例如`python demo.py --checkpoint weights/dgim_512.ckpt --no-show`。`demo_tk.py`用于有桌面的机器。

## 与基线共用的修正及验证范围

- 离散细匹配选择继续不求导，亚像素MLP及训练坐标恢复梯度；不再原地改动用于fine loss的置信矩阵。重投影距离改用等价的vector_norm，避免零距离处sqrt导数问题。
- 预训练/微调切换、实际步数warmup、checkpoint恢复和新旧骨干演示使用同一套明确接口。没有在线教师、自动下载、自动改模型或错误后退回另一条训练路径。
- 复用原DGIM注意力、候选筛选和几何监督。原风格网络及其权重保持配套，不擅自改变其内部残差调用行为。
- v5修复半精度粗匹配掩码溢出、BF16 RoPE类型、半精度亚像素坐标/OpenCV输入、空GT分支、padding监督、增强零分母和Pillow10接口，并删除失效通用增强配置与逐图CUDA缓存清空，详见[静态审查记录](docs/AUDIT_v5.md)。
- v6 用显式边界判断保留粗网格原点和细窗口左上角的有效监督，细匹配全部低于阈值时返回空结果。亚像素损失在除法前排除投影分母为零的点。四个回归用例覆盖恒等变换、低置信度、无重叠和投影分母为零的情形。[回归用例](tests/test_matching_edges.py)
- 短训测试的固定预算为每组 16 对图、2 轮预训练、1 轮微调，在另外 4 个场景的 8 对图上按真实单应矩阵评分。完整训练的显存、收敛和论文数据集指标需单独测量。
- 新双卡入口对 RepVGG 的两组末轮权重执行论文指标评测。demo 的 MAGSAC 可视化用于单独查看图像匹配效果。

## 来源和许可

DGIM保留根目录Apache-2.0许可；RepViT参考源码及许可见[third_party/repvit](third_party/repvit)，定制学生实现见[src/dgim/backbone/repvit.py](src/dgim/backbone/repvit.py)。DINO教师派生源码单独遵循[DINOv3 License](third_party/dinov3/LICENSE.md)，来源见[third_party/dinov3/source.yml](third_party/dinov3/source.yml)，不将其重新标为Apache-2.0。

[DGIM论文](https://ieeexplore.ieee.org/document/11213501) · [作者代码](https://github.com/LotrL/DGIM) · [RepViT](https://github.com/THU-MIG/RepViT) · [DINOv3](https://github.com/facebookresearch/dinov3)

![Original DGIM architecture](assets/architecture.png)

| 原论文资源 | Google Drive | 百度网盘 |
|---|---|---|
| 模型权重 | [下载](https://drive.google.com/drive/folders/1bpHc09QDIr3idgPMNupS30NeLzGuqjh-?usp=sharing) | [提取码dgim](https://pan.baidu.com/s/14quWOrtOUOjgzJkAUzBsew?pwd=dgim) |
| 训练数据 | [下载](https://drive.google.com/drive/folders/1sMWudiDA2u7STSZuzm0Pg0IxtzNyYkeq?usp=sharing) | [提取码bit6](https://pan.baidu.com/s/1eZ3wjIBBCAs0FgGgvpniMA?pwd=bit6) |
| 测试数据 | [下载](https://drive.google.com/file/d/1cL0vBICIOQEPPJcJe7X89U4nRZWifRLU/view?usp=sharing) | [提取码dgim](https://pan.baidu.com/s/13u5VHJXNHewwRtT8EburRA?pwd=dgim) |

```bibtex
@article{weng2025dgim,
  title={{DGIM}: Cascaded Dynamic Data Generation for Robust Cross-Modal Image Matching},
  author={Weng, Desheng and Li, Wei and Gao, Chenzhong and Xia, Xiang-Gen and Shi, Zhicheng and Cui, Bolun},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  year={2025}, volume={63}, pages={1-16}, publisher={IEEE}
}
```
