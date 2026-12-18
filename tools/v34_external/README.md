# 单图对匹配评测

每个模型单独启动一个进程，避免第三方实现的同名模块互相覆盖。使用与训练环境隔离的 Python 3.10、PyTorch 2.7.1+cu128、torchvision 0.22.1、NumPy 1.26.4、OpenCV 4.10、Lightning 2.2.5、Kornia 0.7.2、timm 1.0.22、transformers 4.53.3、mamba-ssm 2.2.6.post3、causal-conv1d 1.6.1、einops、fvcore、h5py、yacs、loguru、scipy、openpyxl。Mamba 和 causal-conv1d 二进制包需匹配 torch、Python 与 C++ ABI。

把 [路径示例](../../configs/v34_resources.example.yml) 放到仓库外的评测资源目录，命名为 `resources.yml`。文件内相对路径从该目录解析。外部代码和权重依照各自许可取得。只从可信来源加载 PyTorch 检查点。

| 方法 | 资源目录下的代码及权重 |
|---|---|
| RIFT | 内置作者公开[无旋转版](https://github.com/LJY-RS/RIFT-multimodal-image-matching)的 Python 移植，FAST 和最大索引图，无学习参数 |
| D2-Net | [d2-net](https://github.com/mihaidusmanu/d2-net) 和 `weights/d2_tf.pth`，单尺度与双向最近邻 |
| SP+LG、SP+MINIMALG | [LightGlue](https://github.com/cvg/LightGlue) 和 `weights/` 下的 superpoint_v1.pth、superpoint_lightglue.pth、minima_lightglue.pth。两组均限制在 2048 个关键点 |
| LoFTR | [LoFTR](https://github.com/zju3dv/LoFTR) 的 outdoor_ot.ckpt 和 [SuperGlue](https://github.com/magicleap/SuperGluePretrainedNetwork) 的最优传输实现 |
| ELoFTR | [EfficientLoFTR](https://github.com/zju3dv/EfficientLoFTR) 的 eloftr_outdoor.ckpt，full 配置 |
| XoFTR | [XoFTR](https://github.com/OnderT/XoFTR) 和 `weights/weights_xoftr_640.ckpt` |
| MINIMA 三个 LoFTR 系列 | [LoFTR_minima](https://github.com/LSXI7/LoFTR_minima)、EfficientLoFTR、XoFTR 和 [MINIMA 发布页](https://github.com/LSXI7/MINIMA)的 minima_loftr.ckpt、minima_eloftr.ckpt、minima_xoftr.ckpt 均放在 `weights/` |
| MatchFormer | [MatchFormer](https://github.com/InSAI-Lab/MatchFormer) 和 `weights/outdoor-large-LA.ckpt` |
| SwinMatcher、MIFTr | [SwinMatcher](https://github.com/LotrL/SwinMatcher) 与 [MIFTr](https://github.com/MrPingQi/MIFTr)，权重为 swinmatcher_512.ckpt 和 `weights/miftr_full_tune.ckpt` |
| JamMa、CRFT、SLiM、TraqPoint | 由 [cvpr_sources.py](cvpr_sources.py) 下载并校验。CRFT 使用原生 64×64 稠密位移场，映射到 512 并剔除出界点。TraqPoint 采用双 softmax 配对 |
| DGIM、D13 | 分别使用原作者 DGIM 512 文件和 D13 F6。256 对照使用另训的 Z256 F6 |

新增 CVPR 2026 方法为 [SLiM](https://openaccess.thecvf.com/content/CVPR2026/html/Choo_Scalable_Feature_Matching_via_State_Space_Modeling_and_Sparse_Correlation_CVPR_2026_paper.html) 与 [TraqPoint](https://openaccess.thecvf.com/content/CVPR2026/html/Liu_From_Pairs_to_Sequences_Track-Aware_Policy_Gradients_for_Keypoint_Detection_CVPR_2026_paper.html)。SLiM 根据细匹配的双 softmax 概率排序。

在仓库根目录执行，`BASE` 为资源目录，`OUT` 为本次独立输出目录。所有对比方法用同一个 `PAIR`。示例取昼夜组内 D13 相对 M01 的 Pre 和 NCM 同时提升、D13 的 Pre 超过 80% 且成功的 29 对，按 Pre 增益取中位图对。

```bash
python tools/v34_external/cvpr_sources.py --base "$BASE"
PAIR='DGIM_test_datasets/expanded_MRSI_dataset/6 day-night/000/07.npy'
python -m tools.v34_external.benchmark --base "$BASE" --output "$OUT" --method D13 --mode smoke
python -m tools.v34_external.benchmark --base "$BASE" --output "$OUT" --method D13 --mode timing
python -m tools.v34_external.benchmark --base "$BASE" --output "$OUT" --method D13 --mode score --pair "$PAIR"
# 全部 19 种方法都评分后运行
python -m tools.v34_external.examples "$OUT" "$OUT/examples" "$PAIR"
```

独占单张 RTX 5090，batch 1，预热 20 对、计时 100 对，种子 66。同步计时从内存中的灰度图到 CPU 上的匹配坐标与分数，含尺寸变换、模型需要的归一化和设备间传输，不含图片解码、单应性估计与绘图。256 的准确率仍以同一 512 像素坐标系计算。参数量为部署时模型中全部参数，含冻结特征提取器，不含训练专用教师。图对按前向重投影误差不超过 5 px 计为正确，精度和正确点数均逐图平均。正确点数不足 20 时判失败，RMSE 记 10 px。
