# TVMCT：解耦长视频中的时间定位与音画对应

**Text–Video Temporal Masking with a Cross-Modal Co-Time Kernel**

给定一段两次出现关门声的视频，模型可能需要回答两个不同的问题：

- “第二次关门声发生在几秒到几秒？”——需要报告时间边界。
- “画面中的人关门时，背景里在说什么？”——需要找到同期的声音，不一定需要先算出秒数。

TVMCT 对这两种关系采用不同的注意力规则。**文本查询视频时，减去短周期时间区段的点积；音频与视频相互查询时，保留原有打分，再加一个可学习的相对时差核。** 原始 TM-RoPE 坐标和旋转频率保持不变。

本仓库提供 Qwen2.5-Omni-7B Thinker 上的训练、推理、评测和测试代码。主配置为 [rf_split_host_TVMCT.yaml](configs/rf_split_host_TVMCT.yaml)，核心实现是 [attention.py](dcrope/attention.py) 中的 `route_tau` 和 `cotime_features`。包内沿用研究项目的 `dcrope` 模块名。仓库不附预训练模型、微调权重、视频或原始问答数据。

[研究动机](#motivation) · [方法](#method) · [实验结果](#results) · [安装与测试](#install) · [训练](#training) · [评测](#evaluation) · [代码索引](#code)

<a id="motivation"></a>
## 1. 从音频压缩到时间信息的分工

### 1.1 压缩不是全部原因

最初的问题来自可变码率音频：合并相邻 token 后，如果按压缩后的序号计时，时间轴会产生漂移。让合并后的 token 保留其首个原始音频帧的位置（`audio_pos: time`），就能避免这种重新编号引起的漂移。额外时间编码的部分收益在不压缩时仍然存在，因此需要进一步研究模型从哪个模态读取时间。

### 1.2 同一个时间单位，不同的表示方式

在 Qwen2.5-Omni-7B 中，每个查询头有 128 维，即 64 对旋转维度。TM-RoPE 将它们按时间、高度、宽度分成 16、24、24 对。忽略公共位置偏移和取整，音频和视频的位置可写成：

$$
p_A=(25\tau,25\tau,25\tau), \qquad p_V=(25\tau,h,w).
$$

音频所有频率对都表示时间，视频只有前 16 对直接表示时间，其余表示空间。视频时间区段的单对周期约为 0.25–6.4 秒。按 0.5 fps 采样且每两个视频帧构成一个时间网格时，网格间隔已达 4 秒。短周期相位在长视频中反复出现，可能干扰定位。**6.4 秒是单对频率的最长周期，不是整个模型的理解时长上限。**

### 1.3 改善定位，为什么会损失音画对应？

固定音频设置，只改变视频计时方式，观察 ChronusAV 的声音定位（A2T）和根据画面描述同期声音（V2A）。以下是随机帧率训练、0.5 fps 评测的历史对照，分数越高越好。

| 做法 | A2T · mIoU × 100 | V2A · CIDEr |
|---|---:|---:|
| 原始 TM-RoPE（Host） | 71.92 | 147.04 |
| 视频改用时间网格序号（VisOrd） | 76.24 | 约 111 |
| 视频位置改为每 4 秒一个单位（Scaled） | 76.58 | 约 119 |

换一个方向，在时间区段用 30–1800 秒的长周期替换第 8–15 对（P8L），A2T 提升 4.92，但 V2A 下降 17.52。用视频网格序号再加同时刻核（VCT），A2T 提升 5.56，V2A 仍下降 16.54。两条路线都同时改变了多个模态配对的打分。

时钟干预进一步区分了两种需求：

- **读时间。** 固定内容，只把音频时钟缩为 0.8 倍。Host 的 A2T 音频跟随度为 0.56，使用 TVM 后为 0.93。跟随度为 1 表示预测完全跟随缩放后的时钟。这是干预诊断，不是定位准确率。
- **找同期内容。** 在 Host 中，仅把视频位置后移 16 秒，V2A 下降 3.4 CIDEr，未达显著；把实际音频内容延迟 4 秒则下降 25.5。显式视频位置与音画内容同步不能等同。

因此，TVMCT 保留媒体内部的时序和原始音画交互，只针对文本读视频、音频查视频、视频查音频三种方向进行干预。以上历史变体用于解释设计动机；本仓库提供 Host、TVM、CT 和 TVMCT 四个直接对照配置。

<a id="method"></a>
## 2. 方法

设 $i$ 是 query，$j$ 是 key，模态 $c_i,c_j\in\{T,A,V\}$ 分别表示文本、音频、视频。$S^0$ 为经过原始 TM-RoPE 旋转、除以 $\sqrt{D}$ 后的注意力分数，$S^t$ 仅保留时间区段对该分数的贡献。原有因果掩码与 padding 掩码照常生效。

$$
S_{ij}=S^0_{ij}
-m\,\mathbf{1}_{(c_i,c_j)=(T,V)}S^t_{ij}
+\mathbf{1}_{(c_i,c_j)\in\{(A,V),(V,A)\}}K^{\ell,h,d}(\tau'_i-\tau'_j).
$$

| Query ↓ / Key → | 文本 | 音频 | 视频 |
|---|---|---|---|
| 文本 | 原始 | 原始 | 原始 − $m S^t$ |
| 音频 | 原始 | 原始 | 原始 + $K^{A\to V}$ |
| 视频 | 原始 | 原始 + $K^{V\to A}$ | 原始 |

### 2.1 TVM：只屏蔽文本查询视频时的时间点积

前 100 个优化步将 $m$ 从 0 线性升到 1，默认推理时为 1。它既不删除视频 token，也不把时间坐标置零。后者仍会产生未旋转的内容点积，和去掉整段点积并不等价。视频的其余维度仍可被文本查询；视频内部以及音画之间的原始时间打分仍保留。

在本模型采用的半维配对布局中，16 对时间维度对应 `[0:16]` 和 `[64:80]`，不是连续的前 32 维。TVM 本身不增加参数。

### 2.2 CT：为音画交互补充多尺度相对时差

令 $\Delta=\tau'_i-\tau'_j$，周期 $P_f\in\{2,4,8,16,32,64,128,256,512,1024\}$ 秒。对每层 $\ell$、每个查询头 $h$ 和每个跨模态方向 $d$ 单独学习：

$$
K^{\ell,h,d}(\Delta)=\sum_f\left[
a_f^{\ell,h,d}\cos(2\pi\Delta/P_f)-
b_f^{\ell,h,d}\sin(2\pi\Delta/P_f)
\right].
$$

余弦项对正负时差对称，正弦项可以区分领先和滞后。这里按 **query 时间减 key 时间** 定义时差，因此与实现一致使用负号。核不依赖当前 token 内容，也不强制零时差得分最高。它是可学习的偏置，不是只允许同一秒交互的硬掩码。

`τ′` 来自 [tau.py](dcrope/tau.py)：先计算序列中相邻 token 的物理时间增量，再逐步累加变换后的增量。默认参数下，单位为秒：

$$
w(x)=\operatorname{sign}(x)\min(|x|,1+2\log(1+|x|)),\qquad
\tau'_i=\tau'_{i-1}+w(\tau_i-\tau_{i-1}).
$$

短间隔保持不变，大跳跃被压缩；保留符号以支持交错音视频序列中的非单调时间。这里不是直接对绝对时间或最终的两两时差取对数。

### 2.3 参数、初始化与计算代价

`dc_cotime` 的形状为 `[层, 查询头, 方向, 周期, 正余弦系数]`。在 7B 模型上共有 **28 × 28 × 2 × 10 × 2 = 31,360** 个新增参数。系数初始为零，配合初始 $m=0$，打分在数学上与 Host 相同。

实现将 TVM 路由和 CT 的正余弦特征拼到 Q/K，V 补零，保留原始 $1/\sqrt{128}$ 缩放。CT 的 Q 和 K 各带 $D^{1/4}$ 因子，抵消该缩放。主配置下 SDPA 输入头宽为 232：原始 128 维中将时间部分置零，再拼接两组各 32 维的时间特征及两个方向各 20 维的 CT 特征；输出裁回 128 维。无需显式构造额外的全长两两时差矩阵，但注意力计算和显存成本并非零。**31,360 是新增参数数目，不是全部可训练参数数目。**

<a id="results"></a>
## 3. 实验结果与边界

以下为原研究单种子实验记录，非本次打包时重新训练的结果。Host 使用相同数据、训练预算和压缩设置微调，非零样本模型。TVMCT 默认训练和推理均启用掩码。表中 TVMCT 分数由原记录的基线与差值相加还原，末位可能受四舍五入影响。

| 基准 / 任务 | 指标 | Host | TVMCT | 差值 |
|---|---|---:|---:|---:|
| ChronusAV · V2T 视觉事件定位 | mIoU | 50.98 | 52.92 | +1.94* |
| ChronusAV · A2T 声音事件定位 | mIoU | 71.92 | 74.21 | +2.29* |
| ChronusAV · T2V 给定时段描述画面 | CIDEr | 60.05 | 60.73 | +0.68 |
| ChronusAV · T2A 给定时段描述声音 | CIDEr | 264.00 | 279.24 | +15.24* |
| ChronusAV · V2A 根据画面描述声音 | CIDEr | 147.04 | 152.70 | +5.66 |
| ChronusAV · A2V 根据声音描述画面 | CIDEr | 58.02 | 57.62 | −0.40 |
| LongVALE TVG · 0.5 fps | mIoU | 31.16 | 33.88 | +2.72* |
| LongVALE TVG · 1 fps | mIoU | 32.91 | 36.11 | +3.20* |
| SONIC-O1 · Task 3，相对片段时间 | mIoU | 23.72 | 24.26 | +0.54 |
| UnAV-100 | mIoU | 51.75 | 53.83 | +2.08* |
| Daily-Omni | Acc. | 68.67 | 69.59 | +0.92 |
| WorldSense | Acc. | 46.44 | 46.06 | −0.38 |

定位和准确率使用 0–100 标度；ChronusAV 默认 0.5 fps。`*` 表示原实验按视频聚类的配对 bootstrap 95% 差值区间未跨零，不代表多种子稳定性。ChronusAV 六项各自相对 Host 的百分比变化取算术平均为 **+2.84%**，不是将 mIoU 和 CIDEr 直接平均。

**组件消融。** TVM 单独使用时，A2T 相对 Host +2.49、V2A −5.40。加入 CT 后，A2T 为 +2.29、V2A 为 +5.66。主要观察是定位改善的同时，V2A 没有出现此前大幅下降；不能据此声称 V2A 显著优于 Host，也不能把两次训练的全部差异都归因于一个组件。

**训练与推理。** 保留 TVMCT 权重和 CT，仅在推理时关闭 TVM，较正常 TVMCT 的 V2T −0.15、A2T +0.16、LongVALE −0.05，但 T2A −4.87 CIDEr。这说明定位收益基本保留，支持掩码主要影响训练过程的解释，但其他任务仍可能依赖推理掩码。

**局限。** 未在所有分布外任务上观察到显著收益。SONIC-O1 的 +0.54 未达显著；UnAV-100 包含大量覆盖整段视频的事件，需要结合预测时长偏好解释。这里的证据来自一个模型家族的一种几何布局，不能直接外推到其他布局。

<a id="install"></a>
## 4. 安装与无权重测试

建议在 Linux、Python 3.12 环境中运行。实验使用 PyTorch 2.14 与 Transformers 5.14.x。模型补丁依赖该版本的旋转编码和注意力接口，代码会校验版本。视频处理需要 FFmpeg；ChronusAV 描述评分还需要 Java（PTBTokenizer / METEOR）。

```bash
git clone https://github.com/FYYDCC/tvmct.git
cd tvmct
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
# 按驱动选择 PyTorch wheel；以下为原实验的 CUDA 12.6 示例
python -m pip install torch==2.14.0 torchaudio==2.14.0 torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install -e '.[dev,eval]'
python -m pytest tests/test_tvmct.py
python -m pytest
```

只做 CPU 验证时，可将 PyTorch wheel 索引换为 `https://download.pytorch.org/whl/cpu`。测试使用随机初始化的小型 Thinker 和合成张量，不下载 7B 权重。重点检查四份配置、按模态逐项计算的分数、双向 CT 梯度、零初始化、掩码渐入和 KV 缓存解码。脚本中的路径均相对于仓库根目录。

<a id="training"></a>
## 5. 训练与对照实验

### 5.1 外部输入

准备 [Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B)、LongVALE 和 ChronusAV。遵循各数据集与模型的使用条款。默认目录如下，也可以修改四份配置中的 `model_path`、`train_manifest`、`video_root`：

```text
models/Qwen2.5-Omni-7B/                       # 预训练权重、配置和 processor
data/raw/long_omni/train/LongVALE/             # 视频相对路径根目录
data/raw/long_omni/manifests/
  randfps_noshift_xm.jsonl                     # 最终训练清单
data/raw/long_omni/test/LongVALE/
  longvale-annotations-eval.json
  videos/
data/chronusav/
  chronusAV_train.json
  raw_videos/train/
  raw_videos/test/test/
  test/                                       # 六个 *_openqa.json
```

训练只需要模型、最终 JSONL 和其引用的媒体；无需预先运行评测。每行是一条样本。下面是格式示例，不是完整训练集：

```json
{"id":"demo-a2t","videos":[{"path":"demo.mp4","index":0,"fps":0.5,"use_audio_in_video":true,"resized_height":224,"resized_width":392}],"duration":60.0,"turns":[{"role":"user","content":[{"type":"video","index":0},{"type":"text","text":"When is the door closed?"}]},{"role":"assistant","content":[{"type":"text","text":"From 12.00 seconds to 14.00 seconds."}]}],"meta":{"dataset":"ChronusAV","task":"a2t","estimated_text_tokens":60,"estimated_total_tokens_1x":3576}}
```

绝对视频路径直接使用，相对路径从 `video_root` 解析。默认 `train.task_sampling` 要求过滤后仍有 `a2t, t2a, v2a, a2v, v2t, t2v, instruction_tuning, boundary_perception` 八种任务。只用自己的子集时，删去不存在的任务权重，并按样本量缩短训练。不要混入评测视频。

### 5.2 从已有的单轮问答构建清单

已有最终清单可跳过本节。原始 LongVALE 多轮标注清洗、视频可用性筛选和历史混合清单不随仓库发布；下面提供从已整理的问答对开始的流程，不保证从不同数据快照逐行重建原实验。

1. 将 LongVALE 训练标注转为上述单轮 JSONL，时间戳换成以秒为单位的文本，任务标记为 `instruction_tuning` 或 `boundary_perception`，保存为 `data/raw/long_omni/manifests/longvale_train_pairs.jsonl`。排除缺失媒体、无效时间引用及重复问答。
2. 用 `prepare_chronusav_train.py` 生成 ChronusAV 的四类基础问答。脚本按 LongVALE 测试标注排除重叠视频。保留 `meta.source_video_id`、`meta.source_segment` 等字段，跨模态问答构造器需要它们。
3. 将两套无时间平移的基础问答合并，再添加 V2A/A2V 并随机分配帧率。以下 `cat` 是使用自备问答的简化合并；已有原实验 `noshift_lv_cav_full.jsonl` 时跳过该合并。

```bash
M=data/raw/long_omni/manifests
python scripts/prepare_chronusav_train.py
cat "$M/longvale_train_pairs.jsonl" data/chronusav/chronusav_train_pairs.jsonl > "$M/noshift_lv_cav_full.jsonl"
python scripts/build_xmodal_manifest.py
python scripts/build_randfps_noshift_manifest.py
```

原实验最终清单含 206,563 条样本；每行在预算允许的帧率中抽样（0.25、1/3、0.4、0.5、2/3、1 fps）。训练按任务权重抽样，1,078 步并非遍历全部清单。音频 10% 不压缩，其余按 1–3 倍目标比率采样，合并相邻的相似音频特征。视频不做额外 token 压缩。

### 5.3 启动训练

| 配置 | TVM | CT | 用途 |
|---|:---:|:---:|---|
| [rf_off_host](configs/rf_off_host.yaml) | 否 | 否 | 匹配训练的原始 TM-RoPE |
| [rf_split_host_TVM](configs/rf_split_host_TVM.yaml) | 是 | 否 | 仅文本到视频的掩码 |
| [rf_split_host_ACT](configs/rf_split_host_ACT.yaml) | 否 | 是 | 仅音画时差核 |
| [rf_split_host_TVMCT](configs/rf_split_host_TVMCT.yaml) | 是 | 是 | 完整方法 |

`mode: split` 是调用注意力路由的实现入口；`tau_route: host` 和 `split_vision_t: host` 保留了原始旋转与视频坐标。`tau_freq.num_bands: 8` 不是 CT 的周期个数；真正控制 CT 的是 `cotime_periods`。

```bash
export OMP_NUM_THREADS=4
RUN=rf_split_host_TVMCT
accelerate launch --config_file configs/accelerate_fsdp.yaml \
  -m dcrope.train --config "configs/${RUN}.yaml"
```

原实验使用单机 8 × H20、FSDP2、BF16、每卡 batch 1、梯度累积 4、全局 batch 32；最大序列 40,960 tokens，最大音频时长 600 秒，seed 0。冻结音频和视觉编码器，微调 Thinker 文本主干与输出头，主学习率 `1e-5`，CT 学习率 `2e-3`，预热 100 步。改变进程数时也要核对全局 batch、显存和训练步数。

训练结果写入 `runs/<RUN>/final/`。**应保留整个目录**：标准模型权重与 processor 之外，`dc_state.pt` 保存方法配置及额外参数。只加载标准权重、绕开本项目的评测入口，不等价于 TVMCT 推理。仅加载自己生成或可信来源的 checkpoint。

<a id="evaluation"></a>
## 6. 评测和推理时消融

### 6.1 最小评测：LongVALE TVG

准备第 5 节中的 LongVALE 测试目录，使用完整微调 checkpoint。单卡推理示例（需足够显存）：

```bash
RUN=rf_split_host_TVMCT
NUM_GPUS=1 SETTINGS=def BENCHES="longvale_tvg" \
  bash scripts/eval_mix2_suite.sh "$RUN"
```

输出在 `eval/mix2/longvale_tvg/<RUN>_def/`。检查 `summary.json` 中的 `n`、`errors`、`parsed` 和 `compression_ratio`。定位评分脚本同时输出 `official_exact` 和 `continuous_seconds`，前者量化到 00–99 的时间坐标，后者直接在秒上计算。对比实验必须使用同一协议；按 ChronusAV 子任务查看连续秒数结果，LongVALE 主表用 `official_exact`。

### 6.2 六个基准

ChronusAV 需要在 `data/chronusav/test/` 放入 `v2t_openqa.json`、`a2t_openqa.json`、`t2v_openqa.json`、`t2a_openqa.json`、`v2a_openqa.json`、`a2v_openqa.json`。测试视频名为 `<id>.mp4`。其他评测集按各自官方格式放在 `data/raw/{sonic_o1,unav100,daily_omni,worldsense}/`，其中 UnAV-100 需要 `data/test.parquet` 与 `videos/`，SONIC-O1 使用 `vqa/task3_temporal_localization/` 与 `dataset/videos/`。

```bash
python scripts/prepare_chronusav.py
python scripts/build_chronusav_caption.py
python scripts/build_sonic_o1.py --protocol relative
python scripts/build_unav100.py
python scripts/build_avqa.py daily_omni
python scripts/build_avqa.py worldsense

RUN=rf_split_host_TVMCT
NUM_GPUS=8 SETTINGS=def bash scripts/eval_mix2_suite.sh "$RUN"
# 可选：跨帧率测试
SETTINGS=def BENCHES="chronusav_fps025 chronusav_fps1 longvale_tvg_fps1" \
  bash scripts/eval_mix2_suite.sh "$RUN"
```

`def` 使用相似度阈值 0.625402，实际压缩率随数据变化；`SETTINGS=1.0` 关闭压缩。各 benchmark 按视频分片，同一视频的多个问题复用前缀。脚本跳过已有 `summary.json` 的目录；切换权重或实验时应设置新的 `TAG` 或 `OUT_ROOT`，避免混用旧结果。

### 6.3 固定训练权重，单独关掉一个组件

```bash
RUN=rf_split_host_TVMCT
export BENCHES="chronusav_fps05 chronusav_cap longvale_tvg" SETTINGS=def
TAG=no_tvm EXTRA_ARGS="--diag_t_mask none" bash scripts/eval_mix2_suite.sh "$RUN"
TAG=no_ct EXTRA_ARGS="--diag_zero_dc dc_cotime" bash scripts/eval_mix2_suite.sh "$RUN"
```

这两条命令测试的是**训练完成后**是否仍依赖特定组件，不等同于使用 `rf_split_host_ACT` 或 `rf_split_host_TVM` 从头微调。前者检验推理依赖，后者比较训练策略。

<a id="code"></a>
## 7. 代码索引

- [dcrope/attention.py](dcrope/attention.py)：`cotime_features` 实现正余弦核，`route_tau` 按 query/key 模态构造打分，`dcrope_sdpa_attention_forward` 保留原始缩放。
- [dcrope/patch.py](dcrope/patch.py)：注册 Qwen2.5-Omni 注意力接口、零初始化 CT 系数、冻结编码器并设置参数组。
- [dcrope/positions.py](dcrope/positions.py)、[dcrope/tau.py](dcrope/tau.py)：原始坐标、模态标签和累计时间。
- [dcrope/model.py](dcrope/model.py)、[dcrope/generate.py](dcrope/generate.py)：多模态输入、checkpoint 以及前缀缓存解码。
- [dcrope/train.py](dcrope/train.py)：采样、掩码渐入、分布式微调与模型导出。
- [scripts/eval_mix2_suite.sh](scripts/eval_mix2_suite.sh)：评测入口；[tests/test_tvmct.py](tests/test_tvmct.py)：同时开启 TVM 与 CT 的独立参考公式及缓存解码测试。

代码还保留共享框架所需的可选压缩接口。TVMCT 默认不启用 OmniZip；其第三方实现与许可位于 [dcrope/third_party](dcrope/third_party/)。