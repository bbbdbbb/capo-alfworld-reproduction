# CAPO、PPO、GRPO 的 ALFWorld 复现交接

本仓库用于在 Linux 的 **单机 8×40 GiB GPU** 上，以 Qwen3-1.7B、ALFWorld 和 **seed 41** 分别完成 CAPO、PPO、GRPO 的训练、评测与绘图。每组训练 **200 步**。有三个八卡节点时，每台跑一组。只有一台时，按 CAPO、PPO、GRPO 依次运行。

结果表报告 ALFWorld Seen 和 Unseen 的成功率，曲线画训练奖励和 critic loss，对应论文图 5 的 ALFWorld 两个面板。论文图 5 的默认骨干为 4B，本交接使用 1.7B，报告单次结果。CAPO 是依据论文式 (4)–(6) 补齐的实现，ALFWorld 沿用公开代码的终局成功奖励。[CAPO v5 论文](https://arxiv.org/pdf/2604.18401v5) · [公开源码固定版本](https://github.com/AgentR1/CAPO/tree/175e6b6af4d452bc05d3ed548c3be36234711642)

## 1. 核对资源并初始化

在各八卡节点确认申请到 **同一节点的 8 张卡**。环境基线为 Linux x86_64、Python 3.10、PyTorch 2.8 / CUDA 12.8、vLLM 0.11.0、Transformers 4.57.6、Ray 2.55.1、FlashAttention 2.8.3。CUDA 驱动与系统库须支持该环境。显存模式为 BF16、FSDP 全分片，actor/critic 的参数和优化器 CPU offload。建议每组预留约 **200 GiB 可用主存**和 **500 GB 可用磁盘**，用首轮实测调整作业配额。原四卡模型和优化器检查点约 42.5 GB，八卡的实际大小以首轮存盘为准。[CUDA 12.8 驱动要求](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-toolkit-release-notes/index.html) · [vLLM 0.11.0 环境文档](https://docs.vllm.ai/en/v0.11.0/getting_started/installation/gpu.html)

准备机需有 Git、curl、GNU coreutils 和可创建 `venv` 的 Python 3.10。若解释器名称或路径不同，设置 `CAPO_TRAIN_PYTHON=/path/to/python3.10`。构建离线 wheelhouse 时还需要能编译本地扩展的 Linux 工具链。使用调度器时，在 GPU 分配中执行 GPU 预检。

仓库公开，合作者可以直接克隆。以下以持久存储 `/data/$USER` 为例，各节点都用同一份仓库提交。

```bash
mkdir -p "/data/$USER"
cd "/data/$USER"
git clone https://github.com/bbbdbbb/capo-alfworld-reproduction.git
cd capo-alfworld-reproduction
export CAPO_ROOT="$PWD"

nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
free -h
df -h . /dev/shm
git rev-parse HEAD

bash scripts/prepare.sh source
bash scripts/prepare.sh env
bash scripts/prepare.sh assets
```

`prepare.sh source` 下载原作者源码，在 `src/CAPO` 固定提交并应用本仓库补丁。`env` 在 `envs/train` 建环境。服务器可联网且已获得 GPU 分配时，可用 `bash scripts/prepare.sh all` 串行准备并预检。进入 GPU 作业分配后运行 `bash scripts/prepare.sh preflight` 检查依赖、资产和设备。

```text
capo-alfworld-reproduction/
  scripts/             环境、启动和 Slurm 入口
  config/              依赖版本、模型和数据的 SHA-256 清单
  patches/             CAPO 公式及 ALFWorld/RL 训练适配
  tools/report.py      汇总评测并生成图表
  src/CAPO/            prepare 下载的原始源码及补丁
  envs/train/          Python 环境
  data/alfworld/       train.parquet、valid_seen.parquet、valid_unseen.parquet、games/
  models/Qwen3-1.7B/   同一基础权重，供三组初始化
  runs/                各组独立的日志、轨迹、评测、检查点
  reports/             生成的统计表及图表
```

## 2. 数据集和权重下载命令

`bash scripts/prepare.sh assets` 会下载、核对 SHA-256 并准备游戏文件。需要手工下载或用联网中转机时，执行以下命令。使用支持 `hf download` 的 Hugging Face CLI，例如交接环境中的 `huggingface-hub==0.36.2`。

```bash
ROOT="$PWD"
HF="$ROOT/envs/train/bin/hf"  # 中转机可改为该机的 hf 路径
mkdir -p "$ROOT/data" "$ROOT/models"

"$HF" download Melmaphother/Agent-R1-data --repo-type dataset \
  --revision 5559836557a4d5ca8ce4cd2f747bdb1fb1eb61c5 \
  --include 'alfworld/games.zip' 'alfworld/*.parquet' \
  --local-dir "$ROOT/data"

"$HF" download Qwen/Qwen3-1.7B \
  --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --local-dir "$ROOT/models/Qwen3-1.7B"

CAPO_OFFLINE=1 bash scripts/prepare.sh assets
```

模型约 **4.08 GB**，数据压缩文件约 **92 MB**。脚本校验四个数据文件和十个模型文件，准备 `games/`。训练集 3,553 条，评测 Seen 140 条、Unseen 134 条，游戏文件共 3,827 个。[数据固定版本](https://huggingface.co/datasets/Melmaphother/Agent-R1-data/tree/5559836557a4d5ca8ce4cd2f747bdb1fb1eb61c5/alfworld) · [权重固定版本](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e)

算力节点无法联网时，在联网机准备资产，再同步压缩包、parquet 和模型目录。示例中的主机名和目录由合作者替换。

```bash
ssh user@training-node 'mkdir -p /data/user/capo-alfworld-reproduction/data /data/user/capo-alfworld-reproduction/models'
rsync -avP data/alfworld/ user@training-node:/data/user/capo-alfworld-reproduction/data/alfworld/
rsync -avP models/Qwen3-1.7B/ user@training-node:/data/user/capo-alfworld-reproduction/models/Qwen3-1.7B/
# 在算力节点的仓库根目录执行
CAPO_OFFLINE=1 bash scripts/prepare.sh assets
```

离线安装依赖时，在兼容的 Linux x86_64 / CPython 3.10 环境构建 wheelhouse，再传给目标节点。CUDA/FlashAttention wheel 需匹配实际 ABI。

```bash
# 联网准备机
bash scripts/prepare.sh source
CAPO_WHEELHOUSE=/tmp/capo-wheels bash scripts/prepare.sh wheelhouse
ssh user@training-node 'mkdir -p /data/user/capo-alfworld-reproduction/src /data/user/capo-wheels'
rsync -avP src/CAPO/ user@training-node:/data/user/capo-alfworld-reproduction/src/CAPO/
rsync -avP /tmp/capo-wheels/ user@training-node:/data/user/capo-wheels/

# 在目标机仓库根目录运行
CAPO_OFFLINE=1 bash scripts/prepare.sh source
CAPO_OFFLINE=1 CAPO_WHEELHOUSE=/data/user/capo-wheels bash scripts/prepare.sh env
```

## 3. 三组实验参数

| 配置 | CAPO | PPO | GRPO |
|---|---|---|---|
| 每步提示数 × 轨迹数 | 128 × 1 | 128 × 1 | 16 × 8 |
| 优势 | 动作级 GAE，γ 0.99、λ 1 | token 级 GAE，γ 0.99、λ 1 | 同提示组内标准化的轨迹回报 |
| 策略比率 | 动作级中心化长度校准，裁剪 0.001 | token PPO，裁剪 0.2 | token 策略比率，裁剪 0.2 |
| Actor / critic 学习率 | `1e-6` / `1e-5` | `1e-6` / `1e-5` | `1e-6` / 无 critic |

三组同用 seed 41、128 个有效采样、全局 actor PPO minibatch 配置 128、一次优化 epoch、context `8192 / 4096`、每轨迹最多 20 次环境动作。采样温度 1，`top_p=1`、`top_k=-1`。评测为贪婪生成，每个任务一次。vLLM 用 BF16，TP=1，`gpu_memory_utilization=0.25`，`max_num_seqs=16`，分块预填充 `4096`，上下文 `12288`，启用 CUDA Graph。算法细节和 Hydra 默认值以 launch 归档的生效配置为准。[论文实验设置与附录](https://arxiv.org/html/2604.18401v5#S4)

### 40 GiB 实卡验收

启动器默认 actor/critic **每卡 micro-batch 1**，可通过 `--micro-batch 2` 或 `--micro-batch 4` 提升。GRPO 没有 critic。原四张 A800 80 GiB 的 CAPO 试验通过真实预留把每卡可用量压到约 39 GiB，完成了训练和存盘。`4/4` 跑到第 30 步时，扣除预留后的整卡采样最高 **36.57 GiB**，PyTorch 分配和预留高水位分别为 **40.55 GiB** 和 **45.54 GiB**。八张 40 GiB 实卡需要重新验收。每组先用正式长度和 128 条轨迹运行一完整步，核对 rollout、有限损失与梯度、显存高水位、OOM 日志和可读检查点。实卡 `4/4` 短跑通过后可用相同配置提交正式训练。若做吞吐对比，三组使用经过各自验收的相同 micro-batch，记录实际配置。

## 4. 配置检查和短跑

在装好环境的仓库根目录，先导出 Hydra 配置。`config` 可在无 GPU 的准备节点执行。`smoke` 在已分配到八卡的节点执行，输出单独的目录。开启动作验证前保持分配内的 `CUDA_VISIBLE_DEVICES`，由调度器设置时直接继承。

```bash
PY="$PWD/envs/train/bin/python"
"$PY" scripts/run.py capo config
"$PY" scripts/run.py ppo config
"$PY" scripts/run.py grpo config

# 各自对应的节点跑一条。单节点时依次跑。
"$PY" scripts/run.py capo smoke --run-name capo-s41-smoke --micro-batch 1
"$PY" scripts/run.py ppo smoke --run-name ppo-s41-smoke --micro-batch 1
"$PY" scripts/run.py grpo smoke --run-name grpo-s41-smoke --micro-batch 1
```

每个短跑检查 `runs/<name>/train.log`、`rollout/1.jsonl`、`checkpoints/global_step_1/`、`gpu-status.csv` 和 `resolved.yaml`。短跑的验证样本有上限，用于检查链路。若日志中出现 CUDA OOM、Ray 低内存杀进程或非有限梯度，先保存失败日志，再按显存/主存具体原因调整。全长短跑通过后，从基础模型权重启动正式 200 步。

## 5. 正式训练和断点续跑

### 无调度器的三个八卡节点

在每台节点的仓库根目录各运行对应的一条命令，分别保存到三个独立目录。直接运行可在持久终端如 `tmux` 中保持进程。

```bash
PY="$PWD/envs/train/bin/python"
# 节点 1
"$PY" scripts/run.py capo train --run-name capo-s41 --micro-batch 1
# 节点 2
"$PY" scripts/run.py ppo train --run-name ppo-s41 --micro-batch 1
# 节点 3
"$PY" scripts/run.py grpo train --run-name grpo-s41 --micro-batch 1
```

三组同节点顺序运行时，等前一组退出并释放 GPU 后再提交下一组。训练在第 0 步做全量基线，第 100、200 步做同一全量评测。首步额外存盘，后续每 25 步存盘。常规训练默认每个角色保留最近两个检查点。

### Slurm 并行提交

从仓库根目录执行。模板每个作业申请一个节点的八张 GPU。分区、GPU 类型、CPU 和主存参数按集群规则补充。若集群需要明确节点，可用各不相同的 `--nodelist`，或由调度器自动分配三个节点。

```bash
mkdir -p logs
sbatch --job-name=capo-s41 --output=logs/%x-%j.log scripts/slurm.sbatch capo train --run-name capo-s41 --micro-batch 1
sbatch --job-name=ppo-s41  --output=logs/%x-%j.log scripts/slurm.sbatch ppo train  --run-name ppo-s41  --micro-batch 1
sbatch --job-name=grpo-s41 --output=logs/%x-%j.log scripts/slurm.sbatch grpo train --run-name grpo-s41 --micro-batch 1
squeue -u "$USER"
```

传给 Slurm 和启动器的 GPU 是每个作业的 **8 张**，三组并行总共 **24 张**。同一节点的八张卡一并归对应作业使用。

### 保存权重和训练状态，断点续训

已有本仓库旧版本的合作者，更新仓库后先运行 `bash scripts/prepare.sh source`，补齐检查点驱动状态补丁。此步骤可重复执行。

每次存盘同步写入 actor 权重、优化器、学习率调度器和各 rank 的 Python、NumPy、PyTorch CPU/GPU 随机状态。CAPO 和 PPO 同时保存 critic 的对应分片。`data.pt` 保存数据加载进度，`driver_state.pt` 保存训练驱动步号和 CPU 随机状态。全部写入成功后，才原子替换 `latest_checkpointed_iteration.txt`。最近一次存盘后尚在执行的训练步会在续训时重跑，vLLM 独立采样状态随引擎重建。

续跑用新运行名。`--resume-latest` 会校验已提交的八卡分片及训练状态，跳过未提交或损坏的检查点，并默认沿用原来的 micro-batch。续训从完成步的下一步开始，保留原来的 200 步总预算。旧段和新段的评测日志可在出图时合并。以下以 CAPO 为例，PPO 和 GRPO 使用各自的作业目录。

```bash
"$PWD/envs/train/bin/python" scripts/run.py capo train \
  --run-name capo-s41-resume \
  --resume-latest "$PWD/runs/capo-s41"

# 也可明确选择一个已提交的检查点
"$PWD/envs/train/bin/python" scripts/run.py capo train \
  --run-name capo-s41-from25 \
  --resume-from "$PWD/runs/capo-s41/checkpoints/global_step_25"
```

恢复时使用同一方法、八卡拓扑、基础模型、数据版本和 seed。旧版八卡检查点可以恢复已保存的状态，训练驱动随机状态从新版写入的检查点起才有记录。四卡检查点的 FSDP 分片与八卡拓扑有差异，此交接的三个八卡作业从同一基础权重开始。检查点用于恢复完整训练，仅模型权重则用于初始化。只恢复本团队可信的检查点。

## 6. 最终测试、打分和图表

用各组 **第 200 步**检查点做独立测试。各方法使用完整 Seen 140、Unseen 134，评测条件与训练内评测一致。三组在各自节点执行对应行。为节省 GPU 时段，也可直接使用训练内已经完成的 `validation/200.jsonl`，并在结果里记清测试来源。

```bash
PY="$PWD/envs/train/bin/python"
"$PY" scripts/run.py capo eval --run-name capo-s41-eval200 \
  --checkpoint "$PWD/runs/capo-s41/checkpoints/global_step_200"
"$PY" scripts/run.py ppo eval --run-name ppo-s41-eval200 \
  --checkpoint "$PWD/runs/ppo-s41/checkpoints/global_step_200"
"$PY" scripts/run.py grpo eval --run-name grpo-s41-eval200 \
  --checkpoint "$PWD/runs/grpo-s41/checkpoints/global_step_200"
```

**打分口径**。每条测试轨迹只计一次，按末步环境成功标志计成功数。每个划分分开报告 `成功数 / 完整任务数 × 100`。固定用第 200 步出最终表，训练过程用第 0、100、200 步绘制评测折线。训练奖励采用记录的 `train/rewards/trajectory/mean`，critic loss 采用 `critic/vf_loss`，仅 CAPO、PPO 有该项。缺失评测按缺失处理。

汇总机只需要各组的 `tensorboard/`、`validation/`、`train.log` 和配置记录。有关训练速度的图需要保留原始日志。模型与优化器文件留在算力机，除非需要在另一台八卡机复评。原始记录可以用 `rsync` 按组收集到汇总机的 `runs/`。

```bash
python -m pip install 'matplotlib>=3.6,<4' 'tensorboard==2.20.0'
python tools/report.py \
  --run CAPO=runs/capo-s41 --run PPO=runs/ppo-s41 --run GRPO=runs/grpo-s41 \
  --output-dir reports/alfworld-s41
```

有断点续跑时，按时间顺序给同一方法重复传入 `--run`，包括对应的独立评测目录。这样保留原始的第 0 步、旧段训练记录和后续轨迹。输出 `scores.csv`、`scores.md`、`training_metrics.csv`，以及 `training_curves` 和 `evaluation_curves` 的 PNG/PDF。短跑报告可验证链路，正式报告使用完整的三组 200 步结果。

```bash
python tools/report.py \
  --run CAPO=runs/capo-s41 --run CAPO=runs/capo-s41-resume25 \
  --run CAPO=runs/capo-s41-eval200 --run PPO=runs/ppo-s41 --run GRPO=runs/grpo-s41 \
  --output-dir reports/alfworld-s41
```

交回结果时保留实际 Hydra 配置、仓库提交、模型和数据 revision、训练及评测日志、最终检查点步号、各 split 分母，以及图表源 CSV。初次提交的代码和文档包含操作入口，正式实验结果由三组训练产出。

## 7. 发布结果到魔搭社区

私有结果库已设为 `bbbdbbb/capo-alfworld-results`。合作者需要由仓库所有者授予写入权限。GitHub 公开代码和文档，训练结果放在魔搭的私有数据集仓库中。[魔搭结果库](https://modelscope.cn/datasets/bbbdbbb/capo-alfworld-results) · [ModelScope Hub SDK](https://github.com/modelscope/modelscope_hub)

在能连到魔搭的汇总机执行。发布工具在独立环境安装，使用 SDK 登录或本地的 `MODELSCOPE_API_TOKEN` 环境变量。令牌由操作者通过安全提示或凭据管理器提供。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r config/modelscope-publish-requirements.txt
.venv/bin/ms-hub login
```

先用上节 `report.py` 生成统计表，再生成本地发布草稿。把每组的续训段也按顺序作为 `--run` 传入。`--config` 可选，用于记录生效参数。

```bash
PUB=.venv/bin/python
STAGE=reports/publish-native-8x40-s41

"$PUB" tools/publish_modelscope.py prepare \
  --reports reports/alfworld-s41 \
  --run CAPO=runs/capo-s41 --run PPO=runs/ppo-s41 --run GRPO=runs/grpo-s41 \
  --config CAPO=runs/capo-s41/resolved.yaml --stage "$STAGE"

# 审核草稿和 manifest.json 后，先预览上传清单
"$PUB" tools/publish_modelscope.py upload --repo bbbdbbb/capo-alfworld-results \
  --stage "$STAGE" --snapshot native-8x40-s41-final --dry-run

# 三组第 200 步的 Seen、Unseen 均完整时，正式发布到此快照名
"$PUB" tools/publish_modelscope.py upload --repo bbbdbbb/capo-alfworld-results \
  --stage "$STAGE" --snapshot native-8x40-s41-final
```

每个快照写入 `snapshots/<名称>/`。发布文件包括成功率与训练指标 CSV、PNG 曲线、选定的生效参数，以及由实际训练日志筛出的数值记录。原始日志、完整 Hydra 配置、模型权重与训练状态保存在本地结果目录或算力节点。阶段结果使用独立的快照名，缺少 200 步评测时保留缺失状态。现有 `snapshots/a800-capo-interim-s41-step30/` 收录四卡 A800 的 CAPO 基线评测和前 30 步训练记录，后续八卡正式结果用新的快照名发布。

## 来源与文件范围

原作者代码、模型权重、数据和环境二进制由准备脚本从各自来源获取。交接仓库提交自编写的适配代码、所需补丁、配置和说明。随上游下载的文件保留原版权声明和组件许可。[CAPO 上游](https://github.com/AgentR1/CAPO) · [ALFWorld 上游](https://github.com/alfworld/alfworld) · [Qwen3-1.7B 模型卡](https://huggingface.co/Qwen/Qwen3-1.7B)
