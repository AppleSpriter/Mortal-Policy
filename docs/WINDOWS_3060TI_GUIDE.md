# Windows + RTX 3060 Ti (8GB) + i5-12600KF + 16GB RAM 实战指南

本文档对应本 Fork 针对 Windows + 8GB 显存 + 16GB 内存的修复与默认配置（`mortal/config.win_3060ti_16g.toml`）。

## 1. 环境准备（Windows PowerShell）

1. **安装 Visual Studio Build Tools（MSVC）：** 安装时勾选「使用 C++ 的桌面开发」（用于 Rust 编译 `libriichi` 与 `mimalloc`）。
2. **安装 Rust（MSVC 工具链，需 >= 1.85 以支持 Edition 2024）：** 从 https://rustup.rs 下载运行 `rustup-init.exe`，安装完成后重开 PowerShell，确认 `rustc --version`。
3. **创建 Python 环境并安装 CUDA 版 PyTorch（推荐 Python 3.11 或 3.12）：**

```powershell
conda create -n mortal python=3.11 -y
conda activate mortal
# 按本机驱动选择 CUDA 12.4 / 12.6
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install numpy tqdm toml tensorboard
```

## 2. 一键编译并验证环境

在仓库根目录执行：

```powershell
.\scripts\build_windows.ps1
```

如果 `mimalloc` 编译偶发报错，改用：

```powershell
.\scripts\build_windows.ps1 -NoMimalloc
```

如需同时测默认 `hybrid_transformer`（分花色局部卷积 + 34-Token Transformer + 牌位解耦动作头）与原版 `resnet` 在本机 3060 Ti 上 `batch=128` 的真实单步耗时和峰值显存：

```powershell
python .\scripts\smoke_test.py --arch hybrid_transformer --bench-target
python .\scripts\smoke_test.py --arch resnet --bench-target
```

> **架构切换与跨架构对战：** `mortal/config.win_3060ti_16g.toml` 默认启用 `arch = 'hybrid_transformer'`（`conv_channels = 256, num_blocks = 8, num_tf_layers = 4, num_heads = 8`）。由于每个 `.pth` 内部自带训练时的 `config`，`one_vs_three.py` 与 `TrainPlayer` 支持**不同架构的权重直接 1v3 同台对战**（例如用 `hybrid_transformer` 作为 Challenger 对抗 `resnet` Baseline）。

## 3. 准备牌谱数据（天凤 -> MJAI `.json.gz`）

仓库已内置 [scripts/download_tenhou_mjai.py](../scripts/download_tenhou_mjai.py)，可直接拉取天凤凤凰桌（四鳳南喰赤）牌谱、转成 MJAI `.json.gz`、通过 `libriichi` 逐局校验，并自动按 95% / 5% 分到 `mortal\work\dataset\train\` 和 `mortal\work\dataset\val\`：

```powershell
# 先下 50 场测试闭环，同时导出八段+ 且 R>=2100 的高水平避四玩家名单
python .\scripts\download_tenhou_mjai.py --out-dir .\mortal\work\dataset --export-players .\mortal\work\elite_players.txt --limit 50

# 拉取近 7 日全部四凤南喰赤牌谱（支持断点续传；想只模仿九段+顶流可加 --min-dan 18 --min-rate 2150）
python .\scripts\download_tenhou_mjai.py --out-dir .\mortal\work\dataset --export-players .\mortal\work\elite_players.txt --limit 0
```

如需大批量训练（10 万+ 场），可前往 [天凤過去ログ](https://tenhou.net/sc/raw/) 下载历年索引包解压到某目录（如 `D:\tenhou_2025`），再用 `--index-dir` 批量拉取转换：

```powershell
python .\scripts\download_tenhou_mjai.py --index-dir D:\tenhou_2025 --out-dir .\mortal\work\dataset --limit 20000
```

## 4. 三阶段训练流程

以下所有命令都在 `mortal\` 目录执行，先设置配置与 CPU 线程（12600KF 为 10 核 16 线程，给系统留余量建议设 `RAYON_NUM_THREADS=12`）：

```powershell
cd mortal
$env:MORTAL_CFG = "config.win_3060ti_16g.toml"
$env:RAYON_NUM_THREADS = "12"
```

### 阶段一：训练 GRP（全局奖励预测器）

```powershell
python train_grp.py
```

观察 TensorBoard（另开窗口运行 `tensorboard --logdir work/tb`），当验证集 `val_loss` 趋稳后按 `Ctrl+C` 停止（会自动落盘 `work\grp.pth`）。

### 阶段二：离线预训练（BC / AWR 冷启动）

确保 `config.win_3060ti_16g.toml` 中 `online = false`：
- 若先做纯行为克隆（BC）冷启动，把 `awr_beta = 0.0`；
- 直接做 AWR（Advantage Weighted Regression），保持 `awr_beta = 1.0`、`awr_clip = 20.0`。

```powershell
python train_offline_phase1.py
```

跑完后把离线模型复制一份作为在线自博弈基线：

```powershell
Copy-Item .\work\mortal.pth .\work\baseline.pth
```

### 阶段三：在线自博弈强化学习（Dual-Clip PPO）

修改 `config.win_3060ti_16g.toml`：
1. 将 `[control]` 下 `online = true`；
2. 若想定期自动跑 1v3 评测，把 `test_every` 改为 `4000`（`save_every` 的整数倍）。

然后分别开 **3 个 PowerShell 窗口**（每个窗口都进入 `mortal\` 并设置 `$env:MORTAL_CFG = "config.win_3060ti_16g.toml"` 和 `$env:RAYON_NUM_THREADS = "12"`）：

```powershell
# 窗口 1：参数与回放缓冲服务
python server.py

# 窗口 2：在线 PPO 训练器
python train_online.py

# 窗口 3：1v3 自博弈采样 Worker
python client.py
```

## 5. 1v3 复式评测与 MJAI 推理

- **1v3 同种子复式评测（对比新旧权重）：**

```powershell
python one_vs_three.py
```

- **MJAI 协议推理（接入 `mjai-reviewer` 或 RiichiLab）：**

```powershell
python mortal.py 0
```

## 6. 3060 Ti (8GB) + 16GB 内存防爆内存要点

1. **不要把 `num_workers` 调大：** Windows 下 DataLoader 多进程会复制整个进程内存；保持 `num_workers = 0`，底层 Rust `GameplayLoader` 已经通过 `rayon` 多线程解析牌谱。
2. **控制 `file_batch_size`：** 1 个四家半庄的 v4 特征缓冲约占 80 MB 内存；`file_batch_size = 6` 可把缓冲稳控在 0.5 GB 左右。
3. **保持 `force_sequential = true`：** 单卡单机下先采样再训练，避免 `client.py` 推理与 `train_online.py` 反向传播同时把显存与内存顶满。
4. **不要开 `enable_compile = true`：** Windows 环境下 PyTorch Triton 编译支持不完善，保持 `false` 即可。
