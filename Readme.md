# RL Sekiro

让 AI 在《只狼：影逝二度》里实战苇名弦一郎。你可以用 PPO 或 DQN 从零训练，也可以先录下自己的操作，用行为克隆（BC）教 AI 模仿，再进游戏微调。下面用四帧内存观测起步，无需下载视觉模型。

## 实战结果

2026-12-02，五个四帧内存模型各打了 10 场。每场不限时，记录到玩家首次自动补血、死亡或打完第一阶段。**这 50 场中，纯 BC 每场都打掉了 Boss 血量，BC 后用 PPO 微调的模型坚持时间最长；没有模型打完第一阶段。**

| 模型 | 打掉 Boss 血量的场次 | 单场削血中位数¹ | 战斗时长中位数 | 最长录像 | 权重 |
| --- | ---: | ---: | ---: | ---: | --- |
| PPO | 8/10 | 6.9% | 6.0 秒 | [11.47 秒](evaluation_20261202/ppo.mp4) | [下载](evaluation_20261202/ppo.pth) |
| DQN | 4/10 | 0% | 13.7 秒 | [32.30 秒](evaluation_20261202/dqn.mp4) | [下载](evaluation_20261202/dqn.pth) |
| BC | 10/10 | 3.4% | 16.9 秒 | [43.97 秒](evaluation_20261202/bc.mp4) | [下载](evaluation_20261202/bc.pth) |
| BC → PPO | 7/10 | 5.2% | 22.8 秒 | [57.33 秒](evaluation_20261202/bc_ppo.mp4) | [下载](evaluation_20261202/bc_ppo.pth) |
| BC → DQN | 0/10 | 0% | 19.2 秒 | [35.17 秒](evaluation_20261202/bc_dqn.mp4) | [下载](evaluation_20261202/bc_dqn.pth) |

¹ 单场累计伤害除以 Boss 最大血量。另一次离线 BC 实验用两份手打示范训练，留出最后一轮验证，动作预测准确率为 **74.2%**。

## 安装

### 1. 安装游戏，设置窗口和按键

在 Windows 上安装《只狼：影逝二度》，启动游戏后完成以下设置：

- **画面**：显示模式选 **窗口模式**，分辨率选 **1024 × 576**。自动从鬼佛返回弦一郎的脚本会检查这个尺寸。
- **键盘**：给「锁定目标」增加 `Y`，给「攻击」增加 `J`，给「防御」增加 `M`。可以保留原有鼠标绑定。
- **移动**：确认移动为 `W/A/S/D`，闪避为左 `Shift`，跳跃为 `Space`。保存设置，退出游戏再安装 Mod。

### 2. 安装 Mod

从 Katalash 的发布页下载 [Sekiro Mod Engine 0.1.16](https://www.nexusmods.com/sekiro/mods/6?tab=files)。本项目使用的 `mods.zip` 来自 alpha-sekiro 项目说明中的[配套 Mod 下载入口](https://www.jianguoyun.com/p/DX_Eu1AQ76KXCRjzocgEIAA)。

1. 打开游戏安装目录，找到 `sekiro.exe`。Steam 用户可从游戏的「管理 → 浏览本地文件」进入。
2. 解压 Mod Engine，把里面的 `dinput8.dll` 和 `modengine.ini` 放在 `sekiro.exe` 旁边。
3. 解压 `mods.zip`，把整个 `mods` 文件夹放在同一目录。检查能直接看到 `mods/chr/`、`mods/param/` 和 `mods/parts/`。
4. 打开 `modengine.ini`，确认 `useModOverrideDirectory=1` 和 `modOverrideDirectory="\mods"`，然后重新启动游戏。

### 3. 安装并设置风灵月影修改器

从 [FLiNG 作者发布页](https://flingtrainer.com/trainer/sekiro-shadows-die-twice-trainer/) 下载 24 项版修改器，解压并启动，确认已连接游戏。开启修改器热键，打开 **回生无冷却** 和 **无限回生**，两项在采集、训练和评估期间都保持开启。

| 准备做什么 | 无敌（小键盘 `2`） | 隐身（小键盘 `.`） |
| --- | --- | --- |
| 让 AI 训练或评估 | **开启** | **开启** |
| 手打采集 BC 示范 | 关闭 | 关闭 |

每次启动 AI 训练或评估前，都在修改器界面确认**无敌和隐身已经开启**。脚本会在首次重置完成后自动关闭这两项，让 AI 开始实战。

### 4. 安装 Python 环境

安装 Conda 和支持 CUDA 12.6 的 NVIDIA 驱动。在项目根目录打开支持 Conda 的 PowerShell，执行：

```powershell
conda create -n sekiro_rl python=3.12.11 -y
conda activate sekiro_rl
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install numpy==2.2.6 opencv-python==4.12.0.88 pywin32==311 tensorboard==2.20.0 ultralytics==8.3.253
```

需要录视频时，另装 FFmpeg 并把它的 `bin` 目录加入 PATH。重新打开终端，运行 `ffmpeg -version` 确认可用，再执行 `conda activate sekiro_rl`。

## 开始使用

载入能进入苇名弦一郎战斗的存档，关闭游戏菜单。采集或运行 AI 时保持游戏窗口在前台。

**直接运行现成模型。** 完成上面的游戏和修改器设置后，运行以下命令，按终端提示开始。只看一场可将命令末尾改为 `--models bc_ppo --rounds 1`。

```powershell
python tools/evaluate_memory_models.py --no-time-limit --models ppo dqn bc bc_ppo bc_dqn --rounds 10
```

**1. 录手打示范。** 锁定弦一郎，关闭隐身和无敌。下面两个命令选一个，按 F7 开始或另起一轮，F8 停止。至少录两轮有效示范，最后一轮用作验证。

```powershell
# 只保存 BC 数据
python tools/record_memory_demonstrations.py --output logs/demonstrations/my_demo.jsonl

# 保存相同的 BC 数据，额外生成同名 MP4
python tools/record_memory_demonstrations_video.py --output logs/demonstrations/my_demo.jsonl
```

**2. 训练 BC。** 使用上一步的 JSONL，训练结束时终端会打印检查点路径。

```powershell
python tools/train_memory_imitation.py logs/demonstrations/my_demo.jsonl --history-frames 4
```

**3. 进游戏评估或继续训练。** 每次启动评估或强化学习前，先开启修改器的隐身和无敌。脚本会在重置完成后关闭保护。将下面的路径替换成上一步打印的检查点路径。

```powershell
$model = "你的检查点路径.pth"

# 观看模型实战
python src/algorithm/ppo/testing.py --observation-mode memory --history-frames 4 --model "$model"

# 从 BC 检查点开始 PPO 微调
python src/algorithm/ppo/training.py --observation-mode memory --history-frames 4 --model "$model"
```

要从零训练，直接运行最后一条命令并去掉 `--model "$model"`。按 F8 停止。模型和运行日志保存在 `logs/`。

参考项目：[DQN_play_sekiro](https://github.com/analoganddigital/DQN_play_sekiro)、[alpha-sekiro](https://github.com/ChenWendi2001/alpha-sekiro)、[SekiroTool](https://github.com/borgCode/SekiroTool)。
