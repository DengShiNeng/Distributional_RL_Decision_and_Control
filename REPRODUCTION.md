# 无人艇分布强化学习复现说明

本文给后续执行用。目标是用仓库里现成的 TorchScript 权重跑通一次 VRX 仿真，不重新训练。

仓库路径：`/home/cheng/dsn/Distributional_RL_Decision_and_Control`。

## 这台机器已经具备

- Ubuntu 22.04.5，`/usr/bin/python3` 是 3.10.12（ROS Humble 用这个）。
- ROS 2 Humble desktop：`/opt/ros/humble`。
- Gazebo Garden（`gz-sim7`，`gz sim --versions` 里的 7.9.0）和 Gazebo Harmonic（8.11.0）同时安装。跑本项目必须 `export GZ_VERSION=garden`，否则 `gz` 会落到 Harmonic。
- `libeigen3-dev` 3.4.0、`libsdformat13` 13.9.0、`colcon`、`ros-humble-desktop` 已装。
- 仓库里已有 TorchScript：`pretrained_models/traced_AC_IQN_model.pt` 等六个 `.pt`。

## 还缺

- `python3-sdformat13`、`ros-humble-xacro`、`ros-humble-ros-gzgarden`（当前三个都没装；`ros-gz-bridge` / `ros-gz-sim` 也没有）。
- LibTorch 2.2.1 CPU，cxx11 ABI。
- Python 3.10 的 conda 环境 `dist_rl_asv`（distributional RL for autonomous surface vehicles）。现在 shell 默认 `(base)` 是 Python 3.13.5，不能拿来 `import rclpy`。仿真和以后训练共用这一个环境。

## 版本

系统包（Jammy / Humble / Garden，与作者 README 一致）：

- `python3-sdformat13`
- `ros-humble-xacro`
- `ros-humble-ros-gzgarden`（会带上 Garden 对应的 `ros_gz_sim`、`ros_gz_bridge`、`ros_gz_interfaces`）
- 已有则不重装：`libeigen3-dev`、`ros-humble-desktop`

LibTorch（C++ 推理，和 conda 里的 torch 分开）：

- 文件：`libtorch-cxx11-abi-shared-with-deps-2.2.1+cpu.zip`
- 地址：`https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.2.1%2Bcpu.zip`
- 解压到 `/home/cheng/libtorch`，库目录是 `/home/cheng/libtorch/lib`
- 必须用 cxx11 ABI。Ubuntu 22.04 和 Humble 是 `_GLIBCXX_USE_CXX11_ABI=1`，用 pre-cxx11 包会在链接 `action_planner` 时失败。
- Gazebo 里的 `action_planner` 只做推理，作者按 CPU LibTorch 接；预训练 `.pt` 也由这个库加载。不要改成 CUDA 版 LibTorch。

conda 环境 `dist_rl_asv`，Python 3.10，与 Humble 的 `rclpy` 扩展一致。仿真和训练共用这一个环境。

这台机器是 NVIDIA GeForce RTX 4060 Laptop，显存 8188 MiB，驱动 580.178.04。系统 CUDA toolkit 是 13.0.3。PyTorch 2.2.1 没有 CUDA 13 的官方轮子，不能按 `/usr/local/cuda-13` 的 `nvcc` 去编。驱动足够新，安装官方打包了 CUDA 12.1 运行库的轮子即可。

- `numpy==1.26.4`
- `scipy==1.11.4`
- `matplotlib==3.8.4`
- `gym==0.26.2`（代码是 `import gym` 和 `gym.Env`，不要装 `gymnasium`。不要用 `gym==0.21` 配 numpy 1.26，旧 gym 会踩 `np.bool`）
- `torch==2.2.1`，CUDA 12.1 轮子：`pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121`
- 在 `train_RL_agents/` 里 `pip install -e marinenav_env`

仿真推理由 C++ 的 CPU LibTorch 加载 `.pt`。conda 里的 GPU 版 torch 给训练和 `save_model_to_torch_script.py` 用。

创建环境：

```bash
conda create -n dist_rl_asv python=3.10 -y
conda activate dist_rl_asv
pip install numpy==1.26.4 scipy==1.11.4 matplotlib==3.8.4 gym==0.26.2
pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121
cd /home/cheng/dsn/Distributional_RL_Decision_and_Control/train_RL_agents
pip install -e marinenav_env
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

核对输出应包含 `2.2.1+cu121`、`True` 和 RTX 4060。

## 执行顺序

1. 安装三个 apt 包。不要升级或卸载已有的 Gazebo Harmonic。

```bash
sudo apt install python3-sdformat13 ros-humble-ros-gzgarden ros-humble-xacro
```

2. 下载并解压 LibTorch 到 `/home/cheng/libtorch`。把 `LD_LIBRARY_PATH` 加上 `/home/cheng/libtorch/lib`（写入 `~/.bashrc` 前先看是否已有这一行），然后 `sudo ldconfig`。

```bash
cd /home/cheng
wget https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.2.1%2Bcpu.zip
unzip libtorch-cxx11-abi-shared-with-deps-2.2.1+cpu.zip
```

解压后目录应是 `/home/cheng/libtorch`。在 `~/.bashrc` 中追加（仅当还没有这一行时）：

```bash
export LD_LIBRARY_PATH=/home/cheng/libtorch/lib:$LD_LIBRARY_PATH
export GZ_VERSION=garden
```

然后执行 `sudo ldconfig`。

3. 把 `vrx-2.3.2/action_planner/CMakeLists.txt` 第 5 行的 `/home/rfal/libtorch` 改成 `/home/cheng/libtorch`。先改仓库里的这份，再拷进工作空间。

4. 建工作空间（`vrx_ws/` 已被 `.gitignore` 忽略）：

```bash
cd /home/cheng/dsn/Distributional_RL_Decision_and_Control
mkdir -p vrx_ws/src
cp -a vrx-2.3.2/. vrx_ws/src/
conda deactivate
export GZ_VERSION=garden
source /opt/ros/humble/setup.bash
cd vrx_ws
colcon build --merge-install
cp src/run_vrx_experiments.py .
```

`colcon` 用系统 Python 3.10。编译时不要处于 conda `(base)`（3.13）。若 shell 启动时自动进入 `(base)`，先反复 `conda deactivate`，直到提示符里没有 conda 环境。

5. 改 `vrx_ws/run_vrx_experiments.py` 里的占位符（约 347–394 行），跑一次自定义场景：

- `method = "RL"`
- `agent_type = "AC-IQN"`（连字符，与 `action_planner_node.cpp` 里的判断一致）
- `model_path` 指向仓库里的 `pretrained_models/traced_AC_IQN_model.pt` 的绝对路径：`/home/cheng/dsn/Distributional_RL_Decision_and_Control/pretrained_models/traced_AC_IQN_model.pt`
- `exp_result_file_dir` 设为 `/home/cheng/dsn/Distributional_RL_Decision_and_Control/vrx_experiment_results`
- `run_with_exp_config = True`
- `exp_config_file` 在下一步生成配置后再填

6. 生成一集配置。改 `train_RL_agents/scripts/vrx_exp_config_example.py` 的 `save_dir` 到 `/home/cheng/dsn/Distributional_RL_Decision_and_Control/vrx_experiment_results`，在已激活的 `dist_rl_asv` 里、于 `train_RL_agents/scripts` 下运行它，得到 `vrx_exp_config.json`。把 `run_vrx_experiments.py` 的 `exp_config_file` 指到这个文件。

```bash
conda activate dist_rl_asv
cd /home/cheng/dsn/Distributional_RL_Decision_and_Control/train_RL_agents/scripts
python vrx_exp_config_example.py
```

7. 跑实验。工作目录必须是 `vrx_ws`，因为脚本用相对路径 `install/share/vrx_gz/worlds`。顺序固定为：

```bash
cd /home/cheng/dsn/Distributional_RL_Decision_and_Control/vrx_ws
conda activate dist_rl_asv
export GZ_VERSION=garden
export LD_LIBRARY_PATH=/home/cheng/libtorch/lib:$LD_LIBRARY_PATH
source /opt/ros/humble/setup.bash
source install/setup.bash
python run_vrx_experiments.py
```

先 `conda activate`，再 `source` ROS。反过来的话 conda 会清掉 `PYTHONPATH`，`rclpy` 找不到。需要图形界面；没有显示器时再改成 Gazebo server 模式，不要在第一次就改。

8. 成功标准：Gazebo 里出现 Sydney regatta 世界和 WAM-V，进程正常结束，结果目录里有轨迹或实验记录。失败时先看三件事：`GZ_VERSION` 是不是 garden、`libtorch` 是不是 cxx11 2.2.1、当前 Python 是不是 3.10。

## 训练（本次不做）

若以后要训，配置在 `train_RL_agents/config/ac_iqn.json`，把 `save_dir` 从 `/home/rfal/...` 改到本机目录，在 `train_RL_agents/` 下执行：

```bash
conda activate dist_rl_asv
cd /home/cheng/dsn/Distributional_RL_Decision_and_Control/train_RL_agents
python train_RL_agents.py -C config/ac_iqn.json -D cuda
```

默认 600 万步。网络很小（导出的 AC-IQN 约 412 KB，默认 `BATCH_SIZE=64`），8GB 显存够用。训练用 `-D cuda`，不要用 `-D cpu`。
