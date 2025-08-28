# SnakeRobotSNNController
This repository contains code for the dissertation work by Miranda Zhang.

* src/R-STDPSnake       - contains PyDev project 
* resources             - contains V-REP scenarios, OpenSCAD defintions, .obj meshes and textures
* bachelor-thesis-latex - contains thesis in latex, based on template by fwalch

# Abstract 

In the past decades there was a great advancement in the development of second generation of Artificial Neural Networks (ANN) which, coupled with ever-growing hardware performance, moved them from research phase to mainstream use. However, a major obstacle on the way of further expansion of ANN applications is their significant power consumption. This is due to high numbers of neurons, which means high amount of computation, needed for problem solving in such areas as autonomous robots, vehicles and mobile devices. And autonomous devices have a limited energy resource. 
A possible solution to the power draw could be ANNs of third generation called Spiking Neural Networks. They much more closely imitate biological neurons, but therefore differ significantly from conventional ANNs. Instead of processing information continuously they do so in discrete spikes imitating biological synaptic connections between neurons, which enables incorporation of spatial-temporal information. One one hand it makes them more efficient, but on the other hand it makes it difficult to apply learning algorithms developed for 2nd generation ANNs. This is the problem which current ongoing research is trying to solve. 

# Getting Started

Prerequisites:

* Latest Archlinux (on 15.01.2019) or Ubuntu 18.04 LTS
* Python 3
* NEST 2.16 (PyNEST Python module is provided by NEST, not PyPI)
* ROS Melodic Morenia (Python packages like `rospy`, `std_msgs`, `geometry_msgs` come from ROS)
* V-REP 3.5.0 (now CoppeliaSim) 

## Setup

Python dependencies that can be installed via pip are listed in `requirements.txt`. ROS and NEST must be installed via their official installers (not pip).

Quick start (recommended):

```
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install --upgrade pip
pip install -r requirements.txt
```

Then ensure:
- NEST 2.16 is installed and `python -c "import nest"` works in the same environment.
- ROS Melodic is installed and sourced (e.g., `source /opt/ros/melodic/setup.bash`) so `rospy` and message packages are importable.

# Set Up

Network parameters can be set in parameters.py. Synapses parameters were directly set in networkARMSTDP.py/networkMRMSTDP.py because a volume transmitter was required. Simulation step count is hardcoded in training.py and controller.py and can be changed there. 

# Training

1) Start V-REP and load snakeTraining.ttt scenario
2) Start simulation
3) Start training.py

Once the training sequence is completed, V-REP simulation will be stopped and training.py will terminate. The trained weights will be written to data/rstdp_testing_data.h5, the training performance data will be written to data/rstdp_training_data.hg

# Testing

1) Start V-REP and load snakeTest.ttt scenario
2) Start simulation
3) Start controller.py

The controller reads weights from data/rstdp_testing_data.h5 and stores performance data to data/rstdp_performance_data.h5

# Using different RSTDP learning rules

To use different RSTDP learning rules, change between arm.SpikingNeuralNetwork() and mrm.SpikingNeuralNetwork() in controller.py or/and training.py

# Using different reward functions

To use different reward functions, change between self.getAreaBasedReward() and self.getApproxCenterDistanceReward() on line 213 of environment.py

## 中文说明（Chinese Translation）

### 项目简介

本仓库包含 Miranda Zhang 的论文项目代码。

- `src/R-STDPSnake`：PyDev 项目源码
- `resources`：V-REP/CoppeliaSim 场景、OpenSCAD 定义、.obj 网格与纹理
- `bachelor-thesis-latex`：论文 LaTeX 源（基于 fwalch 的模板）（如目录存在）

### 摘要

过去几十年，第二代人工神经网络（ANN）在算法与硬件推动下快速发展并进入主流应用。但其在机器人、车载和移动设备等需要大量计算的场景中耗能较高，而这些自主设备通常受限于电量。第三代的脉冲神经网络（SNN）更接近生物神经元，以离散脉冲传递时空信息，具备潜在能效优势。然而，SNN 与传统 ANN 差异较大，使得直接套用第二代 ANN 的学习算法变得困难。这正是当前研究试图解决的问题。本项目对用于蛇形机器人自主运动的多种 SNN 强化学习方法进行实现与比较。

### 入门

先决条件：

- Arch Linux（以 2019-01-15 为例）或 Ubuntu 18.04 LTS
- Python 3
- NEST 2.16（PyNEST Python 模块由 NEST 提供，不在 PyPI）
- ROS Melodic Morenia（如 `rospy`、`std_msgs`、`geometry_msgs` 等 Python 包来自 ROS 安装）
- V-REP 3.5.0（现称 CoppeliaSim）

### 安装与设置

可通过 pip 安装的 Python 依赖列在 `requirements.txt`。ROS 与 NEST 需通过官方安装方式完成（非 pip）。

快速开始（推荐）：

```
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

然后确认：
- 已安装 NEST 2.16，且在同一环境下 `python -c "import nest"` 可以正常执行。
- 已安装并正确 source ROS Melodic（例如 `source /opt/ros/melodic/setup.bash`），以便 `rospy` 及消息包可被导入。

### 环境与参数设置

- 网络参数在 `parameters.py` 中调整。
- 由于体积传输器（volume transmitter）的需求，部分突触参数直接在 `networkARMSTDP.py` / `networkMRMSTDP.py` 中设置。
- 仿真步数在 `training.py` 与 `controller.py` 中硬编码，可在对应文件中修改。

### 训练流程

1. 启动 V-REP/CoppeliaSim，加载 `snakeTraining.ttt` 场景。
2. 开始仿真。
3. 运行 `training.py`。

训练完成后，仿真会自动停止，`training.py` 退出。训练得到的权重写入 `data/rstdp_testing_data.h5`，训练性能数据写入 `data/rstdp_training_data.hg`。

### 测试流程

1. 启动 V-REP/CoppeliaSim，加载 `snakeTest.ttt` 场景。
2. 开始仿真。
3. 运行 `controller.py`。

控制器从 `data/rstdp_testing_data.h5` 读取权重，并将性能数据写入 `data/rstdp_performance_data.h5`。

### 切换 RSTDP 学习规则

在 `controller.py` 或/和 `training.py` 中，切换 `arm.SpikingNeuralNetwork()` 与 `mrm.SpikingNeuralNetwork()` 以使用不同的 RSTDP 学习规则。

### 切换奖励函数

在 `environment.py` 第 213 行，切换 `self.getAreaBasedReward()` 与 `self.getApproxCenterDistanceReward()` 以使用不同的奖励函数。
