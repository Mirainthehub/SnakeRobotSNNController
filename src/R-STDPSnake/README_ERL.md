# ERL-SNN蛇形机器人控制框架

这个框架将进化强化学习(Evolutionary Reinforcement Learning, ERL)与脉冲神经网络(Spiking Neural Networks, SNN)相结合，用于控制蛇形机器人的自主运动。本框架基于原始的R-STDP控制器，但通过引入进化算法和种群训练机制，提高了系统的学习效率和性能表现。

## 主要特点

- **种群训练**：维护多个SNN控制器，通过进化算法共同优化
- **选择机制**：使用锦标赛选择法选择优秀个体进行繁殖
- **交叉和变异**：通过权重交叉和随机变异生成新一代种群
- **精英保留**：保留每代中表现最优的个体
- **强化学习更新**：对精英个体额外进行RL更新，加速学习过程
- **经验回放**：存储和重用过去的经验样本
- **性能分析**：提供详细的性能分析和可视化工具

## 框架结构

- `erl_framework.py`：ERL框架的核心实现
- `erl_training.py`：使用ERL框架进行训练的脚本
- `erl_controller.py`：使用训练好的ERL模型控制蛇形机器人
- `compare_methods.py`：比较ERL和原始R-STDP方法的性能

## 环境要求

与原始项目相同：

- Python 3
- NEST 2.16
- ROS Melodic Morenia
- V-REP 3.5.0/CoppeliaSim

## 使用方法

### 1. 训练

首先，确保V-REP/CoppeliaSim环境已设置好，并加载蛇形机器人场景：

1. 启动V-REP并加载snakeTraining.ttt场景
2. 开始模拟
3. 运行训练脚本：

```bash
python erl_training.py
```

训练参数可在脚本中修改，包括：
- 种群规模
- 突变率和交叉率
- 网络类型（ARM或MRM）
- 训练代数和每代RL更新次数

### 2. 测试

训练完成后，可以测试训练好的模型：

1. 启动V-REP并加载snakeTest.ttt场景
2. 开始模拟
3. 运行控制器脚本：

```bash
python erl_controller.py --model ./data/erl_final_weights.h5 --network-type arm --save-performance
```

参数说明：
- `--model`：指定权重文件路径
- `--network-type`：网络类型，可选arm或mrm
- `--max-steps`：最大运行步数
- `--save-performance`：保存性能数据

### 3. 性能分析

完成训练和测试后，可以比较ERL和原始R-STDP方法的性能：

```bash
python compare_methods.py
```

此脚本将生成：
- 奖励比较图表
- 权重分布对比
- 性能指标统计

## 参数调优

对于最佳性能，可以调整以下参数：

1. 种群参数：
   - `population_size`：种群大小（推荐10-20）
   - `mutation_rate`：突变率（推荐0.05-0.2）
   - `crossover_rate`：交叉率（推荐0.5-0.8）

2. 训练参数：
   - `generations`：进化代数
   - `rl_updates_per_gen`：每代RL更新次数
   - `episodes_per_eval`：评估情节数

3. 网络参数：
   - 网络类型：选择ARM（加性R-STDP）或MRM（乘性R-STDP）
   - 奖励函数：在environment.py中选择不同的奖励函数

## 扩展

该框架可以通过以下方式进行扩展：

1. 实现更复杂的网络架构
2. 添加更多进化操作符
3. 集成其他RL算法如DQN或PPO
4. 实现自适应变异率或交叉率

## 引用

如果您在研究中使用了本框架，请引用原始项目和本扩展：

```
原始项目：
Kochikiyan, D. (2019). Comparison of Spiking Neural Network Reinforcement Learning Methods for Autonomous Locomotion of Snake-Like Robot. Bachelor Thesis, Technical University of Munich.

ERL扩展：
[待添加] 