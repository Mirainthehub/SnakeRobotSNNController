# 改进的ERL-SNN蛇形机器人控制框架

本项目对原有的ERL-SNN蛇形机器人控制框架进行了改进，引入了适应度比例选择机制和自适应突变/交叉率，以提高训练效率和控制性能。

## 主要改进点

### 1. 适应度比例选择（轮盘赌选择）

替换了原有的锦标赛选择方法，使用基于个体适应度比例的选择机制。这种方法确保：
- 适应度高的个体有更大概率被选中
- 适应度低的个体仍有一定几率被选中，保持多样性
- 选择压力与适应度分布更加匹配

### 2. 自适应突变率和交叉率

引入了根据种群多样性和训练性能动态调整突变率和交叉率的机制：
- 当种群多样性低或性能停滞时，增加突变率以促进探索
- 当种群多样性高且性能良好时，降低突变率以加强开发
- 当种群多样性高时，增加交叉率以促进有效的基因组合
- 自动在探索和开发之间取得平衡，避免过早收敛或收敛不足

### 3. 改进的高斯突变

- 根据当前权重分布的标准差自适应调整突变幅度
- 相比固定幅度的突变，更适合当前权重分布的尺度

### 4. 完善的数据收集和可视化

- 记录种群多样性、突变率和交叉率随时间的变化
- 提供详细的训练和测试性能分析工具
- 对比标准ERL和改进版ERL的性能差异

## 新增文件

- `improved_erl_framework.py`: 改进的ERL框架核心实现
- `improved_erl_training.py`: 使用改进ERL框架的训练脚本
- `improved_erl_controller.py`: 使用训练好的改进ERL模型控制蛇形机器人
- `compare_improved_erl.py`: 比较标准ERL与改进版ERL的性能分析脚本
- `IMPROVED_ERL_README.md`: 本文档，提供改进说明和使用指南

## 使用方法

### 1. 训练改进版ERL模型

```bash
python improved_erl_training.py --population-size 10 --generations 30 --network-type arm
```

可选参数:
- `--population-size`: 种群大小 (默认: 10)
- `--generations`: 训练代数 (默认: 30)
- `--mutation-rate`: 初始突变率 (默认: 0.05)
- `--crossover-rate`: 初始交叉率 (默认: 0.7)
- `--network-type`: 网络类型，可选 'arm' 或 'mrm' (默认: 'arm')
- `--rl-updates`: 每代强化学习更新次数 (默认: 3)
- `--no-adaptive`: 禁用自适应参数 (默认启用自适应)
- `--output-dir`: 输出目录 (默认: ./data)
- `--checkpoint-interval`: 保存检查点的间隔代数 (默认: 10)
- `--save-prefix`: 保存文件的前缀 (默认: improved_erl)

### 2. 使用训练好的模型控制蛇形机器人

```bash
python improved_erl_controller.py --model ./data/improved_erl_final_weights.h5 --save-performance
```

可选参数:
- `--model`: 模型权重文件路径 (默认: ./data/improved_erl_final_weights.h5)
- `--network-type`: 网络类型，可选 'arm' 或 'mrm' (默认: 'arm')
- `--max-steps`: 最大模拟步数 (默认: 50000)
- `--save-performance`: 保存性能数据 (默认不保存)
- `--output-dir`: 输出目录 (默认: ./data)
- `--verbose`: 打印详细信息 (默认不打印)

### 3. 比较标准ERL与改进版ERL的性能

```bash
python compare_improved_erl.py --all
```

可选参数:
- `--training`: 比较训练性能
- `--performance`: 比较测试性能
- `--weights`: 比较权重分布
- `--all`: 进行所有比较 (默认)
- `--standard-training`: 标准ERL训练历史文件路径 (默认: ./data/erl_training_history.h5)
- `--improved-training`: 改进版ERL训练历史文件路径 (默认: ./data/improved_erl_training_history.h5)
- `--standard-performance`: 标准ERL性能数据文件路径 (默认: ./data/erl_performance_data.h5)
- `--improved-performance`: 改进版ERL性能数据文件路径 (默认: ./data/improved_erl_performance_data.h5)
- `--standard-weights`: 标准ERL权重文件路径 (默认: ./data/erl_final_weights.h5)
- `--improved-weights`: 改进版ERL权重文件路径 (默认: ./data/improved_erl_final_weights.h5)
- `--output-dir`: 输出目录 (默认: ./data)
- `--prefix`: 输出文件前缀 (默认: comparison)

## 运行完整流程示例

以下是运行完整训练、测试和比较流程的示例：

```bash
# 1. 先运行标准ERL训练
python erl_training.py

# 2. 运行改进版ERL训练
python improved_erl_training.py --generations 30 --population-size 10

# 3. 使用标准ERL模型控制机器人并保存性能数据
python erl_controller.py --model ./data/erl_final_weights.h5 --save-performance

# 4. 使用改进版ERL模型控制机器人并保存性能数据
python improved_erl_controller.py --save-performance

# 5. 比较两种方法的性能
python compare_improved_erl.py
```

## 预期改进效果

1. **训练效率提升**：
   - 更快的收敛速度
   - 更高的最终适应度值
   - 更稳定的训练过程

2. **控制性能提升**：
   - 更高的平均奖励
   - 更高的任务完成率
   - 更少的碰撞失败

3. **资源利用率提升**：
   - 相同训练代数下获得更好的性能
   - 通过自适应参数减少手动调参的需要

## 未来改进方向

1. 实现更多选择方法（如排名选择、年龄分层选择等）
2. 引入更复杂的交叉操作，如模式保持交叉
3. 结合多目标优化，同时考虑奖励、能耗等多个目标
4. 实现分布式训练以加速收敛
5. 自适应网络拓扑，同时优化网络结构 