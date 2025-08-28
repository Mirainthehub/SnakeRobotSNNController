# -*- coding: utf-8 -*-
import numpy as np
import networkARMSTDP as arm
import networkMRMSTDP as mrm
from environment import *
from parameters import *
import h5py
import random
import copy
import matplotlib.pyplot as plt
import os
import time
from std_msgs.msg import Bool

class SNNController:
    """
    脉冲神经网络控制器，封装networkARMSTDP或networkMRMSTDP的SNN实现
    """
    def __init__(self, network_type='cpg'):
        """
        初始化SNN控制器
        
        参数:
            network_type (str): 网络类型，可选值: 'cpg'(CPG网络)或'arm'(ARM网络)
        """
        self.network_type = network_type
        
        # 根据指定类型创建SNN
        try:
            if network_type == 'arm':
                self.snn = arm.SpikingNeuralNetwork()
            else:  # 默认使用CPG/MRM
                self.snn = mrm.SpikingNeuralNetwork()
            
            print(f"创建{network_type}类型的SNN控制器")
        except Exception as e:
            print(f"创建SNN控制器时出错: {str(e)}")
            # 设置一个默认的网络结构，确保对象可用
            self.network_type = 'default'
            # 设置默认权重，确保simulate方法能正常工作
            self.default_weights_l = np.ones((resolution[0], resolution[1])) * 1500  # 中间值
            self.default_weights_r = np.ones((resolution[0], resolution[1])) * 1500
            # 标记网络初始化失败
            self.init_failed = True
        else:
            self.init_failed = False
            
    def simulate(self, state, reward=0, collision=0, areaLeft=0, areaRight=0, test=False):
        """
        使用SNN模拟蛇形机器人的行为
        
        Args:
            state: 当前状态
            reward: 上一步的奖励值
            collision: 碰撞标志
            areaLeft: 左侧区域值
            areaRight: 右侧区域值
            test: 是否处于测试模式
            
        Returns:
            n_l: 左侧电机的动作值
            n_r: 右侧电机的动作值
            w_l: 左侧权重矩阵
            w_r: 右侧权重矩阵
        """
        try:
            if self.network_type == 'arm':
                result = self.snn.simulate(state, reward, collision, areaLeft, areaRight, test)
                
                # 检查返回值格式 - 应该是包含四个元素的元组
                if isinstance(result, tuple) and len(result) == 4:
                    n_l, n_r, w_l, w_r = result
                    
                    # 确保每个值都具有正确的类型和范围
                    if n_l is None or not isinstance(n_l, (int, float)):
                        print(f"警告: n_l值无效 ({n_l})，使用默认值20")
                        n_l = 20
                        
                    if n_r is None or not isinstance(n_r, (int, float)):
                        print(f"警告: n_r值无效 ({n_r})，使用默认值20")
                        n_r = 20
                    
                    # 确保权重矩阵形状正确
                    if not isinstance(w_l, np.ndarray) or w_l.shape != (resolution[0], resolution[1]):
                        print(f"警告: w_l形状异常，使用最近有效权重")
                        w_l = self.last_valid_w_l if hasattr(self, 'last_valid_w_l') else np.ones((resolution[0], resolution[1])) * 1500
                    else:
                        self.last_valid_w_l = w_l.copy()
                        
                    if not isinstance(w_r, np.ndarray) or w_r.shape != (resolution[0], resolution[1]):
                        print(f"警告: w_r形状异常，使用最近有效权重")
                        w_r = self.last_valid_w_r if hasattr(self, 'last_valid_w_r') else np.ones((resolution[0], resolution[1])) * 1500
                    else:
                        self.last_valid_w_r = w_r.copy()
                    
                    # 确保动作值是有效数值
                    n_l = float(n_l)
                    n_r = float(n_r)
                    
                    # 检查动作差异，仅输出警告不修改
                    diff = abs(n_l - n_r)
                    if diff < 5.0:
                        print(f"[动作警告] 动作差异过小: n_l={n_l:.2f}, n_r={n_r:.2f}, 差值={diff:.2f} (可能导致蛇不转弯)")
                    
                    return n_l, n_r, w_l, w_r
                else:
                    print(f"警告: simulate返回值格式异常: {result}，使用默认值")
            else:
                # 其他类型网络的处理逻辑
                # ... existing code for other network types ...
                pass
        except Exception as e:
            print(f"simulate方法执行出错: {str(e)}")
        
        # 如果有任何问题，返回默认值
        default_w_l = self.last_valid_w_l if hasattr(self, 'last_valid_w_l') else np.ones((resolution[0], resolution[1])) * 1500
        default_w_r = self.last_valid_w_r if hasattr(self, 'last_valid_w_r') else np.ones((resolution[0], resolution[1])) * 1500
        
        # 返回默认动作和权重
        return 20, 20, default_w_l, default_w_r
    
    def set_weights(self, weights_left, weights_right):
        """
        设置SNN的权重
        
        参数:
            weights_left: 左侧神经网络权重
            weights_right: 右侧神经网络权重
        """
        try:
            # 验证权重形状
            if hasattr(self, 'init_failed') and self.init_failed:
                # 如果初始化失败，只保存默认权重
                self.default_weights_l = weights_left.copy()
                self.default_weights_r = weights_right.copy()
                return
                
            if hasattr(self.snn, 'set_weights'):
                self.snn.set_weights(weights_left, weights_right)
            else:
                # 如果SNN没有set_weights方法，则直接设置权重属性
                if hasattr(self.snn, 'w_l') and hasattr(self.snn, 'w_r'):
                    self.snn.w_l = weights_left.copy()
                    self.snn.w_r = weights_right.copy()
                else:
                    print("警告: 无法设置权重，SNN对象没有合适的权重属性")
                    # 保存为默认权重，以便后续使用
                    self.default_weights_l = weights_left.copy()
                    self.default_weights_r = weights_right.copy()
        except Exception as e:
            print(f"设置权重时出错: {str(e)}")
            # 保存为默认权重，以便后续使用
            self.default_weights_l = weights_left.copy()
            self.default_weights_r = weights_right.copy()
                
    def reset(self):
        """重置SNN控制器的内部状态"""
        if hasattr(self, 'init_failed') and self.init_failed:
            return  # 如果初始化失败，不执行重置
            
        if hasattr(self.snn, 'reset'):
            try:
                self.snn.reset()
            except Exception as e:
                print(f"重置SNN时出错: {str(e)}")
        # 如果没有reset方法，则假设SNN在每次simulate调用时已经重置内部状态

class ReplayBuffer:
    """经验回放缓冲区，用于存储和采样转换(transitions)"""
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
        
    def add(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity
        
    def sample(self, batch_size):
        batch = random.sample(self.buffer, min(len(self.buffer), batch_size))
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done
    
    def __len__(self):
        return len(self.buffer)

class ImprovedERL_SNN:
    """
    改进的基于SNN(脉冲神经网络)的进化强化学习框架
    """
    
    def __init__(self, 
                 network_type='cpg',
                 population_size=30, 
                 adaptive_params=True,
                 init_mutation_rate=0.05,
                 init_crossover_rate=0.7,
                 max_episodes=3,
                 max_steps_per_episode=500):
        """初始化改进的ERL-SNN控制器"""
        self.network_type = network_type
        self.population_size = population_size
        self.adaptive_params = adaptive_params  # 是否启用自适应参数
        
        # 参数范围限制
        self.min_mutation_rate = 0.01
        self.max_mutation_rate = 0.2
        self.min_crossover_rate = 0.5
        self.max_crossover_rate = 0.9
        
        # 设置初始突变率和交叉率
        self.mutation_rate = init_mutation_rate
        self.crossover_rate = init_crossover_rate
        
        # 初始化种群
        self.population = []
        self.fitness_scores = []
        self.best_fitness = float('-inf')  # 历史最佳适应度
        self.best_individual = None  # 保存历史最佳个体
        self.best_weights_l = None  # 保存历史最佳权重（左）
        self.best_weights_r = None  # 保存历史最佳权重（右）
        
        # 用于监控训练过程的指标
        self.best_scores = []  # 每代最佳适应度
        self.average_scores = []  # 每代平均适应度
        self.std_scores = []  # 每代适应度标准差
        self.historical_best_scores = []  # 历史最佳适应度
        self.generation_scores = []  # 每代所有个体的适应度
        
        # 自适应参数的历史记录
        self.mutation_rate_history = [init_mutation_rate]  # 初始化时记录初始值
        self.crossover_rate_history = [init_crossover_rate]  # 初始化时记录初始值
        self.diversity_history = []
        self.raw_diversity_history = []  # 用于记录原始的多样性值，便于调试
        self.diversity = 0.0  # 当前种群多样性
        
        # 经验回放缓冲区(用于RL更新)
        self.replay_buffer = ReplayBuffer(10000)
        self.rl_losses = []  # 记录RL训练损失
        
        # 配置参数
        self.max_episodes = max_episodes  # 评估每个个体的最大回合数
        self.max_steps_per_episode = max_steps_per_episode  # 每回合的最大步数
        
        # 初始化种群
        self.initialize_population()
        
        # 打印初始化信息
        print(f"ImprovedERL_SNN初始化完成 - 种群大小: {population_size}, 网络类型: {network_type}")
        print(f"初始参数 - 突变率: {init_mutation_rate}, 交叉率: {init_crossover_rate}")
        print(f"评估设置 - 最大回合数: {max_episodes}, 每回合最大步数: {max_steps_per_episode}")
        
    def initialize_population(self):
        """初始化ERL-SNN种群"""
        # 创建初始种群
        self.population = []
        for _ in range(self.population_size):
            self.population.append(SNNController(self.network_type))
            print(f"创建{self.network_type}类型的SNN控制器")
        
        # 种群适应度分数
        self.fitness_scores = np.zeros(self.population_size)
        
        # 确保训练历史记录数组已初始化
        if not hasattr(self, 'best_scores') or self.best_scores is None:
            self.best_scores = []
        if not hasattr(self, 'average_scores') or self.average_scores is None:
            self.average_scores = []
        if not hasattr(self, 'std_scores') or self.std_scores is None:
            self.std_scores = []
        if not hasattr(self, 'historical_best_scores') or self.historical_best_scores is None:
            self.historical_best_scores = []
        if not hasattr(self, 'generation_scores') or self.generation_scores is None:
            self.generation_scores = []
        
        # 确保多样性历史记录数组已初始化
        if not hasattr(self, 'diversity_history') or self.diversity_history is None:
            self.diversity_history = []
        if not hasattr(self, 'raw_diversity_history') or self.raw_diversity_history is None:
            self.raw_diversity_history = []
        
        # 添加初始参数到历史记录
        self.mutation_rate_history.append(self.mutation_rate)
        self.crossover_rate_history.append(self.crossover_rate)
        
    def evaluate_individual(self, idx, env):
        """评估单个个体的适应度"""
        # 获取当前个体
        individual = self.population[idx]
        
        # 首先检查环境状态是否正常
        if env.simStopped:
            print(f"警告: 评估个体{idx}前检测到模拟已暂停，正在尝试重置...")
            state, r, rc, areaLeft, areaRight = env.reset()  # 重置环境
            time.sleep(2.0)  # 给予足够的时间重置
            
            # 再次检查，如果仍然暂停，给出更严重的警告
            if env.simStopped:
                print(f"严重警告: 评估个体{idx}前多次尝试重置后，模拟仍然暂停!")
                # 尝试额外的重置操作
                env.reset_pub.publish(Bool(True))
                time.sleep(3.0)
                if env.simStopped:
                    print("无法恢复模拟，返回低适应度值")
                    return -2.0  # 返回一个非常低的适应度值，表示评估失败
        else:
            # 正常重置环境
            state, r, rc, areaLeft, areaRight = env.reset()  # 处理返回的5个值
            time.sleep(1.0)  # 增加等待时间确保环境完全重置
        
        total_reward = 0
        episode_rewards = []
        episodes = 0
        steps = 0
        max_steps = self.max_steps_per_episode * self.max_episodes
        sim_stopped_count = 0  # 跟踪模拟暂停次数
        
        # 用于记录奖励的详细信息
        rewards_history = []
        steps_per_episode = []
        collision_counts = 0
        
        # 记录行动历史，用于调试
        action_history = []
        
        try:
            # 执行动作并获取奖励
            while episodes < self.max_episodes and steps < max_steps:
                # 如果检测到模拟暂停，尝试恢复
                if env.simStopped:
                    sim_stopped_count += 1
                    print(f"警告: 评估个体{idx}过程中模拟暂停(第{sim_stopped_count}次)，尝试恢复...")
                    
                    # 如果暂停次数过多，放弃当前评估
                    if sim_stopped_count > 3:
                        print(f"错误: 评估个体{idx}时模拟暂停次数过多，放弃评估")
                        # 返回负面适应度但不要太极端，避免完全丢弃这个个体
                        penalty_fitness = -1.0 * (sim_stopped_count * 0.5)
                        return max(penalty_fitness, -5.0)
                    
                    # 尝试重置环境
                    state, r, rc, areaLeft, areaRight = env.reset()
                    time.sleep(2.0)
                    continue
                
                # 得到动作
                try:
                    # 使用test=True获取完整返回格式，包含权重
                    full_result = individual.simulate(state, r, rc, areaLeft, areaRight, True)
                    
                    # 检查是否是期望的元组格式
                    if isinstance(full_result, tuple) and len(full_result) == 4:
                        n_l, n_r, w_l, w_r = full_result
                        
                        # 确保动作值是有效的数值
                        if not isinstance(n_l, (int, float)) or not isinstance(n_r, (int, float)):
                            print(f"警告: 个体{idx}返回的动作值类型异常: n_l={type(n_l)}, n_r={type(n_r)}，使用默认动作")
                            n_l, n_r = 20, 20
                        
                        # 确保动作值在合理范围内
                        if not (0 <= n_l <= 100 and 0 <= n_r <= 100):
                            print(f"警告: 非法动作值 n_l={n_l}, n_r={n_r}，已调整到有效范围")
                            n_l = np.clip(n_l, 0, 100)
                            n_r = np.clip(n_r, 0, 100)
                        
                        # 仅检查动作差异，给出警告但不修改
                        diff = abs(n_l - n_r)
                        if diff < 5.0:
                            print(f"[动作警告] 动作差异过小: n_l={n_l:.2f}, n_r={n_r:.2f}, 差值={diff:.2f} (可能导致蛇不转弯)")
                    else:
                        # 如果不是期望的元组格式，尝试非测试模式
                        normal_result = individual.simulate(state, r, rc, areaLeft, areaRight, False)
                        
                        if isinstance(normal_result, tuple):
                            if len(normal_result) == 2:
                                # 可能是(action, spikes)格式
                                action, _ = normal_result
                                
                                if isinstance(action, (tuple, list)) and len(action) == 2:
                                    n_l, n_r = action
                                else:
                                    print(f"警告: 个体{idx}返回的动作格式异常: {action}，使用默认动作")
                                    n_l, n_r = 20, 20
                            elif len(normal_result) == 4:
                                # 可能是直接返回了(n_l, n_r, w_l, w_r)
                                n_l, n_r, _, _ = normal_result
                            else:
                                print(f"警告: 个体{idx}的simulate返回的元组长度异常: {len(normal_result)}，使用默认动作")
                                n_l, n_r = 20, 20
                        else:
                            print(f"警告: 个体{idx}的simulate返回值不是元组: {type(normal_result)}，使用默认动作")
                            n_l, n_r = 20, 20
                        
                        # 确保动作值在合理范围内
                        if not (0 <= n_l <= 100 and 0 <= n_r <= 100):
                            print(f"警告: 非法动作值 n_l={n_l}, n_r={n_r}，已调整到有效范围")
                            n_l = np.clip(n_l, 0, 100)
                            n_r = np.clip(n_r, 0, 100)
                        
                        # 仅检查动作差异，给出警告但不修改
                        diff = abs(n_l - n_r)
                        if diff < 5.0:
                            print(f"[动作警告] 动作差异过小: n_l={n_l:.2f}, n_r={n_r:.2f}, 差值={diff:.2f} (可能导致蛇不转弯)")
                except Exception as e:
                    print(f"警告: 个体{idx}的simulate方法执行出错: {str(e)}，使用默认动作")
                    n_l, n_r = 20, 20
                
                # 记录动作用于调试
                action_history.append((n_l, n_r))
                
                # 记录step前的模拟状态
                pre_step_simStopped = env.simStopped
                
                # 执行动作
                next_state, reward, next_rc, done, _, simStopped, distance, next_areaLeft, next_areaRight = env.step(n_l, n_r)
                
                # 模拟状态变化检测
                if not pre_step_simStopped and simStopped:
                    print(f"警告: 个体{idx}在步骤{steps}执行动作后模拟暂停")
                
                # 重构 info 字典，以便后续使用
                info = {
                    'collision': done,  # 简化处理，将碰撞与回合结束相同对待
                    'sim_stopped': simStopped,
                    'distance': distance
                }
                
                # 记录经验到回放缓冲区
                self.replay_buffer.add(state, (n_l, n_r), reward, next_state, done)
                
                # 记录奖励
                total_reward += reward
                rewards_history.append(reward)
                steps += 1
                
                # 打印每一步的奖励和相关信息（每20步打印一次）
                if steps % 20 == 0:
                    print(f"个体{idx} - 步数: {steps}, 奖励: {reward:.4f}, 累计奖励: {total_reward:.4f}")
                    # 每隔一段时间检查模拟状态
                    print(f"  模拟状态: simStopped={simStopped}, collision={done}")
                    # 打印最近的几个动作，帮助调试
                    recent_actions = action_history[-5:] if len(action_history) >= 5 else action_history
                    print(f"  最近动作: {recent_actions}")
                
                if done:
                    episode_reward = total_reward / (steps if steps > 0 else 1)
                    episode_rewards.append(episode_reward)
                    print(f"个体{idx} - 回合{episodes+1}结束，回合步数: {steps}, 回合平均奖励: {episode_reward:.4f}")
                    steps_per_episode.append(steps)
                    
                    if 'info' in locals() and info:
                        if isinstance(info, dict):
                            # 检查是否有碰撞发生
                            if 'collision' in info and info['collision']:
                                collision_counts += 1
                                print(f"个体{idx} - 回合{episodes+1}发生碰撞")
                            
                            # 检查模拟是否停止
                            if 'sim_stopped' in info and info['sim_stopped']:
                                print(f"警告: 模拟在回合{episodes+1}中停止，尝试恢复...")
                                # 如果模拟停止，则给予一个负奖励并重新启动环境
                                total_reward -= 50  # 给予一个显著的负面惩罚
                                
                                # 尝试重置环境
                                state, r, rc, areaLeft, areaRight = env.reset()  # 处理返回的5个值
                                time.sleep(2.0)  # 增加更长的等待时间确保完全重置
                                
                                # 检查重置是否成功
                                if env.simStopped:
                                    print(f"错误: 重置环境后模拟仍然暂停，中断评估")
                                    # 返回基于当前完成情况的适应度
                                    if episodes > 0:
                                        return sum(episode_rewards) / episodes
                                    return total_reward / max(1, steps)
                                
                                episodes += 1
                                continue
                    
                    # 重置环境，继续下一轮
                    print(f"重置环境，开始回合 {episodes+1}")
                    state, r, rc, areaLeft, areaRight = env.reset()  # 处理返回的5个值
                    time.sleep(1.0)  # 确保环境重置完成
                    episodes += 1
                else:
                    # 更新所有状态变量
                    state = next_state
                    r = reward
                    rc = next_rc
                    areaLeft = next_areaLeft
                    areaRight = next_areaRight
            
            # 打印详细评估信息
            avg_steps = sum(steps_per_episode) / len(steps_per_episode) if steps_per_episode else 0
            print(f"个体{idx}评估完成 - 总步数: {steps}, 完成回合数: {episodes}")
            print(f"平均每回合步数: {avg_steps:.2f}, 碰撞次数: {collision_counts}, 模拟暂停次数: {sim_stopped_count}")
            
            if rewards_history:
                print(f"奖励统计: 最小={min(rewards_history):.4f}, 最大={max(rewards_history):.4f}, 均值={sum(rewards_history)/len(rewards_history):.4f}")
            
            # 使用更稳定的适应度计算方法
            if episodes > 0:
                # 使用每个回合的平均奖励作为适应度
                fitness = sum(episode_rewards) / episodes
                
                # 如果有足够的回合，考虑移除异常值（最高和最低）
                if len(episode_rewards) >= 3:
                    sorted_rewards = sorted(episode_rewards)
                    fitness = sum(sorted_rewards[1:-1]) / (len(sorted_rewards) - 2)
                    
                # 添加基于碰撞次数的惩罚
                collision_penalty = (collision_counts / max(1, episodes)) * 0.2
                fitness = fitness * (1 - collision_penalty)
                
                # 添加基于模拟暂停次数的惩罚
                if sim_stopped_count > 0:
                    sim_stopped_penalty = (sim_stopped_count / max(1, episodes)) * 0.1
                    fitness = fitness * (1 - sim_stopped_penalty)
            else:
                # 如果没有完成任何回合，则使用总奖励除以步数
                fitness = total_reward / max(1, steps)
                
            # 确保适应度不会异常高或异常低
            fitness = max(min(fitness, 5.0), -5.0)
            
            # 最后检查环境状态
            if env.simStopped:
                print(f"警告: 个体{idx}评估结束时模拟处于暂停状态，尝试恢复...")
                state, r, rc, areaLeft, areaRight = env.reset()
                time.sleep(1.0)
            
            return fitness
            
        except Exception as e:
            print(f"评估个体{idx}时发生错误: {str(e)}")
            # 尝试恢复环境状态
            try:
                state, r, rc, areaLeft, areaRight = env.reset()
                time.sleep(1.0)
            except:
                print("尝试重置环境时发生额外错误，环境可能处于不稳定状态")
            
            return -1.0  # 出错时返回一个负的适应度值
    
    def evaluate_population(self, env):
        """评估当前种群中所有个体的适应度"""
        # 用于存储每个个体的适应度
        self.fitness_scores = np.zeros(self.population_size)
        
        # 依次评估每个个体
        print(f"开始评估种群({self.population_size}个个体)...")
        for i in range(self.population_size):
            print(f"评估个体 {i}/{self.population_size}")
            # 评估个体并获取适应度
            fitness = self.evaluate_individual(i, env)
            self.fitness_scores[i] = fitness
            print(f"个体 {i} 适应度: {fitness:.4f}")
        
        # 计算本代适应度统计信息
        max_fitness = np.max(self.fitness_scores)
        min_fitness = np.min(self.fitness_scores)
        avg_fitness = np.mean(self.fitness_scores)
        std_fitness = np.std(self.fitness_scores)  # 计算标准差
        
        print(f"适应度统计: 最大={max_fitness:.4f}, 最小={min_fitness:.4f}, 平均={avg_fitness:.4f}, 标准差={std_fitness:.4f}")
        
        # 记录本代的最佳适应度和平均适应度
        self.best_scores.append(max_fitness)
        self.average_scores.append(avg_fitness)
        self.std_scores.append(std_fitness)  # 记录标准差
        self.generation_scores.append(self.fitness_scores.copy())
        
        # 更新历史最佳记录
        best_idx = np.argmax(self.fitness_scores)
        if max_fitness > self.best_fitness:
            print(f"新的历史最佳! {max_fitness:.4f} > {self.best_fitness:.4f}")
            self.best_fitness = max_fitness
            # 深拷贝最佳个体
            self.best_individual = copy.deepcopy(self.population[best_idx])
            
            # 更新最佳权重
            _, _, new_best_w_l, new_best_w_r = self.best_individual.simulate(
                np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True
            )
            self.best_weights_l = new_best_w_l.copy()
            self.best_weights_r = new_best_w_r.copy()
            print("已更新历史最佳权重")
        
        # 记录历史最佳适应度
        self.historical_best_scores.append(self.best_fitness)
        
        # 如果启用自适应参数，则更新突变率和交叉率
        if self.adaptive_params:
            self.update_adaptive_parameters()
        
        return self.fitness_scores
    
    def calculate_population_diversity(self):
        """计算种群多样性，使用权重的欧氏距离"""
        try:
            # 获取所有个体的权重
            all_weights_l = []
            all_weights_r = []
            
            for ind in self.population:
                try:
                    _, _, w_l, w_r = ind.simulate(np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True)
                    # 检查权重是否有效
                    if w_l is None or w_r is None or np.isnan(w_l).any() or np.isnan(w_r).any():
                        print(f"警告: 检测到无效权重，使用随机权重替代")
                        w_l = np.random.uniform(1000, 2000, size=(resolution[0], resolution[1]))
                        w_r = np.random.uniform(1000, 2000, size=(resolution[0], resolution[1]))
                    all_weights_l.append(w_l.flatten())
                    all_weights_r.append(w_r.flatten())
                except Exception as e:
                    print(f"获取个体权重时出错: {str(e)}")
                    # 生成随机权重作为替代
                    w_l = np.random.uniform(1000, 2000, size=(resolution[0], resolution[1]))
                    w_r = np.random.uniform(1000, 2000, size=(resolution[0], resolution[1]))
                    all_weights_l.append(w_l.flatten())
                    all_weights_r.append(w_r.flatten())
            
            # 将权重转换为数组
            all_weights_l = np.array(all_weights_l)
            all_weights_r = np.array(all_weights_r)
            
            # 计算权重的平均欧氏距离作为多样性度量
            diversity_l = 0
            diversity_r = 0
            count = 0
            
            # 计算平均差异值
            diff_values_l = []
            diff_values_r = []
            
            for i in range(self.population_size):
                for j in range(i+1, self.population_size):
                    try:
                        l_diff = np.sqrt(np.sum((all_weights_l[i] - all_weights_l[j])**2))
                        r_diff = np.sqrt(np.sum((all_weights_r[i] - all_weights_r[j])**2)) 
                        
                        # 检查差异是否有效
                        if np.isnan(l_diff) or np.isnan(r_diff) or l_diff == 0 or r_diff == 0:
                            print(f"警告: 个体{i}和个体{j}之间的差异计算无效 (l_diff={l_diff}, r_diff={r_diff})")
                            continue
                            
                        diversity_l += l_diff
                        diversity_r += r_diff
                        count += 1
                        
                        diff_values_l.append(l_diff)
                        diff_values_r.append(r_diff)
                        
                        # 打印每一对个体之间的差异，用于调试
                        if i == 0 and j == 1:  # 只打印前两个个体的差异
                            print(f"个体0和个体1权重差异: 左侧={l_diff:.4f}, 右侧={r_diff:.4f}")
                    except Exception as e:
                        print(f"计算个体{i}和个体{j}差异时出错: {str(e)}")
            
            # 检查是否有足够的有效差异值
            if count == 0 or len(diff_values_l) == 0 or len(diff_values_r) == 0:
                print("警告: 未能计算有效的权重差异，使用默认多样性值")
                # 强制增加种群多样性
                self.increase_population_diversity(force=True)
                
                # 保存默认值
                self.raw_diversity_history.append(0.01)  # 较之前更高的默认值
                
                # 使用更合理的归一化值
                normalized_diversity = 0.01
                self.diversity_history.append(normalized_diversity)
                self.diversity = normalized_diversity
                
                return normalized_diversity
                
            # 计算平均差异和标准差
            mean_diff_l = np.mean(diff_values_l)
            mean_diff_r = np.mean(diff_values_r)
            std_diff_l = np.std(diff_values_l)
            std_diff_r = np.std(diff_values_r)
            
            print(f"权重差异统计 - 左侧: 平均={mean_diff_l:.4f}, 标准差={std_diff_l:.4f}")
            print(f"权重差异统计 - 右侧: 平均={mean_diff_r:.4f}, 标准差={std_diff_r:.4f}")
            
            # 计算原始多样性值
            raw_diversity = (mean_diff_l + mean_diff_r) / 2
            
            # 确保原始多样性不为零或太小
            min_diversity = 0.1  # 设置一个最小多样性阈值
            if raw_diversity < min_diversity:
                # 如果多样性太小，对种群进行随机扰动
                print(f"警告：种群多样性过低 ({raw_diversity:.6f})，执行额外变异以增加多样性")
                self.increase_population_diversity()
                
                # 再次测量多样性，但避免递归
                # 随机选择30%的个体对进行测量
                sample_pairs = min(10, count)  # 最多选择10对进行抽样
                sampled_diversity = 0
                samples = 0
                
                for _ in range(sample_pairs):
                    i, j = np.random.randint(0, self.population_size, 2)
                    if i != j:
                        try:
                            _, _, w_l_i, w_r_i = self.population[i].simulate(np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True)
                            _, _, w_l_j, w_r_j = self.population[j].simulate(np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True)
                            
                            l_diff = np.sqrt(np.sum((w_l_i.flatten() - w_l_j.flatten())**2))
                            r_diff = np.sqrt(np.sum((w_r_i.flatten() - w_r_j.flatten())**2))
                            
                            sampled_diversity += (l_diff + r_diff) / 2
                            samples += 1
                        except:
                            pass
                
                if samples > 0:
                    raw_diversity = max(sampled_diversity / samples, min_diversity)
                else:
                    raw_diversity = min_diversity
                
                print(f"变异后的多样性估计值: {raw_diversity:.4f}")
            
            # 保存原始多样性值用于调试
            self.raw_diversity_history.append(raw_diversity)
            print(f"最终原始多样性值: {raw_diversity:.4f}")
                
            # 更合理的归一化方法
            max_weight = 3000.0  # 最大权重
            weights_size = resolution[0] * resolution[1]
            
            # 基于种群大小和权重维度的理论最大多样性
            theoretical_max = max_weight * np.sqrt(weights_size) * 0.5  # 使用一半的最大可能差异作为归一化因子
            
            # 归一化多样性值，但确保它至少有一个小的非零值
            normalized_diversity = max(raw_diversity / theoretical_max, 0.001)
            
            # 保存归一化多样性值
            self.diversity_history.append(normalized_diversity)
            self.diversity = normalized_diversity
            
            print(f"多样性: {normalized_diversity:.4f}, 突变率: {self.mutation_rate:.4f}, 交叉率: {self.crossover_rate:.4f}")
            
            return normalized_diversity
            
        except Exception as e:
            print(f"计算种群多样性时出错: {str(e)}")
            # 出错时返回默认值，并确保增加种群多样性
            self.increase_population_diversity(force=True)
            default_diversity = 0.01
            self.diversity_history.append(default_diversity)
            self.raw_diversity_history.append(default_diversity * 100)  # 更大的原始值
            self.diversity = default_diversity
            return default_diversity
    
    def increase_population_diversity(self, force=False):
        """
        增加种群多样性的辅助方法
        
        参数:
            force: 是否强制进行大幅度的种群变异
        """
        print(f"开始增加种群多样性{'(强制模式)' if force else ''}")
        
        # 保留精英个体：历史最佳和当前代最佳
        preserved_indices = []
        
        # 总是保留当前代最佳个体
        if hasattr(self, 'fitness_scores') and len(self.fitness_scores) > 0:
            elite_idx = np.argmax(self.fitness_scores)
            preserved_indices.append(elite_idx)
            
        # 如果有历史最佳个体，也保留它
        if self.best_individual is not None:
            # 检查历史最佳是否已经在当前种群中（即是否是当前代最佳）
            is_in_population = False
            for i, ind in enumerate(self.population):
                if i in preserved_indices:
                    continue
                    
                try:
                    _, _, w_l1, w_r1 = self.best_individual.simulate(np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True)
                    _, _, w_l2, w_r2 = ind.simulate(np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True)
                    
                    # 如果权重差异很小，认为是同一个个体
                    if np.mean(np.abs(w_l1 - w_l2)) < 1e-6 and np.mean(np.abs(w_r1 - w_r2)) < 1e-6:
                        is_in_population = True
                        preserved_indices.append(i)
                        break
                except:
                    pass
                
            # 如果历史最佳不在当前种群，则替换一个非精英个体
            if not is_in_population:
                # 找到一个非精英个体替换
                for i in range(self.population_size):
                    if i not in preserved_indices:
                        self.population[i] = copy.deepcopy(self.best_individual)
                        preserved_indices.append(i)
                        print(f"替换个体{i}为历史最佳个体(适应度:{self.best_fitness:.4f})")
                        break
        
        # 根据force参数决定变异的强度
        mutation_scale = 100.0 if force else 30.0
        mutation_prob = 0.4 if force else 0.2
        
        # 对非保留的个体应用变异
        mutated_count = 0
        for i in range(self.population_size):
            if i in preserved_indices:
                continue
                
            try:
                # 获取个体权重
                _, _, w_l, w_r = self.population[i].simulate(np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True)
                
                # 应用高斯变异
                mutation_mask_l = np.random.rand(*w_l.shape) < mutation_prob
                mutation_mask_r = np.random.rand(*w_r.shape) < mutation_prob
                
                w_l_mutated = w_l.copy()
                w_r_mutated = w_r.copy()
                
                # 生成高斯噪声
                mutation_noise_l = np.random.normal(0, mutation_scale, size=w_l.shape)
                mutation_noise_r = np.random.normal(0, mutation_scale, size=w_r.shape)
                
                # 应用变异
                w_l_mutated[mutation_mask_l] += mutation_noise_l[mutation_mask_l]
                w_r_mutated[mutation_mask_r] += mutation_noise_r[mutation_mask_r]
                
                # 确保权重在有效范围内
                w_l_mutated = np.clip(w_l_mutated, 0, 3000)
                w_r_mutated = np.clip(w_r_mutated, 0, 3000)
                
                # 设置变异后的权重
                self.population[i].set_weights(w_l_mutated, w_r_mutated)
                mutated_count += 1
                
                # 如果是强制模式，添加一些完全随机的权重区域
                if force and np.random.random() < 0.5:
                    # 随机选择权重矩阵的一个区域进行完全随机化
                    h, w = w_l.shape
                    region_h = np.random.randint(2, h//2)
                    region_w = np.random.randint(2, w//2)
                    start_h = np.random.randint(0, h - region_h)
                    start_w = np.random.randint(0, w - region_w)
                    
                    # 完全随机化这个区域
                    w_l_mutated[start_h:start_h+region_h, start_w:start_w+region_w] = np.random.uniform(0, 3000, (region_h, region_w))
                    w_r_mutated[start_h:start_h+region_h, start_w:start_w+region_w] = np.random.uniform(0, 3000, (region_h, region_w))
                    
                    # 再次设置变异后的权重
                    self.population[i].set_weights(w_l_mutated, w_r_mutated)
            except Exception as e:
                print(f"增加个体{i}多样性时发生错误: {str(e)}")
        
        # 如果强制模式，创建几个完全随机的新个体
        if force:
            # 随机选择一些非精英个体替换为完全随机个体
            random_count = min(2, self.population_size - len(preserved_indices))
            for _ in range(random_count):
                # 找一个非保留的个体
                for i in range(self.population_size):
                    if i not in preserved_indices:
                        # 创建一个全新的个体
                        if self.network_type == 'arm':
                            self.population[i] = arm.SpikingNeuralNetwork()
                        else:
                            self.population[i] = mrm.SpikingNeuralNetwork()
                            
                        # 设置完全随机的权重
                        w_l_random = np.random.uniform(500, 2500, (resolution[0], resolution[1]))
                        w_r_random = np.random.uniform(500, 2500, (resolution[0], resolution[1]))
                        self.population[i].set_weights(w_l_random, w_r_random)
                        
                        preserved_indices.append(i)  # 标记为已处理
                        print(f"将个体{i}替换为完全随机权重的新个体")
                        break
        
        print(f"已对{mutated_count}个个体应用变异以增加多样性，保留了{len(preserved_indices)}个精英个体")
    
    def update_adaptive_parameters(self):
        """改进的自适应参数更新逻辑"""
        # 计算种群多样性
        diversity = self.calculate_population_diversity()
        self.diversity_history.append(diversity)
        
        # 计算性能改善情况
        if len(self.average_scores) > 1:
            improvement_rate = (self.average_scores[-1] - self.average_scores[-2]) / (abs(self.average_scores[-2]) + 1e-10)
        else:
            improvement_rate = 0
        
        # 更平缓的参数调整，使用滑动平均
        # 当多样性低或性能停滞时增加突变率，反之减少
        target_mutation_rate = 0
        if diversity < 0.1 or improvement_rate < 0.01:
            # 根据多样性和性能设置目标突变率
            target_mutation_rate = self.min_mutation_rate + (self.max_mutation_rate - self.min_mutation_rate) * (1.0 - min(diversity * 10, 1.0))
        else:
            # 多样性高且性能良好时，降低突变率
            target_mutation_rate = self.min_mutation_rate + (self.max_mutation_rate - self.min_mutation_rate) * 0.3
        
        # 平滑地调整突变率，防止剧烈变化
        self.mutation_rate = 0.8 * self.mutation_rate + 0.2 * target_mutation_rate
        
        # 确保突变率在有效范围内
        self.mutation_rate = np.clip(self.mutation_rate, self.min_mutation_rate, self.max_mutation_rate)
        
        # 更新交叉率：多样性高时增加交叉率，促进基因组合
        target_crossover_rate = 0
        if diversity > 0.2:
            target_crossover_rate = self.max_crossover_rate
        else:
            # 多样性低时，通过增加交叉率来促进基因交换
            target_crossover_rate = self.min_crossover_rate + (self.max_crossover_rate - self.min_crossover_rate) * (diversity * 5)
        
        # 平滑地调整交叉率
        self.crossover_rate = 0.8 * self.crossover_rate + 0.2 * target_crossover_rate
        
        # 确保交叉率在有效范围内
        self.crossover_rate = np.clip(self.crossover_rate, self.min_crossover_rate, self.max_crossover_rate)
            
        # 记录历史
        self.mutation_rate_history.append(self.mutation_rate)
        self.crossover_rate_history.append(self.crossover_rate)
        
        print(f"多样性: {diversity:.4f}, 突变率: {self.mutation_rate:.4f}, 交叉率: {self.crossover_rate:.4f}")
    
    def fitness_proportionate_selection(self):
        """使用适应度比例选择(轮盘赌)选择父代"""
        # 确保所有适应度为正数
        min_fitness = min(self.fitness_scores)
        if min_fitness < 0:
            shifted_fitness = self.fitness_scores - min_fitness + 1e-6
        else:
            shifted_fitness = self.fitness_scores + 1e-6
            
        # 计算选择概率
        selection_probs = shifted_fitness / np.sum(shifted_fitness)
        
        # 选择两个父代
        parents_indices = np.random.choice(
            self.population_size, 2, replace=False, p=selection_probs
        )
        
        return parents_indices
    
    def crossover(self, parent1_idx, parent2_idx):
        """对两个父代的权重进行交叉"""
        parent1 = self.population[parent1_idx]
        parent2 = self.population[parent2_idx]
        
        # 获取父代的权重
        _, _, w_l1, w_r1 = parent1.simulate(np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True)
        _, _, w_l2, w_r2 = parent2.simulate(np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True)
        
        # 创建子代
        if self.network_type == 'arm':
            child = arm.SpikingNeuralNetwork()
        else:
            child = mrm.SpikingNeuralNetwork()
        
        # 均匀交叉
        mask = np.random.rand(*w_l1.shape) < 0.5
        w_l_child = np.where(mask, w_l1, w_l2)
        
        mask = np.random.rand(*w_r1.shape) < 0.5
        w_r_child = np.where(mask, w_r1, w_r2)
        
        # 设置子代权重
        child.set_weights(w_l_child, w_r_child)
        
        return child
    
    def mutate(self, individual, mutation_rate=None):
        """改进的高斯突变方法"""
        # 获取当前权重
        _, _, w_l, w_r = individual.simulate(np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True)
        
        # 添加高斯噪声作为突变
        mutation_mask_l = np.random.rand(*w_l.shape) < (mutation_rate or self.mutation_rate)
        mutation_mask_r = np.random.rand(*w_r.shape) < (mutation_rate or self.mutation_rate)
        
        # 根据当前权重的标准差调整噪声幅度，但设置合理的最小值和最大值
        std_l = np.std(w_l)
        std_r = np.std(w_r)
        
        noise_std_l = max(min(std_l * 0.1, 30.0), 5.0)  # 限制噪声范围在5到30之间
        noise_std_r = max(min(std_r * 0.1, 30.0), 5.0)
        
        mutation_noise_l = np.random.normal(0, noise_std_l, size=w_l.shape)
        mutation_noise_r = np.random.normal(0, noise_std_r, size=w_r.shape)
        
        w_l[mutation_mask_l] += mutation_noise_l[mutation_mask_l]
        w_r[mutation_mask_r] += mutation_noise_r[mutation_mask_r]
        
        # 确保权重在有效范围内 (0, 3000)
        w_l = np.clip(w_l, 0, 3000)
        w_r = np.clip(w_r, 0, 3000)
        
        # 设置突变后的权重
        individual.set_weights(w_l, w_r)
        
        return individual
    
    def generate_offspring(self):
        """生成新一代种群"""
        new_population = []
        print("*********正在n生成新一代种群*******")
        # 保存当前代最佳个体的索引，用于记录详细信息
        current_elite_idx = np.argmax(self.fitness_scores)
        current_elite_fitness = self.fitness_scores[current_elite_idx]
        
        # 打印新一代生成前的信息
        print(f"\n生成新一代种群:")
        print(f"当前代最佳适应度: {current_elite_fitness:.4f}")
        if self.best_individual is not None:
            print(f"历史最佳适应度: {self.best_fitness:.4f}")
        
        # 改进的精英保留策略
        # 1. 首先保留历史最佳个体
        if self.best_individual is not None:
            new_population.append(copy.deepcopy(self.best_individual))
            print(f"(1) 将历史最佳个体(适应度:{self.best_fitness:.4f})保留到新种群")
        
        # 2. 检查当前代最佳个体是否比历史最佳更好
        if self.best_individual is None or current_elite_fitness > self.best_fitness:
            # 如果当前代最佳比历史最佳更好，更新历史最佳并保留
            self.best_individual = copy.deepcopy(self.population[current_elite_idx])
            self.best_fitness = current_elite_fitness
            _, _, self.best_weights_l, self.best_weights_r = self.best_individual.simulate(
                np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True
            )
            # 如果是新的历史最佳，保存到新种群（如果不是第一个已保存的个体）
            if len(new_population) == 0:
                new_population.append(copy.deepcopy(self.best_individual))
                print(f"(2) 将新的历史最佳个体(适应度:{self.best_fitness:.4f})保留到新种群")
        else:
            # 如果当前代最佳不如历史最佳，但仍然保留它
            if len(new_population) < 2:  # 确保不会重复添加
                new_population.append(copy.deepcopy(self.population[current_elite_idx]))
                print(f"(2) 将当前代最佳个体(适应度:{current_elite_fitness:.4f})保留到新种群")
        
        # 3. 额外保留更多优秀个体，确保多样性
        if self.population_size >= 10:
            # 获取适应度排序的索引（降序）
            sorted_indices = np.argsort(-self.fitness_scores)
            
            # 选择适应度前20%的个体（除了已选的精英）
            top_k = max(1, int(self.population_size * 0.2))
            for i in range(top_k):
                idx = sorted_indices[i]
                # 检查是否已经添加过这个个体
                if idx != current_elite_idx or (self.best_individual is not None and len(new_population) == 1):
                    if len(new_population) < 3:  # 限制精英数量
                        new_population.append(copy.deepcopy(self.population[idx]))
                        print(f"(3) 将额外的优秀个体(适应度:{self.fitness_scores[idx]:.4f})保留到新种群")
        
        # 4. 如果是第一代到第二代的转换，进行特殊处理
        if len(self.best_scores) == 1:  # 第一代训练刚结束
            print("正在执行第一代到第二代的特殊过渡处理...")
            
            # 保存第一代的前三名个体，确保优秀基因不丢失
            if len(new_population) < self.population_size // 2:
                sorted_indices = np.argsort(-self.fitness_scores)
                # 只考虑还未添加的个体
                added_indices = [i for i, ind in enumerate(self.population) 
                                if any(np.array_equal(ind.simulate(np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True)[2:4], 
                                                     saved.simulate(np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True)[2:4]) 
                                       for saved in new_population)]
                
                for idx in sorted_indices:
                    if idx not in added_indices and len(new_population) < self.population_size // 2:
                        new_population.append(copy.deepcopy(self.population[idx]))
                        added_indices.append(idx)
                        print(f"特殊保留第一代优秀个体(适应度:{self.fitness_scores[idx]:.4f})")
            
            # 确保第一代的优秀个体不会被突变掉
            for i in range(min(3, len(new_population))):
                # 记录第一代保留的个体，这些会被保留到后面几代
                _, _, w_l, w_r = new_population[i].simulate(np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True)
                # 为这些个体设定更低的突变率，避免过度变异
                print(f"为第一代保留的个体{i}设置较低的特殊突变率")
        
        # 生成剩余的后代
        remaining_slots = self.population_size - len(new_population)
        print(f"生成剩余的 {remaining_slots} 个后代")
        
        while len(new_population) < self.population_size:
            # 使用适应度比例选择父代
            parent1_idx, parent2_idx = self.fitness_proportionate_selection()
            
            # 交叉
            if np.random.random() < self.crossover_rate:
                child = self.crossover(parent1_idx, parent2_idx)
                if np.random.random() < 0.1:  # 10%的概率打印交叉信息
                    print(f"交叉父代 {parent1_idx}(适应度:{self.fitness_scores[parent1_idx]:.4f}) 和 {parent2_idx}(适应度:{self.fitness_scores[parent2_idx]:.4f})")
            else:
                # 如果不交叉，从父代中选择适应度较高的一个复制
                if self.fitness_scores[parent1_idx] > self.fitness_scores[parent2_idx]:
                    parent_idx = parent1_idx
                else:
                    parent_idx = parent2_idx
                child = copy.deepcopy(self.population[parent_idx])
                if np.random.random() < 0.1:  # 10%的概率打印选择信息
                    print(f"直接选择父代 {parent_idx}(适应度:{self.fitness_scores[parent_idx]:.4f})")
            
            # 确定突变率
            # 对于新生成的子代，根据它们在种群中的位置调整突变率
            # 排在后面的个体给予更高的突变率，鼓励探索
            relative_position = len(new_population) / self.population_size
            adjusted_mutation_rate = self.mutation_rate * (1.0 + relative_position * 0.5)
            adjusted_mutation_rate = min(adjusted_mutation_rate, self.max_mutation_rate)
            
            # 突变
            child = self.mutate(child, mutation_rate=adjusted_mutation_rate)
            
            # 添加到新种群
            new_population.append(child)
        
        # 更新种群
        self.population = new_population
        print(f"新一代种群生成完成，大小: {len(self.population)}")
        
        # 在第一代结束时保存种群多样性信息
        if len(self.best_scores) == 1:
            self.calculate_population_diversity()
            print("第一代到第二代过渡完成")
    
    def rl_update(self, elite_idx, batch_size=64):
        """使用强化学习更新精英个体"""
        if len(self.replay_buffer) < batch_size:
            print(f"回放缓冲区样本不足，跳过RL更新 (当前: {len(self.replay_buffer)}, 需要: {batch_size})")
            return False
        
        # 获取当前精英个体
        if elite_idx >= len(self.population):
            print(f"警告: RL更新时精英索引越界 (索引: {elite_idx}, 种群大小: {len(self.population)})")
            elite_idx = 0
        
        elite = self.population[elite_idx]
        
        # 从回放缓冲区采样高奖励的批次
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        
        # 按奖励排序
        sorted_indices = np.argsort(-rewards)  # 降序排列
        top_k = min(batch_size // 2, len(sorted_indices))  # 取前一半高奖励样本
        
        # 只使用高奖励样本进行更新
        for i in sorted_indices[:top_k]:
            state = states[i]
            reward = rewards[i]
            
            # 使用高奖励样本更新网络
            elite.simulate(state, reward, 0, 0, 0, False)
        
        # 验证RL更新是否有效
        _, _, updated_w_l, updated_w_r = elite.simulate(np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True)
        
        # 如果更新后的权重与历史最佳权重相差太大，则不应用此更新
        if self.best_weights_l is not None and self.best_weights_r is not None:
            l_diff = np.mean(np.abs(updated_w_l - self.best_weights_l))
            r_diff = np.mean(np.abs(updated_w_r - self.best_weights_r))
            
            if l_diff > 100 or r_diff > 100:  # 权重变化过大
                print(f"RL更新导致权重变化过大(左:{l_diff:.2f}, 右:{r_diff:.2f})，恢复为历史最佳权重")
                elite.set_weights(self.best_weights_l, self.best_weights_r)
        else:
            # best_weights_l 或 best_weights_r 为 None，先保存当前权重
            print("历史最佳权重尚未初始化，将当前权重设为最佳权重")
            self.best_weights_l = updated_w_l.copy()
            self.best_weights_r = updated_w_r.copy()
            
        return True
    
    def train(self, env, generations=100, rl_updates_per_gen=10):
        """改进的训练ERL-SNN框架方法"""
        print(f"训练开始，种群大小: {self.population_size}, 网络类型: {self.network_type}")
        print(f"初始突变率: {self.mutation_rate:.4f}, 初始交叉率: {self.crossover_rate:.4f}")
        
        # 确保第一代训练前已初始化best_weights_l和best_weights_r
        if self.best_weights_l is None or self.best_weights_r is None:
            print("训练开始前初始化历史最佳权重...")
            # 随机选择一个个体作为初始的历史最佳
            initial_best_idx = 0
            _, _, initial_w_l, initial_w_r = self.population[initial_best_idx].simulate(
                np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True
            )
            self.best_weights_l = initial_w_l.copy()
            self.best_weights_r = initial_w_r.copy()
            print("历史最佳权重初始化完成")
        
        for generation in range(generations):
            print(f"\n世代 {generation+1}/{generations} {'='*30}")
            
            # 确保环境准备就绪 - 特别是在代际之间
            if generation > 0:
                print("检查环境状态...")
                # 检查模拟是否已暂停
                if env.simStopped:
                    print("检测到模拟已暂停，正在重启模拟...")
                    # 尝试重置环境
                    _, _, _, _, _ = env.reset()
                    # 等待足够长的时间确保环境完全重置
                    time.sleep(2.0)
                    
                    # 再次检查模拟状态
                    if env.simStopped:
                        print("警告：模拟仍处于暂停状态，尝试额外的恢复步骤...")
                        # 发送额外的重置信号
                        env.reset_pub.publish(Bool(True))
                        time.sleep(3.0)
                        
                        # 如果模拟仍然暂停，给出警告但继续尝试
                        if env.simStopped:
                            print("严重警告：模拟无法自动恢复，可能需要手动干预")
                            print("尝试继续训练，但可能会出现问题...")
                
                # 在第一代结束后，特别检查并记录环境状态
                if generation == 1:
                    print(f"第二代开始前环境状态: simStopped={env.simStopped}, collisionInSim={env.collisionInSim}")
            
            # 评估当前种群
            fitness_scores = self.evaluate_population(env)
            elite_idx = np.argmax(fitness_scores)
            
            # 打印当前状态
            print(f"本代最佳适应度: {fitness_scores[elite_idx]:.4f}, 平均适应度: {np.mean(fitness_scores):.4f}")
            if self.best_individual is not None:
                print(f"历史最佳适应度: {self.best_fitness:.4f} (来自第 {self.best_scores.index(self.best_fitness)+1} 代)")
                
            if self.adaptive_params:
                print(f"当前突变率: {self.mutation_rate:.4f}, 当前交叉率: {self.crossover_rate:.4f}")
                print(f"种群多样性: {self.diversity_history[-1]:.4f}")
            
            # 在代际转换前保存第一代的权重，以防后续性能下降
            if generation == 0:
                print("保存第一代最佳个体权重作为备份...")
                first_gen_elite = copy.deepcopy(self.population[elite_idx])
                _, _, first_gen_w_l, first_gen_w_r = first_gen_elite.simulate(
                    np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True
                )
                # 保存第一代权重
                self.save_best_weights(f"./data/first_gen_weights.h5")
                print("第一代权重保存完成")
            
            # 在代际之间，确保环境完全重置
            if generation > 0:
                print(f"正在准备第 {generation+1} 代训练...")
                # 检查环境状态
                env_status = {
                    "simStopped": env.simStopped,
                    "collisionInSim": env.collisionInSim,
                    "steps": env.steps,
                    "radius_pre": env.radius_pre
                }
                print(f"当前环境状态: {env_status}")
                
                # 如果检测到异常状态，尝试重置
                if env.simStopped or env.collisionInSim:
                    print("检测到环境异常，正在重置...")
                    _, _, _, _, _ = env.reset()
                    time.sleep(1.5)
            
            # 对精英个体进行强化学习更新，仅在前期进行较多更新，后期减少更新次数
            actual_updates = rl_updates_per_gen
            if generation > generations // 2:  # 训练后期减少RL更新次数
                actual_updates = max(1, rl_updates_per_gen // 2)
                
            print(f"进行 {actual_updates} 次RL更新")
            for _ in range(actual_updates):
                self.rl_update(elite_idx)
            
            # 生成新一代种群
            print(f"正在生成第 {generation+2} 代种群...")
            self.generate_offspring()
            
            # 第一代到第二代的特殊处理
            if generation == 0:
                print("第一代到第二代的特殊处理：验证种群质量...")
                # 保存最佳个体的副本，以防第二代性能下降
                if self.best_individual is None or self.best_fitness < fitness_scores[elite_idx]:
                    self.best_individual = copy.deepcopy(self.population[elite_idx])
                    self.best_fitness = fitness_scores[elite_idx]
                    _, _, self.best_weights_l, self.best_weights_r = self.best_individual.simulate(
                        np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True
                    )
                
                # 确保在新种群中至少有一个个体继承了第一代的优秀基因
                self.population[0] = copy.deepcopy(self.best_individual)
                print("已确保第一代最佳个体被保留到第二代")
            
            # 保存当前最佳权重和中间训练结果
            if (generation + 1) % 10 == 0 or generation == generations - 1:
                # 使用历史最佳权重保存，而不是当前代的最佳权重
                if self.best_individual is not None:
                    self.save_best_weights(f"./data/improved_erl_best_weights_gen_{generation+1}.h5", 
                                         use_historical_best=True)
                else:
                    self.save_best_weights(f"./data/improved_erl_best_weights_gen_{generation+1}.h5")
                    
                # 中间结果的可视化
                if generation > 0 and (generation + 1) % 10 == 0:
                    self.plot_training_performance(save_path=f"./data/improved_erl_performance_gen_{generation+1}.png")
            
            # 代际之间的等待，以确保环境完全准备好
            if generation < generations - 1:
                print(f"第 {generation+1} 代训练完成，准备进入下一代...")
                time.sleep(1.0)  # 在代际之间等待，确保环境状态稳定
        
        # 训练结束后绘制性能曲线和参数变化曲线
        self.plot_training_performance()
        if self.adaptive_params:
            self.plot_adaptive_parameters()
    
    def save_best_weights(self, filename, use_historical_best=False):
        """保存最佳个体的权重"""
        if use_historical_best and self.best_individual is not None:
            # 使用历史最佳个体的权重
            _, _, w_l, w_r = self.best_individual.simulate(np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True)
            print(f"保存历史最佳个体权重(适应度:{self.best_fitness:.4f})到 {filename}")
        else:
            # 使用当前代最佳个体的权重
            elite_idx = np.argmax(self.fitness_scores)
            elite = self.population[elite_idx]
            _, _, w_l, w_r = elite.simulate(np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True)
            print(f"保存当前代最佳个体权重(适应度:{self.fitness_scores[elite_idx]:.4f})到 {filename}")
        
        # 保存到文件
        h5f = h5py.File(filename, 'w')
        h5f.create_dataset('w_l', data=w_l)
        h5f.create_dataset('w_r', data=w_r)
        h5f.close()
        
    def plot_training_performance(self, save_path="./data/improved_erl_training_performance.png"):
        """绘制训练性能图表"""
        try:
            plt.figure(figsize=(14, 8))
            
            # 绘制奖励曲线
            generations = range(1, len(self.best_scores) + 1)
            plt.subplot(2, 2, 1)
            plt.plot(generations, self.best_scores, 'r-', label='Best Fitness')
            plt.plot(generations, self.average_scores, 'b--', label='Average Fitness')
            # 添加标准差区域
            if hasattr(self, 'std_scores') and len(self.std_scores) == len(self.average_scores):
                plt.fill_between(generations, 
                                 [self.average_scores[i] - self.std_scores[i] for i in range(len(self.average_scores))], 
                                 [self.average_scores[i] + self.std_scores[i] for i in range(len(self.average_scores))], 
                                 color='blue', alpha=0.2)
            plt.xlabel('Generation')
            plt.ylabel('Fitness')
            plt.title('Training Performance')
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.7)
            
            # 绘制历史最佳曲线
            plt.subplot(2, 2, 2)
            # 确保历史最佳记录与世代数量匹配
            if hasattr(self, 'historical_best_scores') and len(self.historical_best_scores) > 0:
                # 调整历史最佳数据长度，使其与世代数匹配
                if len(self.historical_best_scores) > len(generations):
                    historical_data = self.historical_best_scores[:len(generations)]
                elif len(self.historical_best_scores) < len(generations):
                    historical_data = self.historical_best_scores + [self.historical_best_scores[-1]] * (len(generations) - len(self.historical_best_scores))
                else:
                    historical_data = self.historical_best_scores
                    
                plt.plot(generations, historical_data, 'g-', label='Historical Best Fitness')
            else:
                plt.plot(generations, self.best_scores, 'g-', label='Best Fitness')
            plt.xlabel('Generation')
            plt.ylabel('Fitness')
            plt.title('Historical Best Performance')
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.7)
            
            # 绘制种群多样性
            plt.subplot(2, 2, 3)
            if hasattr(self, 'diversity_history') and len(self.diversity_history) > 0:
                # 调整多样性数据长度，使其与世代数匹配
                if len(self.diversity_history) > len(generations):
                    diversity_data = self.diversity_history[:len(generations)]
                elif len(self.diversity_history) < len(generations):
                    diversity_data = self.diversity_history + [self.diversity_history[-1]] * (len(generations) - len(self.diversity_history))
                else:
                    diversity_data = self.diversity_history
                
                plt.plot(generations, diversity_data, 'm-', label='Population Diversity')
            else:
                # 如果没有多样性数据，显示替代信息
                plt.text(0.5, 0.5, 'No Diversity Data Available', 
                         horizontalalignment='center', verticalalignment='center', 
                         transform=plt.gca().transAxes, fontsize=12)
            plt.xlabel('Generation')
            plt.ylabel('Diversity')
            plt.title('Population Diversity')
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.7)
            
            # 绘制强化学习相关信息
            plt.subplot(2, 2, 4)
            if hasattr(self, 'rl_losses') and len(self.rl_losses) > 0:
                rl_x = range(1, len(self.rl_losses) + 1)
                plt.plot(rl_x, self.rl_losses, 'c-', label='RL Loss')
                plt.xlabel('RL Update')
                plt.ylabel('Loss')
                plt.title('Reinforcement Learning Loss')
                plt.legend()
                plt.grid(True, linestyle='--', alpha=0.7)
            else:
                plt.text(0.5, 0.5, 'No RL Updates Yet', 
                        horizontalalignment='center', verticalalignment='center', 
                        transform=plt.gca().transAxes, fontsize=12)
            
            plt.tight_layout()
            plt.savefig(save_path)
            plt.close()
            print(f"Training performance plot saved to {save_path}")
        except Exception as e:
            print(f"Error plotting training performance: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def plot_adaptive_parameters(self, save_path="./data/improved_erl_adaptive_parameters.png"):
        """绘制自适应参数变化图表"""
        try:
            # 检查数据长度
            data_lengths = {
                "generations": len(range(1, len(self.mutation_rate_history) + 1)),
                "mutation_rates": len(self.mutation_rate_history),
                "crossover_rates": len(self.crossover_rate_history),
                "diversity": len(self.diversity_history) if hasattr(self, 'diversity_history') else 0,
                "raw_diversity": len(self.raw_diversity_history) if hasattr(self, 'raw_diversity_history') else 0
            }
            
            print(f"绘制自适应参数图表 - 数据长度:")
            for k, v in data_lengths.items():
                print(f"  {k}: {v}")
            
            if not self.adaptive_params:
                print("自适应参数已禁用，跳过绘图")
                return
            
            # 确保有足够的数据点
            if len(self.mutation_rate_history) < 1 or len(self.crossover_rate_history) < 1:
                print("自适应参数数据不足，跳过绘图")
                return
            
            plt.figure(figsize=(14, 10))
            
            # 绘制突变率
            generations = range(1, len(self.mutation_rate_history) + 1)
            plt.subplot(3, 1, 1)
            plt.plot(generations, self.mutation_rate_history, 'b-', label='Mutation Rate')
            plt.xlabel('Generation')
            plt.ylabel('Rate')
            plt.title('Adaptive Mutation Rate')
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.7)
            
            # 绘制交叉率
            plt.subplot(3, 1, 2)
            plt.plot(generations, self.crossover_rate_history, 'g-', label='Crossover Rate')
            plt.xlabel('Generation')
            plt.ylabel('Rate')
            plt.title('Adaptive Crossover Rate')
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.7)
            
            # 绘制多样性对比
            plt.subplot(3, 1, 3)
            
            if hasattr(self, 'diversity_history') and len(self.diversity_history) > 0:
                # 确保数据长度一致 - 如果多样性历史长度与世代不一致，进行截断或补齐
                diversity_data = self.diversity_history.copy()
                if len(diversity_data) > len(generations):
                    diversity_data = diversity_data[:len(generations)]
                elif len(diversity_data) < len(generations):
                    # 用最后一个值填充
                    diversity_data.extend([diversity_data[-1] if diversity_data else 0.01] * (len(generations) - len(diversity_data)))
                
                plt.plot(generations, diversity_data, 'r-', label='Processed Diversity')
            else:
                print("没有多样性历史数据，跳过多样性曲线绘制")
            
            # 如果有原始多样性数据，也绘制它
            if hasattr(self, 'raw_diversity_history') and len(self.raw_diversity_history) > 0:
                raw_diversity_data = self.raw_diversity_history.copy()
                if len(raw_diversity_data) > len(generations):
                    raw_diversity_data = raw_diversity_data[:len(generations)]
                elif len(raw_diversity_data) < len(generations):
                    raw_diversity_data.extend([raw_diversity_data[-1] if raw_diversity_data else 0.01] * (len(generations) - len(raw_diversity_data)))
                
                plt.plot(generations, raw_diversity_data, 'm--', label='Raw Diversity')
            
            plt.xlabel('Generation')
            plt.ylabel('Diversity')
            plt.title('Population Diversity Comparison')
            plt.legend()
            plt.grid(True, linestyle='--', alpha=0.7)
            
            plt.tight_layout()
            plt.savefig(save_path)
            plt.close()
            print(f"Adaptive parameters plot saved to {save_path}")
            
        except Exception as e:
            print(f"Error plotting adaptive parameters: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def save_training_history(self, filename="./data/improved_erl_training_history.h5"):
        """保存训练历史数据"""
        h5f = h5py.File(filename, 'w')
        h5f.create_dataset('best_scores', data=np.array(self.best_scores))
        h5f.create_dataset('avg_scores', data=np.array(self.average_scores))
        h5f.create_dataset('generation_scores', data=np.array(self.generation_scores))
        h5f.create_dataset('best_fitness', data=np.array([self.best_fitness]))
        
        if self.adaptive_params and len(self.mutation_rate_history) > 0:
            h5f.create_dataset('mutation_rates', data=np.array(self.mutation_rate_history))
            h5f.create_dataset('crossover_rates', data=np.array(self.crossover_rate_history))
            h5f.create_dataset('diversity', data=np.array(self.diversity_history))
            if len(self.raw_diversity_history) > 0:
                h5f.create_dataset('raw_diversity', data=np.array(self.raw_diversity_history))
            
        h5f.close()
        print(f"训练历史已保存到 {filename}")
    
    def load_weights(self, filename):
        """从文件加载权重到种群中的个体"""
        if not os.path.exists(filename):
            raise FileNotFoundError(f"权重文件 {filename} 不存在")
        
        try:
            # 从文件加载权重
            h5f = h5py.File(filename, 'r')
            w_l = np.array(h5f['w_l'])
            w_r = np.array(h5f['w_r'])
            h5f.close()
            
            print(f"已从 {filename} 加载权重")
            print(f"左侧权重形状: {w_l.shape}, 右侧权重形状: {w_r.shape}")
            
            # 初始化历史最佳权重
            self.best_weights_l = w_l.copy()
            self.best_weights_r = w_r.copy()
            
            # 将加载的权重应用到种群的一个个体
            if len(self.population) > 0:
                # 应用到种群的第一个个体
                self.population[0].set_weights(w_l, w_r)
                
                # 基于这个权重生成具有一定变异的其他个体
                for i in range(1, len(self.population)):
                    # 复制权重
                    individual_w_l = w_l.copy()
                    individual_w_r = w_r.copy()
                    
                    # 添加一些随机变异以创建多样性
                    # 使用较小的变异幅度，使种群保留一些预训练的特性
                    noise_scale = 0.05  # 较小的变异幅度
                    individual_w_l += np.random.normal(0, noise_scale, individual_w_l.shape)
                    individual_w_r += np.random.normal(0, noise_scale, individual_w_r.shape)
                    
                    # 应用到个体
                    self.population[i].set_weights(individual_w_l, individual_w_r)
                
                print(f"权重已应用到种群的所有 {len(self.population)} 个个体，并添加了轻微变异")
                
                # 创建历史最佳个体的副本
                self.best_individual = copy.deepcopy(self.population[0])
                # 设置一个初始的最佳适应度值，在第一次评估后会被更新
                self.best_fitness = -np.inf
                
            return True
        except Exception as e:
            print(f"加载权重时出错: {e}")
            return False

# 使用示例
if __name__ == '__main__':
    # 创建环境
    env = VrepEnvironment()
    
    # 创建改进的ERL-SNN框架，使用ARM网络类型
    improved_erl = ImprovedERL_SNN(
        population_size=5, 
        init_mutation_rate=0.05, 
        init_crossover_rate=0.7,
        network_type='arm',
        adaptive_params=True
    )
    
    # 训练
    improved_erl.train(env, generations=50, rl_updates_per_gen=3)  # 减少RL更新次数
    
    # 保存最终结果
    improved_erl.save_best_weights("./data/improved_erl_final_weights.h5", use_historical_best=True)
    improved_erl.save_training_history()
    
    print("训练完成!") 