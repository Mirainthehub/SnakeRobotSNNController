import numpy as np
import matplotlib.pyplot as plt
import h5py
import argparse
import time
import os
import networkARMSTDP as arm
import networkMRMSTDP as mrm
from environment import *
from parameters import *

def main():
    # 命令行参数解析
    parser = argparse.ArgumentParser(description='改进版ERL-SNN蛇形机器人控制器')
    parser.add_argument('--model', type=str, default='./data/improved_erl_final_weights.h5',
                        help='模型权重文件路径')
    parser.add_argument('--network-type', type=str, default='arm', choices=['arm', 'mrm'],
                        help='网络类型 (arm 或 mrm)')
    parser.add_argument('--max-steps', type=int, default=50000,
                        help='最大模拟步数')
    parser.add_argument('--save-performance', action='store_true',
                        help='保存性能数据')
    parser.add_argument('--output-dir', type=str, default='./data',
                        help='输出目录')
    parser.add_argument('--verbose', action='store_true',
                        help='打印详细信息')
    
    args = parser.parse_args()
    
    # 确保输出目录存在
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        print(f"创建输出目录 '{args.output_dir}'")
    
    print(f"使用改进版ERL-SNN控制蛇形机器人...")
    print(f"模型文件: {args.model}")
    print(f"网络类型: {args.network_type}")
    
    # 创建网络
    if args.network_type == 'arm':
        snn = arm.SpikingNeuralNetwork()
        print("使用加性R-STDP网络(ARM)")
    else:
        snn = mrm.SpikingNeuralNetwork()
        print("使用乘性R-STDP网络(MRM)")
    
    # 加载权重
    print(f"从文件加载权重: {args.model}")
    try:
        h5f = h5py.File(args.model, 'r')
        w_l = np.array(h5f['w_l'], dtype=float)
        w_r = np.array(h5f['w_r'], dtype=float)
        h5f.close()
        
        # 确保权重形状正确
        if w_l.shape != (resolution[0], resolution[1]) or w_r.shape != (resolution[0], resolution[1]):
            print(f"警告: 权重形状不匹配。期望: {resolution}, 实际: {w_l.shape}")
            if len(w_l.shape) > 2:  # 如果是三维数组，取最后一层
                w_l = w_l[-1]
                w_r = w_r[-1]
                print(f"采用最后一层权重: {w_l.shape}")
                
        snn.set_weights(w_l, w_r)
        print(f"权重加载成功: w_l {w_l.shape}, w_r {w_r.shape}")
    except Exception as e:
        print(f"加载权重时出错: {e}")
        return
    
    # 初始化环境
    env = VrepEnvironment()
    
    # 初始化性能指标收集
    steps = []
    distances = []
    rewards = []
    spike_counts = []  # 记录神经元发放脉冲数
    completed = 0
    failed = 0
    
    # 重置环境
    s, r, rc, areaLeft, areaRight = env.reset()
    simStopped = False
    t = False
    
    print("开始控制循环...")
    start_time = time.time()
    
    # 控制循环
    for i in range(args.max_steps):
        # 获取网络输出
        n_l, n_r, w_l, w_r = snn.simulate(s, r, rc, areaLeft, areaRight, True)
        
        # 记录脉冲数
        spike_counts.append((n_l, n_r))
        
        # 执行动作
        s, r, rc, t, n, simStopped, d, areaLeft, areaRight = env.step(n_l, n_r)
        
        # 收集性能指标
        steps.append(i)
        distances.append(d)
        rewards.append(r)
        
        # 每100步打印信息
        if args.verbose and i % 100 == 0:
            elapsed = time.time() - start_time
            print(f"步骤: {i}, 奖励: {r:.4f}, 距离: {d:.4f}, 左脉冲: {n_l}, 右脉冲: {n_r}, 运行时间: {elapsed:.2f}s")
        
        # 检查终止条件
        if t:
            print(f"情节在步骤 {i} 终止（碰撞）")
            failed += 1
            break
            
        if simStopped:
            print(f"模拟在步骤 {i} 停止（任务完成）")
            completed += 1
            break
    
    # 计算性能指标
    total_steps = len(steps)
    avg_reward = np.mean(rewards) if rewards else 0
    max_distance = np.max(distances) if distances else 0
    
    # 计算左右脉冲的总数和平均数
    total_left_spikes = sum(s[0] for s in spike_counts)
    total_right_spikes = sum(s[1] for s in spike_counts)
    avg_left_spikes = total_left_spikes / total_steps if total_steps > 0 else 0
    avg_right_spikes = total_right_spikes / total_steps if total_steps > 0 else 0
    
    # 打印性能摘要
    print("\n性能摘要:")
    print(f"总步数: {total_steps}")
    print(f"平均奖励: {avg_reward:.4f}")
    print(f"最大距离: {max_distance:.4f}")
    print(f"完成次数: {completed}")
    print(f"失败次数: {failed}")
    print(f"左侧神经元平均脉冲数: {avg_left_spikes:.2f}")
    print(f"右侧神经元平均脉冲数: {avg_right_spikes:.2f}")
    
    # 完成率指标
    if completed + failed > 0:
        success_rate = completed / (completed + failed) * 100
        print(f"完成率: {success_rate:.2f}%")
    
    # 保存性能数据
    if args.save_performance:
        performance_file = os.path.join(args.output_dir, "improved_erl_performance_data.h5")
        print(f"保存性能数据到 {performance_file}")
        h5f = h5py.File(performance_file, 'w')
        h5f.create_dataset('steps', data=np.array(steps))
        h5f.create_dataset('distances', data=np.array(distances))
        h5f.create_dataset('rewards', data=np.array(rewards))
        h5f.create_dataset('left_spikes', data=np.array([s[0] for s in spike_counts]))
        h5f.create_dataset('right_spikes', data=np.array([s[1] for s in spike_counts]))
        h5f.create_dataset('completed', data=np.array([completed]))
        h5f.create_dataset('failed', data=np.array([failed]))
        h5f.close()
        
        # 生成性能图表
        plt.figure(figsize=(12, 10))
        
        # 奖励变化曲线
        plt.subplot(3, 1, 1)
        plt.plot(steps, rewards, 'b-')
        plt.xlabel('Steps')
        plt.ylabel('Reward')
        plt.title('Reward over Time')
        plt.grid(True)
        
        # 距离变化曲线
        plt.subplot(3, 1, 2)
        plt.plot(steps, distances, 'r-')
        plt.xlabel('Steps')
        plt.ylabel('Distance')
        plt.title('Distance over Time')
        plt.grid(True)
        
        # 神经元脉冲变化曲线
        plt.subplot(3, 1, 3)
        plt.plot(steps, [s[0] for s in spike_counts], 'g-', label='Left Neuron')
        plt.plot(steps, [s[1] for s in spike_counts], 'm-', label='Right Neuron')
        plt.xlabel('Steps')
        plt.ylabel('Spike Count')
        plt.title('Neural Spike Activity')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        plt.savefig(os.path.join(args.output_dir, "improved_erl_performance_plots.png"))
        print(f"性能图表已保存到 {os.path.join(args.output_dir, 'improved_erl_performance_plots.png')}")

if __name__ == "__main__":
    main() 