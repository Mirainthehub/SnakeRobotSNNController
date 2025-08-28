import numpy as np
import matplotlib.pyplot as plt
import h5py
import os

def load_data(filepath):
    """加载h5格式的数据文件"""
    if not os.path.exists(filepath):
        print(f"文件不存在: {filepath}")
        return None
    
    try:
        data = {}
        with h5py.File(filepath, 'r') as h5f:
            for key in h5f.keys():
                data[key] = np.array(h5f[key])
        return data
    except Exception as e:
        print(f"加载数据出错: {e}")
        return None

def compare_rewards():
    """比较ERL和原始R-STDP的奖励值"""
    # 加载数据
    rstdp_training = load_data('./data/rstdp_training_data.h5')
    rstdp_performance = load_data('./data/rstdp_performance_data.h5')
    erl_training = load_data('./data/erl_training_history.h5')
    erl_performance = load_data('./data/erl_performance_data.h5')
    
    if not all([rstdp_training, erl_training]):
        print("缺少训练数据文件，无法比较训练过程")
        return
    
    # 绘制训练奖励曲线
    plt.figure(figsize=(12, 8))
    
    # 训练过程比较
    plt.subplot(2, 1, 1)
    plt.title('训练过程中的奖励值比较')
    
    # 绘制R-STDP训练奖励
    if 'reward_i' in rstdp_training and 'w_i' in rstdp_training:
        plt.plot(rstdp_training['w_i'], rstdp_training['reward_i'], 'b-', label='R-STDP')
    
    # 绘制ERL训练奖励 (最佳适应度)
    if 'best_scores' in erl_training:
        generations = range(1, len(erl_training['best_scores']) + 1)
        plt.plot(generations, erl_training['best_scores'], 'r-', label='ERL (最佳)')
        plt.plot(generations, erl_training['avg_scores'], 'g-', label='ERL (平均)')
    
    plt.xlabel('迭代/代数')
    plt.ylabel('奖励/适应度')
    plt.legend()
    plt.grid(True)
    
    # 测试性能比较
    if rstdp_performance and erl_performance:
        plt.subplot(2, 1, 2)
        plt.title('测试过程中的奖励值比较')
        
        # 绘制R-STDP测试奖励
        if 'reward_i' in rstdp_performance:
            rstdp_steps = range(len(rstdp_performance['reward_i']))
            plt.plot(rstdp_steps, rstdp_performance['reward_i'], 'b-', label='R-STDP')
        
        # 绘制ERL测试奖励
        if 'rewards' in erl_performance:
            erl_steps = range(len(erl_performance['rewards']))
            plt.plot(erl_steps, erl_performance['rewards'], 'r-', label='ERL')
        
        plt.xlabel('步骤')
        plt.ylabel('奖励')
        plt.legend()
        plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('./data/reward_comparison.png')
    print(f"奖励比较图已保存到 './data/reward_comparison.png'")
    
    # 比较测试性能指标
    if rstdp_performance and erl_performance:
        print("\n性能指标比较:")
        
        # R-STDP性能
        rstdp_completed = rstdp_performance['completed'][0] if 'completed' in rstdp_performance else 0
        rstdp_failed = rstdp_performance['failed'][0] if 'failed' in rstdp_performance else 0
        rstdp_avg_reward = np.mean(rstdp_performance['reward_i']) if 'reward_i' in rstdp_performance else 0
        
        # ERL性能
        erl_completed = erl_performance['completed'][0] if 'completed' in erl_performance else 0
        erl_failed = erl_performance['failed'][0] if 'failed' in erl_performance else 0
        erl_avg_reward = np.mean(erl_performance['rewards']) if 'rewards' in erl_performance else 0
        
        # 打印比较
        print(f"{'指标':<15} {'R-STDP':<15} {'ERL':<15}")
        print("-" * 45)
        print(f"{'完成次数':<15} {rstdp_completed:<15} {erl_completed:<15}")
        print(f"{'失败次数':<15} {rstdp_failed:<15} {erl_failed:<15}")
        print(f"{'平均奖励':<15} {rstdp_avg_reward:<15.4f} {erl_avg_reward:<15.4f}")
        
        # 如果有距离数据
        if 'distance_i' in rstdp_performance and 'distances' in erl_performance:
            rstdp_max_dist = np.max(rstdp_performance['distance_i'])
            erl_max_dist = np.max(erl_performance['distances'])
            print(f"{'最大距离':<15} {rstdp_max_dist:<15.4f} {erl_max_dist:<15.4f}")

def compare_weights():
    """比较ERL和原始R-STDP的权重分布"""
    # 加载最终权重
    rstdp_weights = load_data('./data/rstdp_testing_data.h5')
    erl_weights = load_data('./data/erl_final_weights.h5')
    
    if not rstdp_weights or not erl_weights:
        print("缺少权重数据文件，无法比较权重")
        return
    
    # 获取权重数据
    if 'w_l' in rstdp_weights and 'w_r' in rstdp_weights:
        rstdp_w_l = rstdp_weights['w_l']
        rstdp_w_r = rstdp_weights['w_r']
        
        # 如果是多个权重，取最后一个
        if len(rstdp_w_l.shape) > 2:
            rstdp_w_l = rstdp_w_l[-1]
            rstdp_w_r = rstdp_w_r[-1]
    else:
        print("R-STDP权重数据格式不正确")
        return
    
    if 'w_l' in erl_weights and 'w_r' in erl_weights:
        erl_w_l = erl_weights['w_l']
        erl_w_r = erl_weights['w_r']
    else:
        print("ERL权重数据格式不正确")
        return
    
    # 绘制权重热图对比
    plt.figure(figsize=(12, 10))
    
    # R-STDP左侧权重
    plt.subplot(2, 2, 1)
    plt.title('R-STDP 左侧权重')
    plt.imshow(rstdp_w_l, cmap='hot', interpolation='nearest')
    plt.colorbar()
    
    # R-STDP右侧权重
    plt.subplot(2, 2, 2)
    plt.title('R-STDP 右侧权重')
    plt.imshow(rstdp_w_r, cmap='hot', interpolation='nearest')
    plt.colorbar()
    
    # ERL左侧权重
    plt.subplot(2, 2, 3)
    plt.title('ERL 左侧权重')
    plt.imshow(erl_w_l, cmap='hot', interpolation='nearest')
    plt.colorbar()
    
    # ERL右侧权重
    plt.subplot(2, 2, 4)
    plt.title('ERL 右侧权重')
    plt.imshow(erl_w_r, cmap='hot', interpolation='nearest')
    plt.colorbar()
    
    plt.tight_layout()
    plt.savefig('./data/weights_comparison.png')
    print(f"权重比较图已保存到 './data/weights_comparison.png'")
    
    # 计算权重分布统计信息
    print("\n权重统计比较:")
    print(f"{'统计量':<15} {'R-STDP左侧':<15} {'R-STDP右侧':<15} {'ERL左侧':<15} {'ERL右侧':<15}")
    print("-" * 75)
    
    stats = [
        ('均值', np.mean(rstdp_w_l), np.mean(rstdp_w_r), np.mean(erl_w_l), np.mean(erl_w_r)),
        ('标准差', np.std(rstdp_w_l), np.std(rstdp_w_r), np.std(erl_w_l), np.std(erl_w_r)),
        ('最小值', np.min(rstdp_w_l), np.min(rstdp_w_r), np.min(erl_w_l), np.min(erl_w_r)),
        ('最大值', np.max(rstdp_w_l), np.max(rstdp_w_r), np.max(erl_w_l), np.max(erl_w_r))
    ]
    
    for name, rstdp_l, rstdp_r, erl_l, erl_r in stats:
        print(f"{name:<15} {rstdp_l:<15.4f} {rstdp_r:<15.4f} {erl_l:<15.4f} {erl_r:<15.4f}")

if __name__ == "__main__":
    # 确保数据目录存在
    if not os.path.exists('./data'):
        os.makedirs('./data')
        print("创建数据目录 './data/'")
    
    print("比较ERL和R-STDP方法...")
    
    # 比较奖励
    compare_rewards()
    
    # 比较权重
    compare_weights()
    
    print("\n分析完成!") 