import numpy as np
import matplotlib.pyplot as plt
import h5py
import os
import argparse
import time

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

def compare_training(standard_path, improved_path, output_dir, prefix):
    """比较标准ERL和改进版ERL的训练性能"""
    # 加载数据
    standard_data = load_data(standard_path)
    improved_data = load_data(improved_path)
    
    if standard_data is None or improved_data is None:
        print("缺少训练数据文件，无法进行比较")
        return
    
    output_path = os.path.join(output_dir, f"{prefix}_training_comparison.png")
    
    # 绘制训练性能比较图
    plt.figure(figsize=(15, 12))
    
    # 最佳适应度比较
    plt.subplot(2, 2, 1)
    plt.title('最佳适应度比较')
    if 'best_scores' in standard_data:
        std_generations = range(1, len(standard_data['best_scores']) + 1)
        plt.plot(std_generations, standard_data['best_scores'], 'b-', label='标准ERL')
    
    if 'best_scores' in improved_data:
        imp_generations = range(1, len(improved_data['best_scores']) + 1)
        plt.plot(imp_generations, improved_data['best_scores'], 'r-', label='改进版ERL')
    
    plt.xlabel('世代')
    plt.ylabel('最佳适应度')
    plt.legend()
    plt.grid(True)
    
    # 平均适应度比较
    plt.subplot(2, 2, 2)
    plt.title('平均适应度比较')
    if 'avg_scores' in standard_data:
        std_generations = range(1, len(standard_data['avg_scores']) + 1)
        plt.plot(std_generations, standard_data['avg_scores'], 'b-', label='标准ERL')
    
    if 'avg_scores' in improved_data:
        imp_generations = range(1, len(improved_data['avg_scores']) + 1)
        plt.plot(imp_generations, improved_data['avg_scores'], 'r-', label='改进版ERL')
    
    plt.xlabel('世代')
    plt.ylabel('平均适应度')
    plt.legend()
    plt.grid(True)
    
    # 自适应参数变化（仅适用于改进版ERL）
    if 'mutation_rates' in improved_data and 'crossover_rates' in improved_data:
        plt.subplot(2, 2, 3)
        plt.title('突变率和交叉率变化')
        generations = range(1, len(improved_data['mutation_rates']) + 1)
        plt.plot(generations, improved_data['mutation_rates'], 'g-', label='突变率')
        plt.plot(generations, improved_data['crossover_rates'], 'm-', label='交叉率')
        plt.xlabel('世代')
        plt.ylabel('参数值')
        plt.legend()
        plt.grid(True)
    
    # 种群多样性变化（仅适用于改进版ERL）
    if 'diversity' in improved_data:
        plt.subplot(2, 2, 4)
        plt.title('种群多样性变化')
        generations = range(1, len(improved_data['diversity']) + 1)
        plt.plot(generations, improved_data['diversity'], 'r-', label='多样性')
        plt.xlabel('世代')
        plt.ylabel('多样性')
        plt.grid(True)
        
        # 如果有原始多样性数据，也绘制出来
        if 'raw_diversity' in improved_data:
            ax2 = plt.twinx()
            ax2.plot(generations, improved_data['raw_diversity'], 'b--', label='原始多样性')
            ax2.set_ylabel('原始多样性 (对数刻度)', color='b')
            ax2.tick_params(axis='y', labelcolor='b')
            ax2.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"训练性能比较图已保存到 '{output_path}'")
    
    # 比较收敛速度
    if 'best_scores' in standard_data and 'best_scores' in improved_data:
        # 定义收敛阈值
        threshold = 0.8 * max(np.max(standard_data['best_scores']), np.max(improved_data['best_scores']))
        
        # 找到达到阈值的代数
        std_conv_gen = np.where(standard_data['best_scores'] >= threshold)[0]
        std_conv_gen = std_conv_gen[0] + 1 if len(std_conv_gen) > 0 else "未收敛"
        
        imp_conv_gen = np.where(improved_data['best_scores'] >= threshold)[0]
        imp_conv_gen = imp_conv_gen[0] + 1 if len(imp_conv_gen) > 0 else "未收敛"
        
        print(f"\n收敛速度比较 (阈值: {threshold:.4f}):")
        print(f"标准ERL在第 {std_conv_gen} 代达到收敛阈值")
        print(f"改进版ERL在第 {imp_conv_gen} 代达到收敛阈值")
    
    # 比较最终性能
    std_final_best = standard_data['best_scores'][-1] if 'best_scores' in standard_data else 0
    std_final_avg = standard_data['avg_scores'][-1] if 'avg_scores' in standard_data else 0
    
    imp_final_best = improved_data['best_scores'][-1] if 'best_scores' in improved_data else 0
    imp_final_avg = improved_data['avg_scores'][-1] if 'avg_scores' in improved_data else 0
    
    # 提取历史最佳适应度
    std_history_best = np.max(standard_data['best_scores']) if 'best_scores' in standard_data else 0
    imp_history_best = improved_data['best_fitness'][0] if 'best_fitness' in improved_data else (
                        np.max(improved_data['best_scores']) if 'best_scores' in improved_data else 0)
    
    print("\n最终训练性能比较:")
    print(f"{'指标':<15} {'标准ERL':<15} {'改进版ERL':<15} {'提升':<15}")
    print("-" * 60)
    
    # 历史最佳适应度比较
    history_best_improvement = (imp_history_best - std_history_best) / abs(std_history_best) * 100 if std_history_best != 0 else float('inf')
    print(f"{'历史最佳适应度':<15} {std_history_best:<15.4f} {imp_history_best:<15.4f} {history_best_improvement:+.2f}%")
    
    # 最终代的最佳适应度比较
    best_improvement = (imp_final_best - std_final_best) / abs(std_final_best) * 100 if std_final_best != 0 else float('inf')
    print(f"{'最终最佳适应度':<15} {std_final_best:<15.4f} {imp_final_best:<15.4f} {best_improvement:+.2f}%")
    
    # 最终代的平均适应度比较
    avg_improvement = (imp_final_avg - std_final_avg) / abs(std_final_avg) * 100 if std_final_avg != 0 else float('inf')
    print(f"{'最终平均适应度':<15} {std_final_avg:<15.4f} {imp_final_avg:<15.4f} {avg_improvement:+.2f}%")
    
    # 如果有标准差数据，也比较一下
    if 'std_deviation' in standard_data and 'std_deviation' in improved_data:
        std_final_std = standard_data['std_deviation'][-1]
        imp_final_std = improved_data['std_deviation'][-1]
        std_improvement = (imp_final_std - std_final_std) / abs(std_final_std) * 100 if std_final_std != 0 else float('inf')
        print(f"{'适应度标准差':<15} {std_final_std:<15.4f} {imp_final_std:<15.4f} {std_improvement:+.2f}%")
    
    # 如果有多样性数据，比较最终多样性
    if 'diversity' in improved_data:
        imp_final_diversity = improved_data['diversity'][-1]
        print(f"{'最终多样性':<15} {'N/A':<15} {imp_final_diversity:<15.4f} {'N/A':<15}")

def compare_performance(standard_path, improved_path, output_dir, prefix):
    """比较标准ERL和改进版ERL的测试性能"""
    # 加载数据
    standard_data = load_data(standard_path)
    improved_data = load_data(improved_path)
    
    if standard_data is None or improved_data is None:
        print("缺少性能数据文件，无法进行比较")
        return
    
    output_path = os.path.join(output_dir, f"{prefix}_performance_comparison.png")
    
    # 绘制测试性能比较图
    plt.figure(figsize=(15, 12))
    
    # 奖励比较
    plt.subplot(2, 2, 1)
    plt.title('奖励比较')
    if 'rewards' in standard_data:
        std_steps = range(len(standard_data['rewards']))
        plt.plot(std_steps, standard_data['rewards'], 'b-', label='标准ERL')
    
    if 'rewards' in improved_data:
        imp_steps = range(len(improved_data['rewards']))
        plt.plot(imp_steps, improved_data['rewards'], 'r-', label='改进版ERL')
    
    plt.xlabel('步骤')
    plt.ylabel('奖励')
    plt.legend()
    plt.grid(True)
    
    # 距离比较
    plt.subplot(2, 2, 2)
    plt.title('距离比较')
    if 'distances' in standard_data:
        std_steps = range(len(standard_data['distances']))
        plt.plot(std_steps, standard_data['distances'], 'b-', label='标准ERL')
    
    if 'distances' in improved_data:
        imp_steps = range(len(improved_data['distances']))
        plt.plot(imp_steps, improved_data['distances'], 'r-', label='改进版ERL')
    
    plt.xlabel('步骤')
    plt.ylabel('距离')
    plt.legend()
    plt.grid(True)
    
    # 神经元脉冲活动（如果有数据）
    if 'left_spikes' in improved_data and 'right_spikes' in improved_data:
        plt.subplot(2, 2, 3)
        plt.title('改进版ERL神经元脉冲活动')
        imp_steps = range(len(improved_data['left_spikes']))
        plt.plot(imp_steps, improved_data['left_spikes'], 'g-', label='左侧神经元')
        plt.plot(imp_steps, improved_data['right_spikes'], 'm-', label='右侧神经元')
        plt.xlabel('步骤')
        plt.ylabel('脉冲数')
        plt.legend()
        plt.grid(True)
    
    # 比较累积奖励
    plt.subplot(2, 2, 4)
    plt.title('累积奖励比较')
    if 'rewards' in standard_data:
        std_steps = range(len(standard_data['rewards']))
        plt.plot(std_steps, np.cumsum(standard_data['rewards']), 'b-', label='标准ERL')
    
    if 'rewards' in improved_data:
        imp_steps = range(len(improved_data['rewards']))
        plt.plot(imp_steps, np.cumsum(improved_data['rewards']), 'r-', label='改进版ERL')
    
    plt.xlabel('步骤')
    plt.ylabel('累积奖励')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(output_path)
    print(f"测试性能比较图已保存到 '{output_path}'")
    
    # 比较性能指标
    print("\n测试性能指标比较:")
    print(f"{'指标':<20} {'标准ERL':<15} {'改进版ERL':<15} {'差异':<15}")
    print("-" * 65)
    
    # 总步数
    std_steps = len(standard_data['rewards']) if 'rewards' in standard_data else 0
    imp_steps = len(improved_data['rewards']) if 'rewards' in improved_data else 0
    steps_diff = imp_steps - std_steps
    print(f"{'总步数':<20} {std_steps:<15} {imp_steps:<15} {steps_diff:+}")
    
    # 平均奖励
    std_avg_reward = np.mean(standard_data['rewards']) if 'rewards' in standard_data else 0
    imp_avg_reward = np.mean(improved_data['rewards']) if 'rewards' in improved_data else 0
    reward_diff_pct = (imp_avg_reward - std_avg_reward) / abs(std_avg_reward) * 100 if std_avg_reward != 0 else float('inf')
    print(f"{'平均奖励':<20} {std_avg_reward:<15.4f} {imp_avg_reward:<15.4f} {reward_diff_pct:+.2f}%")
    
    # 最大距离
    std_max_dist = np.max(standard_data['distances']) if 'distances' in standard_data else 0
    imp_max_dist = np.max(improved_data['distances']) if 'distances' in improved_data else 0
    dist_diff_pct = (imp_max_dist - std_max_dist) / abs(std_max_dist) * 100 if std_max_dist != 0 else float('inf')
    print(f"{'最大距离':<20} {std_max_dist:<15.4f} {imp_max_dist:<15.4f} {dist_diff_pct:+.2f}%")
    
    # 如果有完成和失败数据，也比较一下
    if 'completed' in standard_data and 'completed' in improved_data and 'failed' in standard_data and 'failed' in improved_data:
        # 完成次数
        std_completed = standard_data['completed'][0]
        imp_completed = improved_data['completed'][0]
        print(f"{'完成次数':<20} {std_completed:<15} {imp_completed:<15} {imp_completed-std_completed:+}")
        
        # 失败次数
        std_failed = standard_data['failed'][0]
        imp_failed = improved_data['failed'][0]
        print(f"{'失败次数':<20} {std_failed:<15} {imp_failed:<15} {imp_failed-std_failed:+}")
        
        # 完成率
        std_success_rate = std_completed / (std_completed + std_failed) * 100 if (std_completed + std_failed) > 0 else 0
        imp_success_rate = imp_completed / (imp_completed + imp_failed) * 100 if (imp_completed + imp_failed) > 0 else 0
        print(f"{'完成率':<20} {std_success_rate:<15.2f}% {imp_success_rate:<15.2f}% {imp_success_rate-std_success_rate:+.2f}%")
    
    # 累积奖励
    std_cum_reward = np.sum(standard_data['rewards']) if 'rewards' in standard_data else 0
    imp_cum_reward = np.sum(improved_data['rewards']) if 'rewards' in improved_data else 0
    cum_reward_diff_pct = (imp_cum_reward - std_cum_reward) / abs(std_cum_reward) * 100 if std_cum_reward != 0 else float('inf')
    print(f"{'累积奖励':<20} {std_cum_reward:<15.4f} {imp_cum_reward:<15.4f} {cum_reward_diff_pct:+.2f}%")

def compare_weights(standard_path, improved_path, output_dir, prefix):
    """比较标准ERL和改进版ERL的权重分布"""
    # 加载数据
    standard_weights = load_data(standard_path)
    improved_weights = load_data(improved_path)
    
    if standard_weights is None or improved_weights is None:
        print("缺少权重数据文件，无法进行比较")
        return
    
    # 确保有左右权重数据
    if 'w_l' not in standard_weights or 'w_r' not in standard_weights or \
       'w_l' not in improved_weights or 'w_r' not in improved_weights:
        print("权重数据格式不正确")
        return
    
    # 获取权重
    std_w_l = standard_weights['w_l']
    std_w_r = standard_weights['w_r']
    imp_w_l = improved_weights['w_l']
    imp_w_r = improved_weights['w_r']
    
    # 绘制权重热图比较
    plt.figure(figsize=(15, 12))
    
    # 标准ERL左侧权重
    plt.subplot(2, 2, 1)
    plt.title('标准ERL左侧权重')
    plt.imshow(std_w_l, cmap='hot', interpolation='nearest')
    plt.colorbar()
    
    # 标准ERL右侧权重
    plt.subplot(2, 2, 2)
    plt.title('标准ERL右侧权重')
    plt.imshow(std_w_r, cmap='hot', interpolation='nearest')
    plt.colorbar()
    
    # 改进版ERL左侧权重
    plt.subplot(2, 2, 3)
    plt.title('改进版ERL左侧权重')
    plt.imshow(imp_w_l, cmap='hot', interpolation='nearest')
    plt.colorbar()
    
    # 改进版ERL右侧权重
    plt.subplot(2, 2, 4)
    plt.title('改进版ERL右侧权重')
    plt.imshow(imp_w_r, cmap='hot', interpolation='nearest')
    plt.colorbar()
    
    weights_heatmap_path = os.path.join(output_dir, f"{prefix}_weights_heatmap_comparison.png")
    plt.tight_layout()
    plt.savefig(weights_heatmap_path)
    print(f"权重热图已保存到 '{weights_heatmap_path}'")
    
    # 计算并打印权重统计信息
    print("\n权重统计比较:")
    print(f"{'统计量':<15} {'标准ERL左':<15} {'标准ERL右':<15} {'改进版ERL左':<15} {'改进版ERL右':<15}")
    print("-" * 75)
    
    stats = [
        ('均值', np.mean(std_w_l), np.mean(std_w_r), np.mean(imp_w_l), np.mean(imp_w_r)),
        ('标准差', np.std(std_w_l), np.std(std_w_r), np.std(imp_w_l), np.std(imp_w_r)),
        ('最小值', np.min(std_w_l), np.min(std_w_r), np.min(imp_w_l), np.min(imp_w_r)),
        ('最大值', np.max(std_w_l), np.max(std_w_r), np.max(imp_w_l), np.max(imp_w_r)),
        ('中位数', np.median(std_w_l), np.median(std_w_r), np.median(imp_w_l), np.median(imp_w_r))
    ]
    
    for name, std_l, std_r, imp_l, imp_r in stats:
        print(f"{name:<15} {std_l:<15.4f} {std_r:<15.4f} {imp_l:<15.4f} {imp_r:<15.4f}")
    
    # 计算权重分布的直方图
    plt.figure(figsize=(15, 10))
    
    # 左侧权重直方图
    plt.subplot(2, 1, 1)
    plt.title('左侧权重分布比较')
    plt.hist(std_w_l.flatten(), bins=30, alpha=0.5, label='标准ERL')
    plt.hist(imp_w_l.flatten(), bins=30, alpha=0.5, label='改进版ERL')
    plt.xlabel('权重值')
    plt.ylabel('频率')
    plt.legend()
    plt.grid(True)
    
    # 右侧权重直方图
    plt.subplot(2, 1, 2)
    plt.title('右侧权重分布比较')
    plt.hist(std_w_r.flatten(), bins=30, alpha=0.5, label='标准ERL')
    plt.hist(imp_w_r.flatten(), bins=30, alpha=0.5, label='改进版ERL')
    plt.xlabel('权重值')
    plt.ylabel('频率')
    plt.legend()
    plt.grid(True)
    
    weights_hist_path = os.path.join(output_dir, f"{prefix}_weights_histogram_comparison.png")
    plt.tight_layout()
    plt.savefig(weights_hist_path)
    print(f"权重分布直方图已保存到 '{weights_hist_path}'")

def main():
    parser = argparse.ArgumentParser(description='比较标准ERL与改进版ERL的性能')
    parser.add_argument('--training', action='store_true', help='比较训练性能')
    parser.add_argument('--performance', action='store_true', help='比较测试性能')
    parser.add_argument('--weights', action='store_true', help='比较权重分布')
    parser.add_argument('--all', action='store_true', help='进行所有比较')
    parser.add_argument('--standard-training', type=str, default='./data/erl_training_history.h5',
                        help='标准ERL训练历史文件路径')
    parser.add_argument('--improved-training', type=str, default='./data/improved_erl_training_history.h5',
                        help='改进版ERL训练历史文件路径')
    parser.add_argument('--standard-performance', type=str, default='./data/erl_performance_data.h5',
                        help='标准ERL性能数据文件路径')
    parser.add_argument('--improved-performance', type=str, default='./data/improved_erl_performance_data.h5',
                        help='改进版ERL性能数据文件路径')
    parser.add_argument('--standard-weights', type=str, default='./data/erl_final_weights.h5',
                        help='标准ERL权重文件路径')
    parser.add_argument('--improved-weights', type=str, default='./data/improved_erl_final_weights.h5',
                        help='改进版ERL权重文件路径')
    parser.add_argument('--output-dir', type=str, default='./data',
                        help='输出目录')
    parser.add_argument('--prefix', type=str, default='comparison',
                        help='输出文件前缀')
    
    args = parser.parse_args()
    
    # 默认进行所有比较
    if not (args.training or args.performance or args.weights):
        args.all = True
    
    # 确保输出目录存在
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        print(f"创建输出目录 '{args.output_dir}'")
    
    # 生成唯一前缀
    if args.prefix == 'comparison':
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        prefix = f"{args.prefix}_{timestamp}"
    else:
        prefix = args.prefix
    
    print(f"比较ID: {prefix}")
    
    if args.training or args.all:
        print("\n比较标准ERL与改进版ERL的训练性能...")
        print(f"标准ERL训练历史: {args.standard_training}")
        print(f"改进版ERL训练历史: {args.improved_training}")
        compare_training(args.standard_training, args.improved_training, args.output_dir, prefix)
    
    if args.performance or args.all:
        print("\n比较标准ERL与改进版ERL的测试性能...")
        print(f"标准ERL性能数据: {args.standard_performance}")
        print(f"改进版ERL性能数据: {args.improved_performance}")
        compare_performance(args.standard_performance, args.improved_performance, args.output_dir, prefix)
    
    if args.weights or args.all:
        print("\n比较标准ERL与改进版ERL的权重分布...")
        print(f"标准ERL权重: {args.standard_weights}")
        print(f"改进版ERL权重: {args.improved_weights}")
        compare_weights(args.standard_weights, args.improved_weights, args.output_dir, prefix)
    
    print("\n比较完成！所有结果已保存到目录: " + args.output_dir)
    print(f"文件前缀: {prefix}")

if __name__ == "__main__":
    main() 