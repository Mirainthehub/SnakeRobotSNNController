# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
import h5py
import os
import argparse
import time
import json
from environment import *
from improved_erl_framework import ImprovedERL_SNN

def log_environment_state(env, prefix=""):
    """记录环境当前状态的辅助函数"""
    state_info = {
        "simStopped": env.simStopped,
        "collisionInSim": env.collisionInSim,
        "steps": env.steps,
        "distance": env.distance,
        "radius_pre": env.radius_pre,
        "sim_stopped_count": env.total_sim_stopped_count,
        "collision_count": env.total_collision_count,
        "reset_count": env.total_reset_count
    }
    
    status_str = f"{prefix} 环境状态: "
    status_str += f"simStopped={state_info['simStopped']}, "
    status_str += f"collisionInSim={state_info['collisionInSim']}, "
    status_str += f"steps={state_info['steps']}, "
    status_str += f"distance={state_info['distance']:.2f}, "
    status_str += f"radius_pre={state_info['radius_pre']:.2f}"
    
    stats_str = f"{prefix} 累计统计: "
    stats_str += f"模拟暂停={state_info['sim_stopped_count']}次, "
    stats_str += f"碰撞={state_info['collision_count']}次, "
    stats_str += f"重置={state_info['reset_count']}次"
    
    print(status_str)
    print(stats_str)
    
    return state_info

def handle_generation_transition(env, generation, first_gen_weights=None):
    """处理世代之间的转换，特别关注第一代到第二代的转换"""
    print(f"\n[代际转换] 从第 {generation+1} 代到第 {generation+2} 代...")
    
    # 记录转换前的环境状态
    pre_state = log_environment_state(env, "[代际转换]")
    
    # 特别处理第一代到第二代的转换
    if generation == 0:  # 第一代结束，准备第二代
        print(f"[关键转换] 第一代到第二代的关键转换点")
        
        # 1. 先进行重置
        print(f"[关键转换] 执行首次重置...")
        s, r, rc, areaLeft, areaRight = env.reset()
        time.sleep(2.0)  # 等待足够长时间确保重置完成
        
        # 2. 检查重置后的状态
        mid_state = log_environment_state(env, "[关键转换]")
        
        # 3. 如果仍然暂停，多次尝试恢复
        if env.simStopped:
            print(f"[关键转换] 第一次重置后模拟仍然暂停，尝试恢复...")
            for i in range(3):
                resume_success = env.attempt_resume()
                if resume_success:
                    print(f"[关键转换] 第 {i+1} 次恢复尝试成功!")
                    break
                time.sleep(1.0)  # 在尝试之间等待
            
            # 4. 最终状态检查
            final_state = log_environment_state(env, "[关键转换]")
            
            if env.simStopped:
                print(f"[关键转换] 严重警告: 多次尝试后模拟仍然暂停!")
                if first_gen_weights is not None:
                    print(f"[关键转换] 将使用第一代的最佳权重作为紧急恢复措施")
                    return True, first_gen_weights  # 返回暂停状态和权重
                return True, None  # 返回暂停状态
        
        print(f"[关键转换] 第一代到第二代转换完成")
        return env.simStopped, None  # 返回当前模拟状态
    
    else:  # 其他代际转换
        # 标准重置
        if env.simStopped or env.collisionInSim:
            print(f"[代际转换] 检测到异常状态，重置环境...")
            s, r, rc, areaLeft, areaRight = env.reset()
            time.sleep(1.0)  # 常规等待
        
        return env.simStopped, None  # 返回当前模拟状态

def main():
    # 命令行参数解析
    parser = argparse.ArgumentParser(description='改进版ERL-SNN训练脚本')
    parser.add_argument('--population-size', type=int, default=8,
                        help='种群大小 (默认: 8)')
    parser.add_argument('--generations', type=int, default=20,
                        help='训练代数 (默认: 20)')
    parser.add_argument('--mutation-rate', type=float, default=0.05,
                        help='初始突变率 (默认: 0.05)')
    parser.add_argument('--crossover-rate', type=float, default=0.7,
                        help='初始交叉率 (默认: 0.7)')
    parser.add_argument('--network-type', type=str, default='arm', choices=['arm', 'mrm', 'cpg'],
                        help='网络类型 (arm, mrm, cpg) (默认: arm)')
    parser.add_argument('--rl-updates', type=int, default=2,
                        help='每代强化学习更新次数 (默认: 2)')
    parser.add_argument('--max-episodes', type=int, default=2,
                        help='评估时的最大回合数 (默认: 2)')
    parser.add_argument('--max-steps', type=int, default=300,
                        help='每回合的最大步数 (默认: 300)')
    parser.add_argument('--no-adaptive', action='store_true',
                        help='禁用自适应参数')
    parser.add_argument('--output-dir', type=str, default='./data',
                        help='输出目录')
    parser.add_argument('--checkpoint-interval', type=int, default=5,
                        help='保存检查点的间隔代数 (默认: 5)')
    parser.add_argument('--save-prefix', type=str, default='improved_erl',
                        help='保存文件的前缀')
    parser.add_argument('--load-weights', type=str, default=None,
                        help='从指定路径加载已训练的权重')
    
    args = parser.parse_args()
    
    # 确保输出目录存在
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
        print(f"创建输出目录 '{args.output_dir}'")
    
    # 创建运行时间戳作为唯一标识
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    run_id = f"{args.save_prefix}_{timestamp}"
    print(f"运行ID: {run_id}")
    
    print("开始改进版ERL-SNN训练...")
    print(f"参数配置:")
    print(f"  种群大小: {args.population_size}")
    print(f"  训练代数: {args.generations}")
    print(f"  初始突变率: {args.mutation_rate}")
    print(f"  初始交叉率: {args.crossover_rate}")
    print(f"  网络类型: {args.network_type}")
    print(f"  每代RL更新: {args.rl_updates}")
    print(f"  最大回合数: {args.max_episodes}")
    print(f"  每回合最大步数: {args.max_steps}")
    print(f"  自适应参数: {not args.no_adaptive}")
    
    # 创建环境
    print("\n[环境初始化] 创建V-REP环境...")
    env = VrepEnvironment()
    print("[环境初始化] V-REP环境创建完成")
    
    # 记录初始环境状态
    print("[环境初始化] 初始环境状态:")
    initial_state = log_environment_state(env, "[环境初始化]")
    
    # 创建改进的ERL-SNN框架
    print("\n[框架初始化] 创建改进版ERL-SNN框架...")
    erl = ImprovedERL_SNN(
        population_size=args.population_size,
        init_mutation_rate=args.mutation_rate,
        init_crossover_rate=args.crossover_rate,
        network_type=args.network_type,
        adaptive_params=not args.no_adaptive,
        max_episodes=args.max_episodes,
        max_steps_per_episode=args.max_steps
    )
    print("[框架初始化] 改进版ERL-SNN框架创建完成")
    
    # 如果指定了权重文件，则加载
    if args.load_weights and os.path.exists(args.load_weights):
        print(f"[权重加载] 从 {args.load_weights} 加载预训练权重")
        erl.load_weights(args.load_weights)
    
    try:
        # 训练开始时间
        start_time = time.time()
        
        # 存储第一代的最佳权重以备恢复使用
        first_gen_best_weights = None
        
        for generation in range(args.generations):
            gen_start_time = time.time()
            print(f"\n[世代 {generation+1}/{args.generations}] {'='*30}")
            
            # 第一代使用特别的评估参数 - 更少的回合和步骤以减少负担
            if generation == 0:
                actual_episodes = max(1, args.max_episodes - 1)  # 减少第一代的回合数
                actual_max_steps = args.max_steps // 2  # 减少第一代的步数
                print(f"[世代1特殊处理] 使用较短的评估 (回合数={actual_episodes}, 步数={actual_max_steps})")
                # 临时修改评估参数
                orig_episodes = erl.max_episodes
                orig_steps = erl.max_steps_per_episode
                erl.max_episodes = actual_episodes
                erl.max_steps_per_episode = actual_max_steps
            
            # 评估当前种群
            print(f"[世代 {generation+1}] 开始评估种群...")
            fitness_scores = erl.evaluate_population(env)
            elite_idx = np.argmax(fitness_scores)
            
            # 如果是第一代，保存最佳个体的权重用于可能的恢复
            if generation == 0:
                print(f"[世代1] 保存第一代最佳个体的权重作为恢复备份")
                # 获取最佳个体的权重
                _, _, w_l, w_r = erl.population[elite_idx].simulate(
                    np.zeros((resolution[0], resolution[1])), 0, 0, 0, 0, True
                )
                first_gen_best_weights = (w_l.copy(), w_r.copy())
                
                # 恢复原始评估参数
                erl.max_episodes = orig_episodes
                erl.max_steps_per_episode = orig_steps
                print(f"[世代1] 恢复正常评估参数 (回合数={erl.max_episodes}, 步数={erl.max_steps_per_episode})")
            
            # 打印当前状态
            print(f"[世代 {generation+1}] 评估完成")
            print(f"[世代 {generation+1}] 本代最佳适应度: {fitness_scores[elite_idx]:.4f}, 平均适应度: {np.mean(fitness_scores):.4f}")
            
            # 对精英个体进行强化学习更新
            actual_updates = args.rl_updates
            print(f"[世代 {generation+1}] 进行 {actual_updates} 次RL更新")
            for i in range(actual_updates):
                erl.rl_update(elite_idx)
            
            # 处理从当前代到下一代的转换
            sim_still_paused, recovery_weights = handle_generation_transition(env, generation, first_gen_best_weights)
            
            # 如果转换后模拟仍然暂停，采取紧急措施
            if sim_still_paused and generation == 0:  # 特别处理第一代到第二代
                print(f"[紧急措施] 在第一代到第二代转换后，模拟仍然暂停")
                
                if recovery_weights is not None:
                    print(f"[紧急措施] 将第一代最佳权重应用到所有个体")
                    w_l, w_r = recovery_weights
                    # 将最佳权重应用到所有个体
                    for ind in erl.population:
                        ind.set_weights(w_l.copy(), w_r.copy())
                    
                    print(f"[紧急措施] 完成权重恢复，将继续训练")
            
            # 生成新一代种群
            print(f"[世代 {generation+1}] 生成第 {generation+2} 代种群...")
            erl.generate_offspring()
            
            # 如果有检查点间隔，保存中间结果
            if ((generation + 1) % args.checkpoint_interval == 0 or 
                generation == args.generations - 1):
                
                # 保存检查点
                checkpoint_path = os.path.join(args.output_dir, 
                                              f"{run_id}_checkpoint_gen_{generation+1}.h5")
                erl.save_best_weights(checkpoint_path, use_historical_best=True)
                print(f"[检查点] 已保存第 {generation+1} 代检查点到 {checkpoint_path}")
            
            # 计算本代训练时间
            gen_duration = time.time() - gen_start_time
            print(f"[世代 {generation+1}] 完成，用时: {gen_duration:.2f} 秒")
        
        # 训练结束时间和持续时间
        end_time = time.time()
        duration = end_time - start_time
        hours, remainder = divmod(duration, 3600)
        minutes, seconds = divmod(remainder, 60)
        print(f"\n[训练完成] 总时间: {int(hours)}小时 {int(minutes)}分钟 {seconds:.2f}秒")
        
        # 记录最终环境状态
        print("\n[训练完成] 最终环境状态:")
        final_state = log_environment_state(env, "[训练完成]")
        
        # 保存最终结果 - 使用历史最佳权重
        weights_path = os.path.join(args.output_dir, f"{run_id}_final_weights.h5")
        erl.save_best_weights(weights_path, use_historical_best=True)
        
        # 保存训练历史
        history_path = os.path.join(args.output_dir, f"{run_id}_training_history.h5")
        erl.save_training_history(history_path)
        
        # 保存性能图
        performance_path = os.path.join(args.output_dir, f"{run_id}_performance.png")
        erl.plot_training_performance(save_path=performance_path)
        
        if erl.adaptive_params:
            params_path = os.path.join(args.output_dir, f"{run_id}_adaptive_params.png")
            erl.plot_adaptive_parameters(save_path=params_path)
        
        print("\n训练完成!")
        print(f"最终模型已保存到: {weights_path}")
        print(f"训练历史已保存到: {history_path}")
        print(f"性能图已保存到: {performance_path}")
        
    except KeyboardInterrupt:
        print("\n训练被用户中断!")
        # 保存中断时的权重
        interrupted_path = os.path.join(args.output_dir, f"{run_id}_interrupted_weights.h5")
        erl.save_best_weights(interrupted_path, use_historical_best=True)
        print(f"中断时的最佳权重已保存到: {interrupted_path}")
        
    except Exception as e:
        print(f"\n训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
        
        # 尝试保存当前状态
        try:
            error_path = os.path.join(args.output_dir, f"{run_id}_error_weights.h5")
            erl.save_best_weights(error_path, use_historical_best=True)
            print(f"错误发生时的最佳权重已保存到: {error_path}")
        except:
            print("无法保存错误状态")

if __name__ == "__main__":
    main()