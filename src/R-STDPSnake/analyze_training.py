import h5py
import numpy as np
import matplotlib.pyplot as plt

# 读取训练数据
h5f = h5py.File('./data/rstdp_training_data.h5', 'r')
w_l = np.array(h5f['w_l'], dtype=float)
w_r = np.array(h5f['w_r'], dtype=float)
w_i = np.array(h5f['w_i'], dtype=int)
reward_i = np.array(h5f['reward_i'], dtype=float)
steps_i = np.array(h5f['steps_i'], dtype=int)
e_i = np.array(h5f['e_i'], dtype=int)
h5f.close()

# 绘制奖励随时间变化图
plt.figure(figsize=(10, 6))
plt.plot(w_i, reward_i)
plt.xlabel('Iteration')
plt.ylabel('Reward')
plt.title('Reward vs. Iteration')
plt.grid(True)
plt.savefig('reward_vs_iteration.png')

# 绘制权重热图
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.imshow(w_l[-1], cmap='hot', interpolation='nearest')
plt.colorbar()
plt.title('Final Left Weights')

plt.subplot(1, 2, 2)
plt.imshow(w_r[-1], cmap='hot', interpolation='nearest')
plt.colorbar()
plt.title('Final Right Weights')
plt.savefig('final_weights.png')

# 绘制碰撞分布图
plt.figure(figsize=(10, 6))
# 计算相邻碰撞之间的距离
collision_distances = np.diff(e_i)
plt.hist(collision_distances, bins=30)
plt.xlabel('Iterations Between Collisions')
plt.ylabel('Frequency')
plt.title('Distribution of Iterations Between Collisions')
plt.grid(True)
plt.savefig('collision_distribution.png')

print(f"分析完成！结果保存为图片文件。")
print(f"共有 {len(w_i)} 个训练样本点")
print(f"共发生 {len(e_i)} 次碰撞")
print(f"平均每 {np.mean(collision_distances):.2f} 次迭代发生一次碰撞")
print(f"最终平均奖励: {np.mean(reward_i[-10:]):.4f}") 