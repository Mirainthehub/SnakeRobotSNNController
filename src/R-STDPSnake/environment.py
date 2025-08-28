import sys
import rospy

import math
import time
import numpy as np
from scipy import interpolate
from operator import itemgetter

from std_msgs.msg import Int8MultiArray, Float32, Bool
from std_msgs.msg._Float32MultiArray import Float32MultiArray
from geometry_msgs.msg import Transform

from parameters import *
from numpy import short
from pkg_resources import add_activation_listener


"""
    This controller is based on RSTDP controller developed by @Clamesc https://github.com/clamesc
"""


class VrepEnvironment():
    def __init__(self):
        self.pos_data = np.array([0,0])
        self.distance = 0
        self.delta = 0
        self.dvs_data = np.array([0,0])
        
        """Proximity sensor numpy arrays of 2 doubles"""
        
        self.forward_proxy_data = np.zeros(2, np.double)
        self.left_proxy_data = np.zeros(2, np.double)
        self.right_proxy_data = np.zeros(2, np.double)
        self.midLeft_proxy_data = np.zeros(2, np.double)
        self.midRight_proxy_data = np.zeros(2, np.double)
#         self.left25_proxy_data = np.zeros(2, np.double)
#         self.right25_proxy_data = np.zeros(2, np.double)
#         self.left55_proxy_data = np.zeros(2, np.double)
#         self.right55_proxy_data = np.zeros(2, np.double)

        """ROS subscribers"""

        self.dvsSub = rospy.Subscriber('dvsData', Int8MultiArray, self.dvs_callback)
        self.posSub = rospy.Subscriber('transformData', Transform, self.pos_callback)
        self.forwardProxySub = rospy.Subscriber('forwardProxyData', Float32MultiArray, self.forward_proxy_callback)
        self.leftProxySub = rospy.Subscriber('leftProxyData', Float32MultiArray, self.left_proxy_callback)
        self.rightProxySub = rospy.Subscriber('rightProxyData', Float32MultiArray, self.right_proxy_callback)
        self.midLeftProxySub = rospy.Subscriber('midLeftProxyData', Float32MultiArray, self.midLeft_proxy_callback) 
        self.midRightProxySub = rospy.Subscriber('midRightProxyData', Float32MultiArray, self.midRight_proxy_callback)
        self.collisionSub = rospy.Subscriber('collision', Bool, self.collision_cb)
        self.simStoppedSub = rospy.Subscriber('simStopped', Bool, self.simStopped_cb)
#         self.left25ProxySub = rospy.Subscriber('left25ProxyData', Float32MultiArray, self.left25_proxy_callback)
#         self.right25ProxySub = rospy.Subscriber('right25ProxyData', Float32MultiArray, self.right25_proxy_callback)
#         self.left55ProxySub = rospy.Subscriber('left55ProxyData', Float32MultiArray, self.left55_proxy_callback) 
#         self.right55ProxySub = rospy.Subscriber('right55ProxyData', Float32MultiArray, self.right55_proxy_callback)
        
        """ROS publishers"""

        self.radiusPub = rospy.Publisher('radius', Float32, queue_size=1)
        self.directionPub = rospy.Publisher('direction', Bool, queue_size=None)
        self.reset_pub = rospy.Publisher('resetRobot', Bool, queue_size=None)
        rospy.init_node('dvs_controller')
        self.rate = rospy.Rate(rate)

        self.steps = 0
        self.radius_pre = radius_max
        self.radius_buffer = 0
        self.turn_pre = 0.
        self.collisionInSim = False
        self.simStopped = False
        self.resize_factor = [dvs_resolution[0]//resolution[0], dvs_resolution[1]//resolution[1]]
        
        # 添加调试变量
        self.total_reset_count = 0  # 总重置次数
        self.total_sim_stopped_count = 0  # 总模拟暂停次数
        self.total_collision_count = 0  # 总碰撞次数
        self.consecutive_sim_stopped = 0  # 连续模拟暂停次数
        self.successful_resume_count = 0  # 成功恢复模拟的次数
        self.failed_resume_count = 0  # 恢复模拟失败的次数
        self.action_history = []  # 存储最近的动作历史
        
        print("[环境初始化] 环境已初始化完成")

    def dvs_callback(self, msg):
        self.dvs_data = msg.data
        return
    
    """
        Unused:    Performs distance traveled calculations and saves distance, position and distance delta
    """
    
    def pos_callback(self, msg):
        pos_temp = np.array([msg.translation.x, msg.translation.y])
        self.delta = np.linalg.norm(pos_temp - self.pos_data)
        self.distance += self.delta
        self.pos_data = pos_temp
        return

    """
        Proximity sensors callbacks.
        If sensor does not encounter anything, set distance data to maximum sensing distance
    """

    def forward_proxy_callback(self, msg):
        self.forward_proxy_data[0] = msg.data[0]
        if msg.data[0] > 0:
            self.forward_proxy_data[1] = msg.data[1]
        else:
            self.forward_proxy_data[1] = 1.0
        return
    
    def left_proxy_callback(self, msg):
        self.left_proxy_data[0] = msg.data[0]
        if msg.data[0] > 0:
            self.left_proxy_data[1] = msg.data[1]
        else:
            self.left_proxy_data[1] = 1.5
        return
    
    def right_proxy_callback(self, msg):
        self.right_proxy_data[0] = msg.data[0]
        if msg.data[0] > 0:
            self.right_proxy_data[1] = msg.data[1]
        else:
            self.right_proxy_data[1] = 1.5
        return
    
    def midLeft_proxy_callback(self, msg):
        self.midLeft_proxy_data[0] = msg.data[0]
        if msg.data[0] > 0:
            self.midLeft_proxy_data[1] = msg.data[1]
        else:
            self.midLeft_proxy_data[1] = 1.1
        return
     
    def midRight_proxy_callback(self, msg):
        self.midRight_proxy_data[0] = msg.data[0]
        if msg.data[0] > 0:
            self.midRight_proxy_data[1] = msg.data[1]
        else:
            self.midRight_proxy_data[1] = 1.1
        return
#     
#     def left25_proxy_callback(self, msg):
#         if msg.data[0] > 0:
#             self.left25_proxy_data[0] = msg.data[0]
#             self.left25_proxy_data[1] = msg.data[1]
#             u = self.left25_proxy_data[1]
#         else:
#             u = 6.4
#         return
#     
#     def right25_proxy_callback(self, msg):
#         if msg.data[0] > 0:
#             self.right25_proxy_data[0] = msg.data[0]
#             self.right25_proxy_data[1] = msg.data[1]
#             u = self.right25_proxy_data[1]
#         else:
#             u = 6.4
#         return
#     
#     def left55_proxy_callback(self, msg):
#         if msg.data[0] > 0:
#             self.left55_proxy_data[0] = msg.data[0]
#             self.left55_proxy_data[1] = msg.data[1]
#             u = self.left55_proxy_data[1]
#         else:
#             u = 6.4
#         return
#     
#     def right55_proxy_callback(self, msg):
#         if msg.data[0] > 0:
#             self.right55_proxy_data[0] = msg.data[0]
#             self.right55_proxy_data[1] = msg.data[1]
#             u = self.right55_proxy_data[1]
#         else:
#             u = 6.4
#         return

    def simStopped_cb(self, msg):
        """处理模拟暂停回调"""
        previous_state = self.simStopped
        current_time = time.time()
        self.simStopped = msg.data
        
        # 如果从运行状态变为暂停状态，记录下来
        if not previous_state and self.simStopped:
            self.total_sim_stopped_count += 1
            self.consecutive_sim_stopped += 1
            print(f"[暂停检测] 警告: 检测到V-REP模拟暂停 (第{self.total_sim_stopped_count}次, 连续{self.consecutive_sim_stopped}次)")
            print(f"[暂停检测] 当前步数={self.steps}, 累计移动距离={self.distance:.2f}")
            print(f"[暂停检测] 模拟状态: 碰撞={self.collisionInSim}, 转弯半径={self.radius_pre:.2f}")
            
            # 如果是首次检测到暂停，尝试自动恢复
            self.attempt_resume()
        elif previous_state and not self.simStopped:
            # 如果从暂停状态变为运行状态，记录恢复事件
            print(f"[暂停恢复] 模拟已自动从暂停状态恢复运行")
            self.consecutive_sim_stopped = 0  # 重置连续暂停计数
    
    def attempt_resume(self):
        """尝试恢复暂停的模拟"""
        if self.simStopped:
            resume_start_time = time.time()
            print(f"[恢复尝试] 尝试恢复暂停的模拟... (第{self.total_sim_stopped_count}次暂停)")
            
            # 记录恢复前的状态
            pre_resume_collision = self.collisionInSim
            pre_resume_steps = self.steps
            
            # 发送重置信号
            self.reset_pub.publish(Bool(True))
            time.sleep(0.5)
            
            # 如果还是暂停状态，尝试进一步操作
            if self.simStopped:
                print(f"[恢复尝试] 首次恢复尝试失败，进行第二次尝试...")
                self.reset_pub.publish(Bool(True))
                time.sleep(1.0)
                
                # 如果第二次尝试后仍然暂停，尝试第三次
                if self.simStopped:
                    print(f"[恢复尝试] 第二次恢复尝试失败，进行第三次尝试...")
                    # 尝试先设置一个小的转弯半径，再重置
                    self.radiusPub.publish(50.0)
                    time.sleep(0.2)
                    self.reset_pub.publish(Bool(True))
                    time.sleep(1.5)
            
            # 检查恢复是否成功
            resume_end_time = time.time()
            resume_duration = resume_end_time - resume_start_time
            
            if not self.simStopped:
                self.successful_resume_count += 1
                print(f"[恢复成功] 模拟成功恢复 (用时: {resume_duration:.2f}秒)")
                print(f"[恢复成功] 恢复前后状态对比: 碰撞={pre_resume_collision}->{self.collisionInSim}, 步数={pre_resume_steps}->{self.steps}")
            else:
                self.failed_resume_count += 1
                print(f"[恢复失败] 警告: 自动恢复模拟失败 (尝试用时: {resume_duration:.2f}秒), 可能需要手动干预")
                print(f"[恢复失败] 累计尝试恢复次数: 成功={self.successful_resume_count}, 失败={self.failed_resume_count}")
                
                # 严重暂停情况的详细诊断
                if self.consecutive_sim_stopped >= 3:
                    print(f"[严重警告] 连续{self.consecutive_sim_stopped}次检测到模拟暂停，可能存在严重问题")
                    print(f"[严重警告] 最后几个动作: {self.action_history[-5:] if len(self.action_history) >= 5 else self.action_history}")
                    print(f"[严重警告] 可能是代际转换过程中的问题，建议检查训练脚本中的代际转换逻辑")

    def collision_cb(self, msg):
        """处理碰撞回调"""
        previous_collision = self.collisionInSim
        self.collisionInSim = msg.data
        
        # 当检测到碰撞时，记录日志
        if not previous_collision and self.collisionInSim:
            self.total_collision_count += 1
            print(f"[碰撞检测] 检测到蛇机器人碰撞 (第{self.total_collision_count}次)")
            print(f"[碰撞检测] 碰撞时状态: 步数={self.steps}, 累计移动距离={self.distance:.2f}")
            print(f"[碰撞检测] 最后几个动作: {self.action_history[-5:] if len(self.action_history) >= 5 else self.action_history}")
            
            # 检查碰撞时是否同时模拟暂停
            if self.simStopped:
                print(f"[碰撞检测] 警告: 碰撞发生时模拟同时处于暂停状态!")

    def reset(self):
        """重置环境
        - 设置初始转弯半径
        - 重置碰撞和距离记录
        - 发送重置信号到V-REP
        
        返回: 初始状态和额外信息
        """
        self.total_reset_count += 1
        reset_start_time = time.time()
        print(f"\n[环境重置] 正在重置环境... (第{self.total_reset_count}次)")
        print(f"[环境重置] 重置前状态: 步数={self.steps}, 模拟暂停={self.simStopped}, 碰撞={self.collisionInSim}")
        print(f"[环境重置] 累计统计: 暂停={self.total_sim_stopped_count}次, 碰撞={self.total_collision_count}次")
        
        # 记录重置前的模拟状态用于调试
        was_stopped = self.simStopped
        was_collision = self.collisionInSim

        print("*********正在初始化重置环境参数中*********")
        
        # 设置初始参数
        self.radiusPub.publish(100.)
        self.radius_pre = 100.
        self.distance = 0.
        self.steps = 0
        self.collisionInSim = False
        
        # 清空动作历史
        self.action_history = []
        
        print("*********已经清空动作历史*********")

        # 发送重置信号
        print(f"[环境重置] 发送重置信号...")
        self.reset_pub.publish(Bool(True))
        
        # 等待足够时间确保重置完成
        print("正在重置冷却时间。。。。。。")
        time.sleep(3.5)
        
        # 检查重置后的状态
        reset_duration = time.time() - reset_start_time
        
        # 详细的重置状态报告
        print(f"[环境重置] 重置完成 (用时: {reset_duration:.2f}秒)")
        print(f"[环境重置] 重置后状态: 模拟暂停={self.simStopped}, 碰撞={self.collisionInSim}")
        
        if was_stopped and not self.simStopped:
            print(f"[环境重置] 模拟已从暂停状态恢复正常运行")
            self.consecutive_sim_stopped = 0  # 重置连续暂停计数
        elif self.simStopped:
            print(f"[环境重置] 警告: 重置后模拟仍处于暂停状态")
            # 如果重置后仍然暂停，再尝试一次
            self.attempt_resume()
            
            # 如果两次尝试后仍然暂停，给出严重警告
            if self.simStopped:
                print(f"[环境重置] 严重警告: 多次尝试后模拟仍处于暂停状态，这可能会影响代际转换!")
                print(f"[环境重置] 建议: 可能需要修改训练脚本，在代际之间添加更长的等待时间或额外检查")
        
        if was_collision and not self.collisionInSim:
            print(f"[环境重置] 碰撞状态已重置")
        
        print(f"[环境重置] 返回初始状态...")
        return np.zeros((resolution[0],resolution[1]),dtype=int), 0., 0., 0., 0.

    """
        1. Calculate radius
        2. Publish radius
        3. Calculate reward and state
        4. If collision occured, reset
        5. If training is over, save data
    """

    def step(self, n_l, n_r):
        """执行一步动作，返回下一个状态和奖励
        参数:
            n_l (float): 左侧电机的动作值 (0-100)
            n_r (float): 右侧电机的动作值 (0-100)
            
        返回:
            s: 下一个状态
            r: 奖励
            rc: 碰撞奖励
            t: 是否终止
            steps: 当前步数
            simStopped: 模拟是否暂停
            distance: 移动距离
            d_l: 左侧距离
            d_r: 右侧距离
        """
        
        self.steps += 1
        t = False

        # 记录动作，用于调试
        self.action_history.append((n_l, n_r))
        if len(self.action_history) > 20:  # 只保留最近20个动作
            self.action_history = self.action_history[-20:]
        
        # 每100步打印一次状态信息
        if self.steps % 100 == 0 or self.steps == 1:
            print(f"[步骤{self.steps}] 环境状态: 模拟暂停={self.simStopped}, 碰撞={self.collisionInSim}, 移动距离={self.distance:.2f}")
        
        # 检查模拟是否已暂停
        if self.simStopped:
            print(f"[步骤警告] step()调用时检测到模拟已暂停 (步数={self.steps})")
            print(f"[步骤警告] 动作值: n_l={n_l:.2f}, n_r={n_r:.2f}, 差值={abs(n_r-n_l):.2f}")
            print(f"[步骤警告] 最后几个动作: {self.action_history[-5:] if len(self.action_history) >= 5 else self.action_history}")
            s = np.zeros((resolution[0],resolution[1]),dtype=int)
            return s, 0.0, 0.0, True, self.steps, self.simStopped, self.distance, 0.0, 0.0

        # 计算转弯半径
        self.radius_pre = n_r - n_l
        
        # 动作差异过小警告
        if abs(n_r - n_l) < 5.0 and self.steps % 10 == 0:
            print(f"[动作警告] 动作差异过小: n_l={n_l:.2f}, n_r={n_r:.2f}, 差值={abs(n_r-n_l):.2f} (可能导致蛇不转弯)")
        
        if (self.steps % 5 != 0):
            self.radius_buffer = self.radius_buffer + self.radius_pre
        else:
            self.radius_pre = self.radius_buffer/5.0
            self.radius_buffer = 0

        if self.radius_pre == 0:
            self.radius_pre = radius_max
        self.radiusPub.publish(self.radius_pre)
        self.rate.sleep()

        rc = 0.0
        """Change this to select a different reward function"""
        r, d_l, d_r = self.getApproxCenterDistanceReward()
        s = self.getState()
        
        # 检查模拟是否在执行动作后暂停
        if self.simStopped:
            print(f"[步骤错误] 在执行动作后模拟暂停 (步数={self.steps})")
            print(f"[步骤错误] 动作值: n_l={n_l:.2f}, n_r={n_r:.2f}, 差值={abs(n_r-n_l):.2f}")
            print(f"[步骤错误] 这可能是代际转换过程中的问题，建议检查训练脚本中的等待和重置逻辑")
            return s, r, rc, t, self.steps, self.simStopped, self.distance, d_l, d_r
        
        # 检查碰撞
        if self.collisionInSim:
            print(f"[步骤碰撞] 检测到碰撞触发重置 (步数={self.steps}, 移动距离={self.distance:.2f})")
            print(f"[步骤碰撞] 碰撞前动作: n_l={n_l:.2f}, n_r={n_r:.2f}, 差值={abs(n_r-n_l):.2f}")
            self.steps = 0
            t = True
            self.reset()
            return s, r, rc, t, self.steps, self.simStopped, self.distance, d_l, d_r
        
        # 奖励异常值检测
        if abs(r) > 10.0:
            print(f"[奖励警告] 检测到异常奖励值: {r:.4f} (步数={self.steps})")
            print(f"[奖励警告] 动作值: n_l={n_l:.2f}, n_r={n_r:.2f}, 左距离={d_l:.2f}, 右距离={d_r:.2f}")
        
        return s, r, rc, t, self.steps, self.simStopped, self.distance, d_l, d_r

    """
        Approximates center by projecting outter left and right sensor distance on 
        presumed x plane.
    """

    def getApproxCenterDistanceReward(self):
#         interpolateLeft = []
#         interpolateRight = []
# 
#         interpolateLeft.append((0.0, self.forward_proxy_data[1]))
#         interpolateLeft.append((math.cos(math.pi / 3) * self.left55_proxy_data[1], math.sin(math.pi / 3) * self.left55_proxy_data[1]))
#         interpolateLeft.append((math.cos(math.pi / 4) * self.midLeft_proxy_data[1], math.sin(math.pi / 4) * self.midLeft_proxy_data[1]))
#         interpolateLeft.append((math.cos(math.pi / 6) * self.left25_proxy_data[1], math.sin(math.pi / 6) * self.left25_proxy_data[1]))
#         interpolateLeft.append((self.left_proxy_data[1], 0))
#         
#         interpolateRight.append((0.0, self.forward_proxy_data[1]))
#         interpolateRight.append((math.cos(math.pi / 3) * self.right55_proxy_data[1], math.sin(math.pi / 3) * self.right55_proxy_data[1]))
#         interpolateRight.append((math.cos(math.pi / 4) * self.midRight_proxy_data[1], math.sin(math.pi / 4) * self.midRight_proxy_data[1]))
#         interpolateRight.append((math.cos(math.pi / 6) * self.right25_proxy_data[1], math.sin(math.pi / 6) * self.right25_proxy_data[1]))
#         interpolateRight.append((self.right_proxy_data[1], 0))
# 
#         leftx, lefty = zip(*sorted(interpolateLeft, key=itemgetter(0)))
#         rightx, righty = zip(*sorted(interpolateRight, key=itemgetter(0)))
#         
#         leftSplines = interpolate.InterpolatedUnivariateSpline(leftx, lefty)
#         rightSplines = interpolate.InterpolatedUnivariateSpline(rightx, righty)
#         
#         areaLeft = leftSplines.integral(0, max(leftx))
#         areaRight = rightSplines.integral(0, max(rightx))

        #r = max(self.left_proxy_data[1], self.right_proxy_data[1])
        
        r = 0.0
#         shortestWhisker = min(self.left_proxy_data[1], self.right_proxy_data[1])
#         
#         r = (shortestWhisker + 3) / ((shortestWhisker ** 3) + 1) - 0.45  
        

        distanceLeft = self.left_proxy_data[1] * math.cos(0.872665)
        distanceRight = self.right_proxy_data[1] * math.cos(0.872665)
        
        r = (((distanceRight + distanceLeft) / 2) - distanceLeft) ** 3
        
        return r, distanceLeft, distanceRight
    
    """Calculates reward based on triangle area between sensed distances
                   Does not operate on center assumption
    """
    
    def getAreaBasedReward(self):
#         leftSectorArea = (1 ** 2) * (0.87266) / 2.0
#         rightSectorArea = (1 ** 2) * (0.87266) / 2.0
#         
#         leftTriangle = 0.5 * 1.0 * 1.5 * math.sin(0.87266)
#         rightTriangle = 0.5 * 1.0 * 1.5 * math.sin(0.87266)
#         leftBaseTriangle = 0.5 * self.left_proxy_data[1]  * distanceLeft * math.cos(0.698132)
#         rightBaseTriangle = 0.5 * self.right_proxy_data[1] * distanceRight * math.cos(0.698132)
#         
#         inverseLeftArea = leftTriangle - leftOutterTriangleArea - leftInnerTriangleArea
#         inverseRightArea = rightTriangle - rightOutterTriangleArea - rightInnerTriangleArea
        r = 0.0
        
        leftOutterTriangleArea = 0.5 * self.left_proxy_data[1] * self.midLeft_proxy_data[1] * math.sin(0.43633) 
        leftInnerTriangleArea = 0.5 * self.forward_proxy_data[1] * self.midLeft_proxy_data[1] * math.sin(0.43633)
        
        rightOutterTriangleArea = 0.5 * self.right_proxy_data[1] * self.midRight_proxy_data[1] * math.sin(0.43633) 
        rightInnerTriangleArea = 0.5 * self.forward_proxy_data[1] * self.midRight_proxy_data[1] * math.sin(0.43633)
        
        leftArea = leftOutterTriangleArea + leftInnerTriangleArea
        rightArea = rightOutterTriangleArea + rightInnerTriangleArea
        
        r = (rightArea - leftArea) ** 3

        return r, leftArea, rightArea
    """Unused: clipping to 0 - 1.0 interval for interpolation"""
    
    def clip(self, n):
        return max(0.0, min(n, 1.0))

    """Rescale dvs resolution to defined in params, credit to @Clamesc"""
    
    def getState(self):
        new_state = np.zeros((resolution[0],resolution[1]),dtype=int)
        for i in range(len(self.dvs_data)//2):
            try:
                if crop_bottom <= self.dvs_data[i*2+1] < (dvs_resolution[1]-crop_top):
                    idx = ((self.dvs_data[i*2])//self.resize_factor[0], (self.dvs_data[i*2+1]-crop_bottom)//self.resize_factor[1])
                    new_state[idx] += 1
            except:
                pass
        return new_state