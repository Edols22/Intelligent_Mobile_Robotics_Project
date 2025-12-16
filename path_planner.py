"""
In this file, you should implement your own path planning class or function.
Within your implementation, you may call `env.is_collide()` and `env.is_outside()`
to verify whether candidate path points collide with obstacles or exceed the
environment boundaries.

You are required to write the path planning algorithm by yourself. Copying or calling 
any existing path planning algorithms from others is strictly
prohibited. Please avoid using external packages beyond common Python libraries
such as `numpy`, `math`, or `scipy`. If you must use additional packages, you
must clearly explain the reason in your report.
"""
            
import numpy as np
import math
import random

class PathPlanner:
    def __init__(self, env):
        self.env = env
        # RRT 参数
        self.step_len = 1.0         # 每次生长的步长 (米)
        self.goal_sample_rate = 0.1 # 采样目标的概率 (10%)
        self.max_iter = 10000       # 最大迭代次数
        self.collision_check_step = 0.2 # 碰撞检测的细分步长

    class Node:
        def __init__(self, x, y, z):
            self.x = x
            self.y = y
            self.z = z
            self.parent = None

    def plan(self, start, goal):
        """
        使用 RRT (Rapidly-exploring Random Tree) 进行路径规划
        """
        start_node = self.Node(*start)
        goal_node = self.Node(*goal)
        
        node_list = [start_node]

        for i in range(self.max_iter):
            # 1. 采样一个随机点
            if random.random() > self.goal_sample_rate:
                rnd_point = [
                    random.uniform(0, self.env.env_width),
                    random.uniform(0, self.env.env_length),
                    random.uniform(0, self.env.env_height)
                ]
            else:
                rnd_point = [goal_node.x, goal_node.y, goal_node.z]

            # 2. 寻找树中距离采样点最近的节点
            nearest_ind = self.get_nearest_node_index(node_list, rnd_point)
            nearest_node = node_list[nearest_ind]

            # 3. 从最近节点向采样点延伸一步，产生新节点
            new_node = self.steer(nearest_node, rnd_point, self.step_len)

            # 4. 检测碰撞 (检查环境边界 + 障碍物)
            if not self.env.is_outside((new_node.x, new_node.y, new_node.z)) and \
               not self.check_segment_collision(nearest_node, new_node):
                
                node_list.append(new_node)

                # 5. 检查是否到达终点附近
                dx = new_node.x - goal_node.x
                dy = new_node.y - goal_node.y
                dz = new_node.z - goal_node.z
                dist_to_goal = math.sqrt(dx**2 + dy**2 + dz**2)

                if dist_to_goal <= self.step_len:
                    # 尝试直接连接终点
                    if not self.check_segment_collision(new_node, goal_node):
                        goal_node.parent = new_node
                        print(f"Goal Reached at iteration {i}!")
                        return self.generate_final_path(goal_node)

        print("Failed to find path (Max Iteration Reached)")
        return np.array([start, start]) # 返回防报错数据

    def steer(self, from_node, to_point, extend_length):
        """从 from_node 向 to_point 方向延伸 extend_length 距离"""
        new_node = self.Node(from_node.x, from_node.y, from_node.z)
        d, theta, phi = self.calc_distance_and_angle(new_node, to_point)

        new_node.x += extend_length * math.sin(phi) * math.cos(theta)
        new_node.y += extend_length * math.sin(phi) * math.sin(theta)
        new_node.z += extend_length * math.cos(phi)

        new_node.parent = from_node
        return new_node

    def get_nearest_node_index(self, node_list, rnd_point):
        """寻找最近节点的索引"""
        dlist = [(node.x - rnd_point[0])**2 + (node.y - rnd_point[1])**2 + (node.z - rnd_point[2])**2
                 for node in node_list]
        minind = dlist.index(min(dlist))
        return minind

    def check_segment_collision(self, node1, node2):
        """
        检查两点之间的线段是否碰撞。
        通过在线段上采样点来调用 env.is_collide
        """
        dist, _, _ = self.calc_distance_and_angle(node1, [node2.x, node2.y, node2.z])
        # 计算需要检查的采样点数量
        steps = int(dist / self.collision_check_step) + 1
        
        for i in range(steps + 1):
            t = i / steps
            x = node1.x * (1 - t) + node2.x * t
            y = node1.y * (1 - t) + node2.y * t
            z = node1.z * (1 - t) + node2.z * t
            
            if self.env.is_collide((x, y, z)):
                return True
        return False

    def calc_distance_and_angle(self, from_node, to_point):
        dx = to_point[0] - from_node.x
        dy = to_point[1] - from_node.y
        dz = to_point[2] - from_node.z
        d = math.sqrt(dx**2 + dy**2 + dz**2)
        
        # Spherical coordinates
        # theta: azimuth angle (xy plane)
        # phi: polar angle (from z axis)
        theta = math.atan2(dy, dx)
        phi = math.acos(dz / d) if d != 0 else 0
        
        return d, theta, phi

    def generate_final_path(self, goal_node):
        path = [[goal_node.x, goal_node.y, goal_node.z]]
        node = goal_node
        while node.parent is not None:
            node = node.parent
            path.append([node.x, node.y, node.z])
        
        path = path[::-1] # 反转
        
        # 路径平滑处理 (Pruning)
        return self.prune_path(path)

    def prune_path(self, path):
        """
        简单路径平滑：如果节点 i 和节点 i+2 之间无碰撞，则可以直接连接，跳过 i+1
        """
        if len(path) < 3:
            return np.array(path)
            
        pruned_path = [path[0]]
        current_idx = 0
        
        while current_idx < len(path) - 1:
            # 尝试尽可能向后寻找可见的节点
            for i in range(len(path) - 1, current_idx, -1):
                # 检查 current 到 path[i] 是否直线无碰撞
                n1 = self.Node(*pruned_path[-1])
                n2 = self.Node(*path[i])
                if not self.check_segment_collision(n1, n2):
                    # 只要找到最远的一个无碰撞点，就连接过去
                    pruned_path.append(path[i])
                    current_idx = i
                    break
            else:
                # 极端情况：如果连下一步都走不通（理论上RRT保证了连通性，这里是保险）
                current_idx += 1
                pruned_path.append(path[current_idx])
                
        return np.array(pruned_path)









