"""
In this file, you should implement your trajectory generation class or function.
Your method must generate a smooth 3-axis trajectory (x(t), y(t), z(t)) that 
passes through all the previously computed path points. A positional deviation 
up to 0.1 m from each path point is allowed.

You should output the generated trajectory and visualize it. The figure must
contain three subplots showing x, y, and z, respectively, with time t (in seconds)
as the horizontal axis. Additionally, you must plot the original discrete path 
points on the same figure for comparison.

You are expected to write the implementation yourself. Do NOT copy or reuse any 
existing trajectory generation code from others. Avoid using external packages 
beyond general scientific libraries such as numpy, math, or scipy. If you decide 
to use additional packages, you must clearly explain the reason in your report.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

class TrajectoryGenerator:
    def __init__(self):
        pass

    def generate_trajectory(self, path, avg_speed=3.0):
        """
        生成平滑轨迹
        path: N x 3 numpy array
        avg_speed: m/s
        """
        if len(path) < 2:
            print("Path too short to generate trajectory.")
            return None, None

        # 1. 计算路点间距和时间分配
        points = np.array(path)
        diffs = np.diff(points, axis=0)
        dists = np.sqrt((diffs**2).sum(axis=1))
        
        # 防止重复点导致的除零错误
        dists = np.maximum(dists, 1e-6)
        
        cum_dist = np.concatenate(([0], np.cumsum(dists)))
        total_dist = cum_dist[-1]
        
        # 根据速度计算时间戳
        t_points = cum_dist / avg_speed
        
        # 2. 三次样条插值
        # bc_type='clamped' 强制起点和终点速度为0 (静止)
        try:
            cs_x = CubicSpline(t_points, points[:, 0], bc_type='clamped')
            cs_y = CubicSpline(t_points, points[:, 1], bc_type='clamped')
            cs_z = CubicSpline(t_points, points[:, 2], bc_type='clamped')
        except Exception as e:
            print(f"Spline generation failed: {e}")
            return None, None

        # 3. 生成密集轨迹点用于绘图和控制
        t_eval = np.linspace(0, t_points[-1], num=int(t_points[-1] * 20) + 50)
        
        traj_x = cs_x(t_eval)
        traj_y = cs_y(t_eval)
        traj_z = cs_z(t_eval)
        
        trajectory = np.vstack((traj_x, traj_y, traj_z)).T

        # 4. 可视化
        self.plot_trajectory(t_eval, traj_x, traj_y, traj_z, t_points, points)

        return t_eval, trajectory

    def plot_trajectory(self, t, x, y, z, path_t, path):
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8, 10), sharex=True)
        
        # X
        ax1.plot(t, x, 'r-', label='Trajectory X')
        ax1.scatter(path_t, path[:, 0], c='b', marker='o', label='Path Points')
        ax1.set_ylabel('X (m)')
        ax1.set_title('Trajectory Generation (Position vs Time)')
        ax1.legend()
        ax1.grid(True)
        
        # Y
        ax2.plot(t, y, 'g-', label='Trajectory Y')
        ax2.scatter(path_t, path[:, 1], c='b', marker='o')
        ax2.set_ylabel('Y (m)')
        ax2.grid(True)
        
        # Z
        ax3.plot(t, z, 'b-', label='Trajectory Z')
        ax3.scatter(path_t, path[:, 2], c='b', marker='o')
        ax3.set_ylabel('Z (m)')
        ax3.set_xlabel('Time (s)')
        ax3.grid(True)
        
        plt.tight_layout()
        plt.show()