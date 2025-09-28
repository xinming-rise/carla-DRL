#!/usr/bin/env python
"""
轨迹可视化器
将轨迹数据叠加到CARLA地图背景上，生成论文风格的轨迹图
"""

import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from map_generator import CarlaMapGenerator
from coordinate_converter import CoordinateConverter

class TrajectoryVisualizer:
    def __init__(self, town_name='Town02', figure_size=(16, 12)):
        self.town_name = town_name
        self.figure_size = figure_size
        
        # 初始化地图生成器并获取地图
        self.map_generator = CarlaMapGenerator(town_name)
        self.map_image, self.map_bounds = self.map_generator.get_or_create_map()
        
        # 初始化坐标转换器
        self.converter = CoordinateConverter(
            self.map_bounds, 
            (self.map_image.shape[1], self.map_image.shape[0])
        )
        
        # 创建输出目录
        self.output_dir = f'trajectory_plots/{town_name}'
        os.makedirs(self.output_dir, exist_ok=True)
        
        print(f"TrajectoryVisualizer initialized for {town_name}")
    
    def plot_single_trajectory(self, trajectory_data, episode_num, save_path=None, total_reward=None):
        """
        绘制单个episode的轨迹
        
        Args:
            trajectory_data: 轨迹数据列表，每个元素包含 {'x', 'y', ...}
            episode_num: episode编号
            save_path: 保存路径（可选）
            total_reward: 总奖励（可选）
        """
        if not trajectory_data:
            print(f"No trajectory data for episode {episode_num}")
            return
        
        fig, ax = plt.subplots(figsize=self.figure_size, dpi=100)
        
        # 显示地图背景
        extent = self.converter.get_image_extent()
        ax.imshow(self.map_image, extent=extent, origin='lower', alpha=0.8, cmap='gray')
        
        # 提取轨迹坐标
        x_coords = [point['x'] for point in trajectory_data]
        y_coords = [point['y'] for point in trajectory_data]
        
        # 绘制轨迹线（蓝色粗线）
        ax.plot(x_coords, y_coords, 'b-', linewidth=3, alpha=0.9, label='Vehicle Path', zorder=5)
        
        # 起点（绿色圆点）
        if len(x_coords) > 0:
            ax.plot(x_coords[0], y_coords[0], 'go', markersize=15, 
                   markeredgecolor='darkgreen', markeredgewidth=2, 
                   label='Start', zorder=6)
        
        # 终点（红色圆点）
        if len(x_coords) > 1:
            ax.plot(x_coords[-1], y_coords[-1], 'ro', markersize=15,
                   markeredgecolor='darkred', markeredgewidth=2,
                   label='End', zorder=6)
        
        # 设置图表属性
        title = f'{self.town_name} - Episode {episode_num} Trajectory'
        if total_reward is not None:
            title += f' (Reward: {total_reward:.2f})'
        
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('X Position (m)', fontsize=14)
        ax.set_ylabel('Y Position (m)', fontsize=14)
        
        # 设置坐标轴范围
        ax.set_xlim(self.map_bounds['min_x'], self.map_bounds['max_x'])
        ax.set_ylim(self.map_bounds['min_y'], self.map_bounds['max_y'])
        
        # 添加网格
        ax.grid(True, alpha=0.3, zorder=1)
        
        # 添加图例
        ax.legend(loc='upper right', fontsize=12, framealpha=0.9)
        
        # 设置纵横比为相等
        ax.set_aspect('equal', adjustable='box')
        
        # 保存图片
        if save_path is None:
            save_path = os.path.join(self.output_dir, f'{self.town_name}_episode_{episode_num}.png')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Trajectory saved: {save_path}")
        
        plt.close()
        return save_path
    
    def plot_multiple_trajectories(self, trajectories, save_path=None, title_suffix=""):
        """
        绘制多个轨迹的对比图
        
        Args:
            trajectories: 轨迹列表，每个元素包含轨迹数据
            save_path: 保存路径
            title_suffix: 标题后缀
        """
        if not trajectories:
            print("No trajectories to plot")
            return
        
        fig, ax = plt.subplots(figsize=self.figure_size, dpi=100)
        
        # 显示地图背景
        extent = self.converter.get_image_extent()
        ax.imshow(self.map_image, extent=extent, origin='lower', alpha=0.6, cmap='gray')
        
        # 为每个轨迹分配颜色
        colors = plt.cm.viridis(np.linspace(0, 1, len(trajectories)))
        
        # 绘制所有轨迹
        for i, traj in enumerate(trajectories):
            trajectory_data = traj['trajectory']
            episode_num = traj.get('episode', i)
            
            if not trajectory_data:
                continue
            
            x_coords = [point['x'] for point in trajectory_data]
            y_coords = [point['y'] for point in trajectory_data]
            
            # 透明度随训练进度增加
            alpha = 0.4 + 0.6 * (i / len(trajectories))
            
            ax.plot(x_coords, y_coords, color=colors[i], linewidth=2.5,
                   alpha=alpha, label=f'Episode {episode_num}', zorder=3)
        
        # 高亮第一个和最后一个轨迹
        if len(trajectories) >= 2:
            # 第一个轨迹（早期）
            first_traj = trajectories[0]['trajectory']
            if first_traj:
                x_coords = [p['x'] for p in first_traj]
                y_coords = [p['y'] for p in first_traj]
                ax.plot(x_coords, y_coords, 'r-', linewidth=4, alpha=0.8,
                       label=f'Early (Ep {trajectories[0].get("episode", 0)})', zorder=4)
            
            # 最后一个轨迹（后期）  
            last_traj = trajectories[-1]['trajectory']
            if last_traj:
                x_coords = [p['x'] for p in last_traj]
                y_coords = [p['y'] for p in last_traj]
                ax.plot(x_coords, y_coords, 'g-', linewidth=4, alpha=0.8,
                       label=f'Late (Ep {trajectories[-1].get("episode", len(trajectories)-1)})', zorder=4)
        
        # 设置图表属性
        title = f'{self.town_name} - Training Trajectories'
        if title_suffix:
            title += f' {title_suffix}'
        
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('X Position (m)', fontsize=14)
        ax.set_ylabel('Y Position (m)', fontsize=14)
        
        # 设置坐标轴范围
        ax.set_xlim(self.map_bounds['min_x'], self.map_bounds['max_x'])
        ax.set_ylim(self.map_bounds['min_y'], self.map_bounds['max_y'])
        
        # 添加网格
        ax.grid(True, alpha=0.3, zorder=1)
        
        # 添加图例（只显示重要的）
        handles, labels = ax.get_legend_handles_labels()
        # 只保留早期、后期轨迹的图例
        important_handles = []
        important_labels = []
        for handle, label in zip(handles, labels):
            if 'Early' in label or 'Late' in label:
                important_handles.append(handle)
                important_labels.append(label)
        
        if important_handles:
            ax.legend(important_handles, important_labels, loc='upper right', 
                     fontsize=12, framealpha=0.9)
        
        # 设置纵横比
        ax.set_aspect('equal', adjustable='box')
        
        # 保存图片
        if save_path is None:
            save_path = os.path.join(self.output_dir, f'{self.town_name}_multiple_trajectories.png')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Multiple trajectories saved: {save_path}")
        
        plt.close()
        return save_path
    
    def create_training_summary(self, trajectories, save_path=None):
        """
        创建训练总结图（包含轨迹和性能指标）
        
        Args:
            trajectories: 轨迹列表
            save_path: 保存路径
        """
        if not trajectories:
            print("No trajectories for summary")
            return
        
        fig = plt.figure(figsize=(20, 12))
        
        # 创建子图布局
        gs = fig.add_gridspec(2, 2, height_ratios=[3, 1], width_ratios=[2, 1])
        
        # 主轨迹图
        ax_main = fig.add_subplot(gs[0, :])
        
        # 显示地图背景
        extent = self.converter.get_image_extent()
        ax_main.imshow(self.map_image, extent=extent, origin='lower', alpha=0.6, cmap='gray')
        
        # 绘制选定的轨迹
        selected_indices = [0, len(trajectories)//2, -1] if len(trajectories) > 2 else [0, -1]
        colors = ['red', 'orange', 'green']
        labels = ['Early', 'Middle', 'Late'] if len(trajectories) > 2 else ['Early', 'Late']
        
        for i, idx in enumerate(selected_indices):
            if idx >= len(trajectories):
                continue
                
            traj = trajectories[idx]
            trajectory_data = traj['trajectory']
            
            if not trajectory_data:
                continue
            
            x_coords = [p['x'] for p in trajectory_data]
            y_coords = [p['y'] for p in trajectory_data]
            
            ax_main.plot(x_coords, y_coords, color=colors[i], linewidth=3,
                        alpha=0.9, label=f'{labels[i]} (Ep {traj.get("episode", idx)})')
        
        ax_main.set_title(f'{self.town_name} - Training Progress Summary', fontsize=16, fontweight='bold')
        ax_main.set_xlabel('X Position (m)', fontsize=12)
        ax_main.set_ylabel('Y Position (m)', fontsize=12)
        ax_main.grid(True, alpha=0.3)
        ax_main.legend(fontsize=12)
        ax_main.set_aspect('equal', adjustable='box')
        
        # 奖励进度图
        ax_reward = fig.add_subplot(gs[1, 0])
        episodes = [t.get('episode', i) for i, t in enumerate(trajectories)]
        rewards = [t.get('total_reward', 0) for t in trajectories]
        
        ax_reward.plot(episodes, rewards, 'bo-', linewidth=2, markersize=4)
        ax_reward.set_title('Training Reward Progress', fontsize=14)
        ax_reward.set_xlabel('Episode', fontsize=12)
        ax_reward.set_ylabel('Total Reward', fontsize=12)
        ax_reward.grid(True, alpha=0.3)
        
        # 轨迹长度图
        ax_steps = fig.add_subplot(gs[1, 1])
        steps = [t.get('steps', len(t.get('trajectory', []))) for t in trajectories]
        
        ax_steps.plot(episodes, steps, 'mo-', linewidth=2, markersize=4)
        ax_steps.set_title('Episode Length Progress', fontsize=14)
        ax_steps.set_xlabel('Episode', fontsize=12)
        ax_steps.set_ylabel('Steps', fontsize=12)
        ax_steps.grid(True, alpha=0.3)
        
        # 保存图片
        if save_path is None:
            save_path = os.path.join(self.output_dir, f'{self.town_name}_training_summary.png')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"Training summary saved: {save_path}")
        
        plt.close()
        return save_path

def main():
    """测试轨迹可视化功能"""
    # 创建模拟轨迹数据
    test_trajectory = [
        {'x': 0, 'y': 0, 'velocity': 10},
        {'x': 10, 'y': 5, 'velocity': 15},
        {'x': 25, 'y': 10, 'velocity': 20},
        {'x': 50, 'y': 15, 'velocity': 18},
        {'x': 80, 'y': 20, 'velocity': 22},
    ]
    
    visualizer = TrajectoryVisualizer('Town02')
    
    # 测试单个轨迹绘制
    visualizer.plot_single_trajectory(test_trajectory, 1, total_reward=25.5)
    
    print("Trajectory visualization test completed!")

if __name__ == '__main__':
    main()