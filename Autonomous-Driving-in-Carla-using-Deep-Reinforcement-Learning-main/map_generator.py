#!/usr/bin/env python
"""
CARLA地图生成器
基于CARLA官方API生成Town02高质量地图背景
"""

import os
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from simulation.connection import carla, ClientConnection

class CarlaMapGenerator:
    def __init__(self, town_name='Town02', image_size=(2048, 2048)):
        self.town_name = town_name
        self.image_size = image_size
        self.cache_dir = 'maps'
        os.makedirs(self.cache_dir, exist_ok=True)
        
    def generate_town_map(self):
        """生成Town地图和边界信息"""
        client = None
        world = None
        try:
            # 连接CARLA
            client_conn = ClientConnection(self.town_name)
            client, world = client_conn.setup()
            
            town_map = world.get_map()
            print(f"Generating map for {self.town_name}...")
            
            # 获取所有waypoints来确定地图边界
            waypoints = town_map.generate_waypoints(2.0)
            
            if not waypoints:
                print("No waypoints found! Using default bounds.")
                map_bounds = {
                    'min_x': -200, 'max_x': 200,
                    'min_y': -200, 'max_y': 200
                }
            else:
                x_coords = [wp.transform.location.x for wp in waypoints]
                y_coords = [wp.transform.location.y for wp in waypoints]
                
                # 计算地图边界（添加50m缓冲区）
                map_bounds = {
                    'min_x': min(x_coords) - 50,
                    'max_x': max(x_coords) + 50,
                    'min_y': min(y_coords) - 50,
                    'max_y': max(y_coords) + 50
                }
            
            print(f"Map bounds: {map_bounds}")
            
            # 生成地图图像（简化版，使用matplotlib绘制道路）
            map_image = self._create_map_image(waypoints, map_bounds)
            
            # 保存地图图像和边界信息
            map_path = os.path.join(self.cache_dir, f'{self.town_name}_map.png')
            bounds_path = os.path.join(self.cache_dir, f'{self.town_name}_bounds.json')
            
            plt.imsave(map_path, map_image, cmap='gray')
            
            with open(bounds_path, 'w') as f:
                json.dump(map_bounds, f)
            
            print(f"Map saved: {map_path}")
            print(f"Bounds saved: {bounds_path}")
            
            return map_image, map_bounds
            
        except Exception as e:
            print(f"Error generating map: {e}")
            # 返回默认空白地图
            return self._create_default_map()
        
        finally:
            # 确保资源清理
            try:
                if world is not None:
                    # 清理所有actors（避免资源泄露）
                    actors = world.get_actors()
                    if actors:
                        client.apply_batch([carla.command.DestroyActor(actor.id) for actor in actors if actor.is_alive])
                    time.sleep(0.5)  # 等待清理完成
            except Exception as cleanup_error:
                print(f"Warning: Cleanup error in map generator: {cleanup_error}")
    
    def _create_map_image(self, waypoints, map_bounds):
        """基于waypoints创建地图图像"""
        width, height = self.image_size
        
        # 创建空白图像 (白色背景)
        map_image = np.ones((height, width, 3), dtype=np.uint8) * 255
        
        # 计算缩放比例
        map_width = map_bounds['max_x'] - map_bounds['min_x']
        map_height = map_bounds['max_y'] - map_bounds['min_y']
        
        x_scale = width / map_width
        y_scale = height / map_height
        
        # 绘制道路waypoints
        for wp in waypoints:
            x = wp.transform.location.x
            y = wp.transform.location.y
            
            # 转换为图像坐标
            pixel_x = int((x - map_bounds['min_x']) * x_scale)
            pixel_y = int(height - (y - map_bounds['min_y']) * y_scale)
            
            # 确保坐标在图像范围内
            if 0 <= pixel_x < width and 0 <= pixel_y < height:
                # 绘制道路点 (灰色)
                radius = 3
                for dx in range(-radius, radius + 1):
                    for dy in range(-radius, radius + 1):
                        px, py = pixel_x + dx, pixel_y + dy
                        if 0 <= px < width and 0 <= py < height:
                            if dx*dx + dy*dy <= radius*radius:
                                map_image[py, px] = [150, 150, 150]  # 灰色道路
        
        return map_image
    
    def _create_default_map(self):
        """创建默认空白地图"""
        width, height = self.image_size
        map_image = np.ones((height, width, 3), dtype=np.uint8) * 240  # 浅灰色背景
        
        map_bounds = {
            'min_x': -200, 'max_x': 200,
            'min_y': -200, 'max_y': 200
        }
        
        return map_image, map_bounds
    
    def get_or_create_map(self):
        """获取或创建地图（带缓存）"""
        map_path = os.path.join(self.cache_dir, f'{self.town_name}_map.png')
        bounds_path = os.path.join(self.cache_dir, f'{self.town_name}_bounds.json')
        
        if os.path.exists(map_path) and os.path.exists(bounds_path):
            print(f"Loading cached map: {map_path}")
            map_image = plt.imread(map_path)
            
            with open(bounds_path, 'r') as f:
                map_bounds = json.load(f)
            
            return map_image, map_bounds
        else:
            print(f"Generating new map for {self.town_name}...")
            return self.generate_town_map()

def main():
    """测试地图生成"""
    generator = CarlaMapGenerator('Town02')
    map_image, map_bounds = generator.get_or_create_map()
    
    print(f"Map bounds: {map_bounds}")
    print(f"Map image shape: {map_image.shape}")
    print("Map generation completed!")

if __name__ == '__main__':
    main()