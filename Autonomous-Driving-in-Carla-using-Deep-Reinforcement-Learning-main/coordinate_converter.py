#!/usr/bin/env python
"""
坐标转换工具
CARLA世界坐标系与图片像素坐标系的转换
"""

import numpy as np

class CoordinateConverter:
    def __init__(self, map_bounds, image_size):
        """
        初始化坐标转换器
        
        Args:
            map_bounds: 地图边界字典 {'min_x', 'max_x', 'min_y', 'max_y'}
            image_size: 图片尺寸元组 (width, height)
        """
        self.map_bounds = map_bounds
        self.image_width, self.image_height = image_size
        
        # 计算缩放比例
        map_width = map_bounds['max_x'] - map_bounds['min_x']
        map_height = map_bounds['max_y'] - map_bounds['min_y']
        
        self.x_scale = self.image_width / map_width
        self.y_scale = self.image_height / map_height
        
        print(f"Coordinate converter initialized:")
        print(f"  Map bounds: {map_bounds}")
        print(f"  Image size: {image_size}")
        print(f"  Scale factors: x={self.x_scale:.2f}, y={self.y_scale:.2f}")
    
    def world_to_pixel(self, x, y):
        """
        将CARLA世界坐标转换为图片像素坐标
        
        Args:
            x, y: CARLA世界坐标
            
        Returns:
            tuple: (pixel_x, pixel_y) 图片像素坐标
        """
        # CARLA世界坐标 -> 图片像素坐标
        pixel_x = (x - self.map_bounds['min_x']) * self.x_scale
        # Y轴需要翻转（CARLA Y轴向上，图片Y轴向下）
        pixel_y = self.image_height - (y - self.map_bounds['min_y']) * self.y_scale
        
        return int(pixel_x), int(pixel_y)
    
    def pixel_to_world(self, pixel_x, pixel_y):
        """
        将图片像素坐标转换为CARLA世界坐标
        
        Args:
            pixel_x, pixel_y: 图片像素坐标
            
        Returns:
            tuple: (x, y) CARLA世界坐标
        """
        # 图片像素坐标 -> CARLA世界坐标
        x = pixel_x / self.x_scale + self.map_bounds['min_x']
        y = (self.image_height - pixel_y) / self.y_scale + self.map_bounds['min_y']
        
        return float(x), float(y)
    
    def world_to_matplotlib(self, x, y):
        """
        将CARLA世界坐标转换为matplotlib坐标（用于绘图）
        
        Args:
            x, y: CARLA世界坐标
            
        Returns:
            tuple: (plot_x, plot_y) matplotlib坐标
        """
        # matplotlib使用的是世界坐标，只需要确保在边界内
        return float(x), float(y)
    
    def is_in_bounds(self, x, y):
        """
        检查坐标是否在地图边界内
        
        Args:
            x, y: CARLA世界坐标
            
        Returns:
            bool: 是否在边界内
        """
        return (self.map_bounds['min_x'] <= x <= self.map_bounds['max_x'] and
                self.map_bounds['min_y'] <= y <= self.map_bounds['max_y'])
    
    def batch_world_to_pixel(self, x_coords, y_coords):
        """
        批量转换世界坐标到像素坐标
        
        Args:
            x_coords: x坐标列表
            y_coords: y坐标列表
            
        Returns:
            tuple: (pixel_x_list, pixel_y_list)
        """
        x_coords = np.array(x_coords)
        y_coords = np.array(y_coords)
        
        pixel_x = ((x_coords - self.map_bounds['min_x']) * self.x_scale).astype(int)
        pixel_y = (self.image_height - (y_coords - self.map_bounds['min_y']) * self.y_scale).astype(int)
        
        return pixel_x.tolist(), pixel_y.tolist()
    
    def get_image_extent(self):
        """
        获取用于matplotlib imshow的extent参数
        
        Returns:
            list: [left, right, bottom, top] 边界坐标
        """
        return [
            self.map_bounds['min_x'],
            self.map_bounds['max_x'], 
            self.map_bounds['min_y'],
            self.map_bounds['max_y']
        ]

def test_converter():
    """测试坐标转换功能"""
    # 示例地图边界和图片尺寸
    map_bounds = {
        'min_x': -200, 'max_x': 200,
        'min_y': -150, 'max_y': 150
    }
    image_size = (1024, 768)
    
    converter = CoordinateConverter(map_bounds, image_size)
    
    # 测试几个关键点
    test_points = [
        (0, 0),      # 中心点
        (-200, -150), # 左下角
        (200, 150),   # 右上角
        (100, -50),   # 任意点
    ]
    
    print("\n坐标转换测试:")
    for world_x, world_y in test_points:
        pixel_x, pixel_y = converter.world_to_pixel(world_x, world_y)
        back_x, back_y = converter.pixel_to_world(pixel_x, pixel_y)
        
        print(f"世界坐标 ({world_x:6.1f}, {world_y:6.1f}) -> "
              f"像素坐标 ({pixel_x:4d}, {pixel_y:4d}) -> "
              f"还原坐标 ({back_x:6.1f}, {back_y:6.1f})")

if __name__ == '__main__':
    test_converter()