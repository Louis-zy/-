# -*- coding: utf-8 -*-
"""
蓝宝石光纤黑体腔温度传感器 - 高温测试系统
启动入口

基于普朗克黑体辐射定律与外推法
实现 500°C ~ 3000°C+ 超高温实时测量与显示
"""

import sys
import os

# 确保模块路径正确
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from main_window import MainWindow


def main():
    # Windows下处理控制台编码问题
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

    print('=' * 60)
    print('  蓝宝石光纤黑体腔温度传感器 - 高温测试系统 V1.0')
    print('  基于普朗克黑体辐射定律与外推法')
    print('  测温范围: 500°C ~ 3000°C+')
    print('=' * 60)
    print()
    print('系统说明:')
    print('  - Tp: 膜层内侧实测温度 (传感器直接测量)')
    print('  - Tg: 外推外侧高温 (>1200°C时自动启用外推法)')
    print('  - 外推法: 基于一维瞬态导热模型反算膜层外侧真实温度')
    print('  - 核心公式: M(l,T) = e*C1*l^-5 / [exp(C2/(l*T)) - 1]')
    print()
    print('测试场景:')
    print('  1. 稳态升温 - 模拟标准升温测试流程')
    print('  2. 快速瞬态 - 模拟火箭发动机点火瞬态')
    print('  3. 热循环   - 模拟周期温度波动')
    print('  4. 发动机启动 - 模拟航空发动机启动曲线')
    print('  5. 工业炉窑 - 模拟工业炉温控曲线')
    print()
    print('启动GUI界面...')

    app = MainWindow()
    app.run()


if __name__ == '__main__':
    main()
