# -*- coding: utf-8 -*-
"""
蓝宝石光纤黑体腔温度传感器 - 数据采集模拟模块
模拟传感器数据生成、多种测试场景、噪声模型
"""

import numpy as np
import time
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional
from enum import Enum

from sensor_model import (
    params, planck_spectral_radiance, radiance_to_voltage,
    extrapolate_temperature, extrapolate_temperature_2nd_order,
    celsius_to_kelvin, kelvin_to_celsius
)


class TestScenario(Enum):
    """测试场景枚举"""
    STEADY_HEATING = "稳态升温"        # 缓慢稳定升温
    RAPID_TRANSIENT = "快速瞬态"       # 火箭发动机启动瞬态
    CYCLIC_THERMAL = "热循环"          # 周期温度波动
    ENGINE_STARTUP = "发动机启动"      # 模拟航空发动机启动
    FURNACE_PROFILE = "工业炉窑"       # 高温炉温曲线
    CUSTOM = "自定义"                  # 自定义温度曲线


@dataclass
class DataPoint:
    """单次测量数据点"""
    timestamp: float           # 相对时间 (s)
    Tp_kelvin: float           # 膜层内侧温度 (K)
    Tp_celsius: float          # 膜层内侧温度 (°C)
    Tg_kelvin: float           # 外推外侧温度 (K)
    Tg_celsius: float          # 外推外侧温度 (°C)
    voltage: float             # 探测器电压 (V)
    radiance: float            # 辐射出射度
    confidence: float          # 外推置信度
    is_extrapolated: bool      # 是否启用外推


class DataAcquisition:
    """
    数据采集器 - 模拟蓝宝石光纤黑体腔传感器信号采集
    """

    def __init__(self, sample_rate: float = 100.0):
        """
        参数:
            sample_rate: 采样率 (Hz)
        """
        self.sample_rate = sample_rate
        self.dt = 1.0 / sample_rate

        # 数据缓冲区（环形）
        self.buffer_size = int(sample_rate * 300)  # 默认保存5分钟数据
        self.data_buffer = deque(maxlen=self.buffer_size)
        self.time_elapsed = 0.0

        # 采集状态
        self.is_running = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # 当前场景
        self.current_scenario = TestScenario.STEADY_HEATING
        self._scenario_generator = None
        self._scenario_args = {}

        # 外推法历史数据（用于二阶外推）
        self._Tp_history = deque(maxlen=3)

        # 噪声参数
        self.noise_level = 0.005       # 基础噪声水平 (相对值)
        self.drift_rate = 0.0          # 漂移速率

        # 回调函数
        self.on_data_callback: Optional[Callable] = None
        self.on_status_callback: Optional[Callable] = None

        # 统计信息
        self.statistics = {
            'total_samples': 0,
            'max_Tp': 0.0,
            'max_Tg': 0.0,
            'min_Tp': float('inf'),
            'start_time': 0.0,
        }

    def set_scenario(self, scenario: TestScenario, **kwargs):
        """设置测试场景"""
        self.current_scenario = scenario
        self._scenario_args = kwargs
        self._scenario_generator = self._get_scenario_generator(scenario)

    def _get_scenario_generator(self, scenario: TestScenario):
        """获取场景的温度生成函数"""

        # 场景参数
        T_ambient = celsius_to_kelvin(25.0)    # 环境温度 25°C
        T_max = celsius_to_kelvin(2500.0)      # 最高温度 2500°C

        def steady_heating(t):
            """稳态升温：从室温线性升至1800°C，保持，再降温"""
            T_steady = celsius_to_kelvin(1800.0)
            T_low = celsius_to_kelvin(500.0)
            if t < 10:
                # 初始稳定
                return T_ambient
            elif t < 110:
                # 线性升温 500°C -> 1800°C (100s)
                progress = (t - 10) / 100.0
                return T_low + (T_steady - T_low) * progress
            elif t < 160:
                # 保持高温
                return T_steady + 5 * np.sin((t - 110) * 0.5)
            elif t < 200:
                # 降温
                progress = (t - 160) / 40.0
                return T_steady - (T_steady - T_low) * progress
            else:
                # 保温
                return T_low

        def rapid_transient(t):
            """快速瞬态：模拟火箭发动机点火 (ms级升温)"""
            T_peak = celsius_to_kelvin(2800.0)
            if t < 5:
                return T_ambient
            elif t < 5.05:
                # 100ms内从室温跳变到2800°C
                progress = (t - 5) / 0.05
                return T_ambient + (T_peak - T_ambient) * progress
            elif t < 5.5:
                # 保持高温
                return T_peak + 10 * np.random.randn()
            elif t < 8:
                # 快速降温
                progress = (t - 5.5) / 2.5
                return T_peak - (T_peak - celsius_to_kelvin(800.0)) * progress
            else:
                return celsius_to_kelvin(800.0)

        def cyclic_thermal(t):
            """热循环：周期温度波动"""
            T_center = celsius_to_kelvin(1200.0)
            T_amplitude = 600.0
            period = 30.0  # 30秒一个周期
            return T_center + T_amplitude * np.sin(2 * np.pi * t / period)

        def engine_startup(t):
            """航空发动机启动曲线"""
            if t < 3:
                return T_ambient
            elif t < 8:
                # 点火阶段
                progress = (t - 3) / 5.0
                return T_ambient + (celsius_to_kelvin(1000.0) - T_ambient) * progress
            elif t < 20:
                # 加速升温
                progress = (t - 8) / 12.0
                T_current = celsius_to_kelvin(1000.0)
                T_target = celsius_to_kelvin(2200.0)
                return T_current + (T_target - T_current) * progress
            elif t < 40:
                # 稳定运行(有小幅波动)
                T_stable = celsius_to_kelvin(2200.0)
                return T_stable + 15 * np.sin(2 * np.pi * t * 0.3) + 5 * np.random.randn()
            elif t < 55:
                # 减速降温
                progress = (t - 40) / 15.0
                return celsius_to_kelvin(2200.0) - 1200 * progress
            else:
                return celsius_to_kelvin(800.0)

        def furnace_profile(t):
            """工业炉窑温度曲线"""
            if t < 5:
                return celsius_to_kelvin(300.0)
            elif t < 30:
                # 预热
                progress = (t - 5) / 25.0
                return celsius_to_kelvin(300.0 + 1200.0 * progress)
            elif t < 60:
                # 恒温区
                T = celsius_to_kelvin(1500.0)
                return T + 8 * np.sin(2 * np.pi * t * 0.1)
            elif t < 90:
                # 二次升温
                progress = (t - 60) / 30.0
                return celsius_to_kelvin(1500.0 + 400.0 * progress)
            elif t < 120:
                # 保温
                return celsius_to_kelvin(1900.0) + 3 * np.random.randn()
            elif t < 150:
                # 缓慢降温
                progress = (t - 120) / 30.0
                return celsius_to_kelvin(1900.0 - 1400.0 * progress)
            else:
                return celsius_to_kelvin(300.0)

        scenario_map = {
            TestScenario.STEADY_HEATING: steady_heating,
            TestScenario.RAPID_TRANSIENT: rapid_transient,
            TestScenario.CYCLIC_THERMAL: cyclic_thermal,
            TestScenario.ENGINE_STARTUP: engine_startup,
            TestScenario.FURNACE_PROFILE: furnace_profile,
        }
        return scenario_map.get(scenario, steady_heating)

    def _generate_true_temperature(self, t: float) -> float:
        """生成真实温度（模拟黑体腔外侧实际温度）"""
        if self._scenario_generator is None:
            self._scenario_generator = self._get_scenario_generator(self.current_scenario)
        return self._scenario_generator(t)

    def _add_sensor_noise(self, value: float, temperature: float) -> float:
        """添加传感器噪声"""
        # 温度相关的噪声（高温下噪声增大）
        temp_factor = temperature / 2000.0
        noise_std = self.noise_level * temp_factor
        noise = np.random.normal(0, noise_std)
        # 低频漂移
        drift = self.drift_rate * self.time_elapsed
        return value * (1.0 + noise) + drift

    def _simulate_measurement(self, Tg_true: float) -> DataPoint:
        """
        模拟传感器测量过程：
        1. 外侧真实温度 Tg_true
        2. 通过膜层热传导得到内侧温度 Tp
        3. Tp 处产生黑体辐射
        4. 辐射经光纤传输到达探测器
        5. 探测器输出电压信号
        6. 信号处理得到 Tp 测量值
        7. 外推法得到 Tg 估计值
        """
        # 膜层热延迟：内侧温度落后于外侧
        # 使用一阶滞后模型：τ · dTp/dt + Tp = Tg
        tau_thermal = params.coating_thickness ** 2 / (2 * params.thermal_diffusivity)

        # 获取上一个Tp用于差分
        prev_Tp = self._Tp_history[-1] if self._Tp_history else Tg_true

        # 一阶离散化
        alpha_dt = self.dt / tau_thermal
        alpha_dt = min(alpha_dt, 0.99)  # 稳定性约束
        Tp_true = prev_Tp + alpha_dt * (Tg_true - prev_Tp)

        self._Tp_history.append(Tp_true)

        # 加入测量噪声
        Tp_measured = self._add_sensor_noise(Tp_true, Tp_true)

        # 计算辐射信号
        radiance = planck_spectral_radiance(params.wavelength, Tp_measured, params.emissivity)
        voltage = radiance_to_voltage(radiance)

        # 外推法反算外侧温度
        need_extrapolation = kelvin_to_celsius(Tp_measured) > 1200.0

        if need_extrapolation and len(self._Tp_history) >= 3:
            # 使用二阶外推法
            Tp_now = self._Tp_history[-1]
            Tp_prev = self._Tp_history[-2]
            Tp_prev2 = self._Tp_history[-3]
            Tg_estimated, confidence = extrapolate_temperature_2nd_order(
                Tp_now, Tp_prev, Tp_prev2, self.dt
            )
        elif need_extrapolation:
            # 一阶外推
            dTp_dt = (Tp_measured - prev_Tp) / max(self.dt, 1e-6)
            Tg_estimated, confidence = extrapolate_temperature(Tp_measured, dTp_dt, self.dt)
        else:
            # 低温区，不需要外推
            Tg_estimated = Tp_measured
            confidence = 0.99

        # 温度合理性检查
        Tg_estimated = max(Tg_estimated, Tp_measured)
        Tg_estimated = min(Tg_estimated, params.coating_limit)

        return DataPoint(
            timestamp=self.time_elapsed,
            Tp_kelvin=Tp_measured,
            Tp_celsius=kelvin_to_celsius(Tp_measured),
            Tg_kelvin=Tg_estimated,
            Tg_celsius=kelvin_to_celsius(Tg_estimated),
            voltage=voltage,
            radiance=radiance,
            confidence=confidence,
            is_extrapolated=need_extrapolation,
        )

    def _acquisition_loop(self):
        """数据采集主循环（后台线程）"""
        while not self._stop_event.is_set():
            loop_start = time.perf_counter()

            # 生成当前时刻的真实温度
            Tg_true = self._generate_true_temperature(self.time_elapsed)

            # 模拟测量
            data_point = self._simulate_measurement(Tg_true)

            # 存入缓冲区
            self.data_buffer.append(data_point)

            # 更新统计
            self.statistics['total_samples'] += 1
            self.statistics['max_Tp'] = max(self.statistics['max_Tp'], data_point.Tp_celsius)
            self.statistics['max_Tg'] = max(self.statistics['max_Tg'], data_point.Tg_celsius)
            self.statistics['min_Tp'] = min(self.statistics['min_Tp'], data_point.Tp_celsius)

            # 回调通知
            if self.on_data_callback:
                self.on_data_callback(data_point)

            # 时间推进
            self.time_elapsed += self.dt

            # 控制采样率
            elapsed = time.perf_counter() - loop_start
            sleep_time = max(0, self.dt - elapsed)
            if sleep_time > 1e-6:
                time.sleep(sleep_time)

    def start(self):
        """启动数据采集"""
        if self.is_running:
            return
        self.is_running = True
        self._stop_event.clear()
        self.statistics['start_time'] = time.time()
        self._thread = threading.Thread(target=self._acquisition_loop, daemon=True)
        self._thread.start()
        if self.on_status_callback:
            self.on_status_callback("运行中", "green")

    def stop(self):
        """停止数据采集"""
        if not self.is_running:
            return
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)
        self.is_running = False
        if self.on_status_callback:
            self.on_status_callback("已停止", "gray")

    def reset(self):
        """重置采集器"""
        was_running = self.is_running
        if was_running:
            self.stop()
        self.data_buffer.clear()
        self._Tp_history.clear()
        self.time_elapsed = 0.0
        self.statistics = {
            'total_samples': 0,
            'max_Tp': 0.0,
            'max_Tg': 0.0,
            'min_Tp': float('inf'),
            'start_time': 0.0,
        }
        if was_running:
            self.start()

    def get_data_arrays(self):
        """获取缓冲数据为numpy数组，便于绘图"""
        if not self.data_buffer:
            return np.array([]), np.array([]), np.array([]), np.array([]), np.array([])
        ts = np.array([d.timestamp for d in self.data_buffer])
        tp = np.array([d.Tp_celsius for d in self.data_buffer])
        tg = np.array([d.Tg_celsius for d in self.data_buffer])
        vol = np.array([d.voltage for d in self.data_buffer])
        conf = np.array([d.confidence for d in self.data_buffer])
        return ts, tp, tg, vol, conf

    def get_latest_data(self) -> Optional[DataPoint]:
        """获取最新数据点"""
        return self.data_buffer[-1] if self.data_buffer else None

    def get_statistics(self) -> dict:
        """获取统计信息"""
        stats = dict(self.statistics)
        if self.data_buffer:
            tp_arr = np.array([d.Tp_celsius for d in self.data_buffer])
            tg_arr = np.array([d.Tg_celsius for d in self.data_buffer])
            stats['avg_Tp'] = float(np.mean(tp_arr))
            stats['avg_Tg'] = float(np.mean(tg_arr))
            stats['std_Tp'] = float(np.std(tp_arr))
            stats['current_Tp'] = float(tp_arr[-1])
            stats['current_Tg'] = float(tg_arr[-1])
            stats['buffer_count'] = len(self.data_buffer)
        return stats

    def export_csv(self, filepath: str):
        """导出数据到CSV文件"""
        import csv
        with open(filepath, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(['时间(s)', 'Tp(°C)', 'Tg(°C)', '电压(V)',
                           '辐射出射度(W/m³)', '置信度', '外推模式'])
            for d in self.data_buffer:
                writer.writerow([
                    f'{d.timestamp:.4f}',
                    f'{d.Tp_celsius:.2f}',
                    f'{d.Tg_celsius:.2f}',
                    f'{d.voltage:.6f}',
                    f'{d.radiance:.2e}',
                    f'{d.confidence:.3f}',
                    '是' if d.is_extrapolated else '否',
                ])
        return filepath
