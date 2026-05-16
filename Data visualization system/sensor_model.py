# -*- coding: utf-8 -*-
"""
蓝宝石光纤黑体腔温度传感器 - 物理模型
基于普朗克黑体辐射定律与外推法
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple

# ========== 物理常量 ==========
C1 = 3.7418e-16      # 第一辐射常数 (W·m³)
C2 = 1.43879e-2      # 第二辐射常数 (m·K)

# ========== 传感器参数 ==========
@dataclass
class SensorParams:
    """传感器系统参数"""
    wavelength: float = 830e-9         # 窄带滤光片中心波长 (m)
    emissivity: float = 0.96           # 黑体腔有效发射率
    sapphire_melting_point: float = 2323.15  # 蓝宝石熔点 2050°C -> K
    coating_limit: float = 3273.15     # 陶瓷膜层耐温极限 3000°C -> K
    response_time: float = 3.5e-6      # 系统脉冲响应时间 (s)
    fiber_loss: float = 0.1            # 光纤传输损耗 (dB/cm)
    calibration_factor: float = 1.0    # 系统标定系数 K
    accuracy: float = 0.002            # 测温精度 ±0.2%

    # 外推法参数
    coating_thickness: float = 10e-6   # 膜层厚度 (m)
    thermal_diffusivity: float = 1.2e-6  # 热扩散系数 (m²/s) Al₂O₃

    @property
    def wavelength_nm(self) -> float:
        return self.wavelength * 1e9

    @property
    def sapphire_mp_celsius(self) -> float:
        return self.sapphire_melting_point - 273.15

    @property
    def coating_limit_celsius(self) -> float:
        return self.coating_limit - 273.15


# 全局默认参数
params = SensorParams()


# ========== 普朗克黑体辐射模型 ==========

def planck_spectral_radiance(wavelength: float, temperature: float, emissivity: float = None) -> float:
    """
    普朗克黑体辐射 - 光谱辐射出射度
    M(λ,T) = ε · C₁ · λ⁻⁵ / [exp(C₂/λT) - 1]

    参数:
        wavelength: 波长 (m)
        temperature: 绝对温度 (K)
        emissivity: 发射率, 默认使用系统参数
    返回:
        光谱辐射出射度 (W/m³)
    """
    if emissivity is None:
        emissivity = params.emissivity
    if temperature <= 0:
        return 0.0
    exponent = C2 / (wavelength * temperature)
    # 防止溢出
    if exponent > 700:
        return 0.0
    return emissivity * C1 / (wavelength ** 5) / (np.exp(exponent) - 1)


def planck_spectral_radiance_array(wavelengths: np.ndarray, temperature: float,
                                    emissivity: float = None) -> np.ndarray:
    """批量计算不同波长下的光谱辐射出射度"""
    if emissivity is None:
        emissivity = params.emissivity
    exponent = C2 / (wavelengths * temperature)
    # 裁剪防止溢出
    exponent = np.clip(exponent, None, 700)
    return emissivity * C1 / (wavelengths ** 5) / (np.exp(exponent) - 1)


def radiance_to_temperature(radiance: float, wavelength: float = None,
                            emissivity: float = None) -> float:
    """
    由辐射强度反算温度（光电探测器输出 -> 温度）
    M = ε · C₁ · λ⁻⁵ / [exp(C₂/λT) - 1]
    => T = C₂ / [λ · ln(ε · C₁ / (M · λ⁵) + 1)]

    参数:
        radiance: 辐射出射度 (W/m³)
        wavelength: 波长, 默认使用系统参数
        emissivity: 发射率, 默认使用系统参数
    返回:
        温度 (K)
    """
    if wavelength is None:
        wavelength = params.wavelength
    if emissivity is None:
        emissivity = params.emissivity
    if radiance <= 0:
        return 0.0
    inner = emissivity * C1 / (radiance * wavelength ** 5) + 1
    if inner <= 1:
        return 0.0
    return C2 / (wavelength * np.log(inner))


def radiance_to_voltage(radiance: float, gain: float = 1e6) -> float:
    """模拟光电探测器：辐射强度 -> 电压信号"""
    responsivity = 0.55  # 硅PIN探测器响应度 (A/W) @830nm
    transimpedance = 1e5  # 跨阻增益 (V/A)
    return radiance * responsivity * transimpedance * gain


def voltage_to_temperature(voltage: float, wavelength: float = None,
                           emissivity: float = None, gain: float = 1e6) -> float:
    """电压信号 -> 温度（完整信号链反向计算）"""
    responsivity = 0.55
    transimpedance = 1e5
    radiance = voltage / (responsivity * transimpedance * gain)
    return radiance_to_temperature(radiance, wavelength, emissivity)


# ========== 外推法模型（瞬态超高温测量） ==========

def extrapolate_temperature(Tp: float, dTp_dt: float, dt: float = 1e-3,
                            L: float = None, alpha: float = None) -> Tuple[float, float]:
    """
    外推法：由内侧可测温度 Tp 反推外侧真实高温 Tg

    基于一维瞬态导热模型（半无限大平板假设）：
    Tg(t) = Tp(t) + (L² / (2α)) · dTp/dt

    参数:
        Tp: 膜层内侧实测温度 (K)
        dTp_dt: 内侧温度变化率 (K/s)
        dt: 采样时间间隔 (s)
        L: 膜层厚度 (m), 默认使用系统参数
        alpha: 热扩散系数 (m²/s), 默认使用系统参数

    返回:
        (Tg, confidence) - 外推温度(K) 和 置信度
    """
    if L is None:
        L = params.coating_thickness
    if alpha is None:
        alpha = params.thermal_diffusivity

    # 一阶外推：Tg = Tp + τ · dTp/dt
    # 其中 τ = L²/(2α) 为热响应时间常数
    tau = L * L / (2.0 * alpha)

    Tg = Tp + tau * dTp_dt

    # 置信度估计（基于温度梯度的合理性）
    delta_T = Tg - Tp
    if delta_T < 0:
        confidence = 0.5  # 异常：外侧比内侧冷
    elif delta_T > 1000:
        confidence = 0.6  # 温差过大，可能超出线性区
    elif delta_T > 500:
        confidence = 0.85
    else:
        confidence = 0.95

    # 检查物理限制
    if Tg > params.coating_limit:
        confidence = max(0.3, confidence - 0.3)  # 超出膜层耐温极限
    if Tg > params.sapphire_melting_point + 500:
        confidence = max(0.2, confidence - 0.4)  # 远超蓝宝石熔点

    return Tg, confidence


def extrapolate_temperature_2nd_order(Tp: float, Tp_prev: float, Tp_prev2: float,
                                       dt: float = 1e-3, L: float = None,
                                       alpha: float = None) -> Tuple[float, float]:
    """
    二阶外推法（更高精度）
    利用三个连续采样点的温度进行二阶差分外推

    Tg = Tp + τ · dTp/dt + (τ²/2) · d²Tp/dt²
    """
    if L is None:
        L = params.coating_thickness
    if alpha is None:
        alpha = params.thermal_diffusivity

    tau = L * L / (2.0 * alpha)

    # 一阶导数（中心差分）
    dTp_dt = (Tp - Tp_prev2) / (2.0 * dt)

    # 二阶导数
    d2Tp_dt2 = (Tp - 2.0 * Tp_prev + Tp_prev2) / (dt * dt)

    Tg = Tp + tau * dTp_dt + (tau * tau / 2.0) * d2Tp_dt2

    delta_T = Tg - Tp
    if delta_T < 0:
        confidence = 0.5
    elif delta_T > 1000:
        confidence = 0.65
    elif delta_T > 500:
        confidence = 0.88
    else:
        confidence = 0.97

    if Tg > params.coating_limit:
        confidence = max(0.3, confidence - 0.25)
    if Tg > params.sapphire_melting_point + 500:
        confidence = max(0.2, confidence - 0.35)

    return Tg, confidence


# ========== 辐射光谱计算 ==========

def get_radiation_spectrum(wavelengths: np.ndarray, temperature: float,
                           emissivity: float = None) -> np.ndarray:
    """获取指定温度下的黑体辐射光谱"""
    return planck_spectral_radiance_array(wavelengths, temperature, emissivity)


def get_peak_wavelength(temperature: float) -> float:
    """维恩位移定律：λ_max = 2.898×10⁻³ / T (m)"""
    if temperature <= 0:
        return float('inf')
    return 2.898e-3 / temperature


# ========== 测温范围验证 ==========

def get_measurable_range() -> dict:
    """
    返回传感器的可测量范围信息
    """
    return {
        '静态测量': {
            '范围': '500°C ~ 1800°C',
            '范围_K': '773.15K ~ 2073.15K',
            '精度': '±0.2%',
        },
        '外推测量': {
            '范围': '1800°C ~ 3000°C+',
            '范围_K': '2073.15K ~ 3273.15K+',
            '精度': '±2% (估计)',
        },
        '响应时间': f'{params.response_time * 1e6:.1f} μs',
        '中心波长': f'{params.wavelength_nm:.0f} nm',
        '黑体腔发射率': f'{params.emissivity:.2f}',
        '光纤损耗': f'{params.fiber_loss} dB/cm',
    }


def celsius_to_kelvin(celsius: float) -> float:
    return celsius + 273.15


def kelvin_to_celsius(kelvin: float) -> float:
    return kelvin - 273.15
