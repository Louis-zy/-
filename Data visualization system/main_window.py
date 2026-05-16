# -*- coding: utf-8 -*-
"""
蓝宝石光纤黑体腔温度传感器 - 高温测试系统 GUI
实时图表显示测量数据
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import threading
import time
from datetime import datetime
from collections import deque

import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from sensor_model import (
    params, planck_spectral_radiance, get_peak_wavelength,
    get_measurable_range, celsius_to_kelvin, kelvin_to_celsius,
    get_radiation_spectrum
)
from data_acquisition import DataAcquisition, TestScenario, DataPoint

# ========== 中文字体配置 ==========
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'SimSun']
plt.rcParams['axes.unicode_minus'] = False


class RealTimeChart:
    """实时温度曲线图"""

    def __init__(self, parent_frame, max_history=120):
        self.max_history = max_history
        self.figure = Figure(figsize=(10, 4.5), dpi=100, facecolor='#1a1a2e')
        self.figure.subplots_adjust(left=0.08, right=0.96, top=0.94, bottom=0.12)

        # 主图：温度-时间曲线
        self.ax = self.figure.add_subplot(111)
        self.ax.set_facecolor('#16213e')
        self.ax.set_title('实时温度曲线', color='white', fontsize=13, fontweight='bold')
        self.ax.set_xlabel('时间 (s)', color='#cccccc')
        self.ax.set_ylabel('温度 (°C)', color='#cccccc')
        self.ax.tick_params(colors='#cccccc')
        self.ax.grid(True, alpha=0.3, color='#444466')
        self.ax.set_xlim(0, max_history)
        self.ax.set_ylim(0, 3200)

        # 两条曲线
        self.line_Tp, = self.ax.plot([], [], 'b-', linewidth=1.5, label='Tp 内侧实测 (°C)', alpha=0.85)
        self.line_Tg, = self.ax.plot([], [], 'r-', linewidth=1.5, label='Tg 外推测温 (°C)', alpha=0.85)

        # 高温警示线
        self.ax.axhline(y=2050, color='#ff6600', linestyle='--', linewidth=1, alpha=0.7, label='蓝宝石熔点 2050°C')
        self.ax.axhline(y=1800, color='#ffcc00', linestyle='--', linewidth=1, alpha=0.5, label='外推阈值 1800°C')

        self.ax.legend(loc='upper left', fontsize=8, facecolor='#1a1a2eaa',
                      edgecolor='#444466', labelcolor='white')

        # Canvas
        self.canvas = FigureCanvasTkAgg(self.figure, master=parent_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def update(self, ts, tp, tg):
        """更新图表数据"""
        if len(ts) == 0:
            return
        # 只显示最近 max_history 秒
        if ts[-1] > self.max_history:
            mask = ts >= (ts[-1] - self.max_history)
            ts = ts[mask]
            tp = tp[mask]
            tg = tg[mask]

        self.line_Tp.set_data(ts, tp)
        self.line_Tg.set_data(ts, tg)

        # 动态调整X轴
        if len(ts) > 0:
            x_max = max(ts[-1] + 2, self.max_history * 0.5)
            self.ax.set_xlim(max(0, ts[-1] - self.max_history), x_max)

        # 动态调整Y轴
        if len(tp) > 0 and len(tg) > 0:
            y_max = max(np.max(tp), np.max(tg)) * 1.15
            y_max = max(y_max, 500)
            self.ax.set_ylim(0, y_max)

        self.canvas.draw_idle()


class SpectrumChart:
    """辐射光谱图"""

    def __init__(self, parent_frame):
        self.figure = Figure(figsize=(5, 3.5), dpi=100, facecolor='#1a1a2e')
        self.figure.subplots_adjust(left=0.12, right=0.94, top=0.92, bottom=0.15)

        self.ax = self.figure.add_subplot(111)
        self.ax.set_facecolor('#16213e')
        self.ax.set_title('黑体辐射光谱', color='white', fontsize=12, fontweight='bold')
        self.ax.set_xlabel('波长 (nm)', color='#cccccc')
        self.ax.set_ylabel('辐射出射度 (W/m³)', color='#cccccc')
        self.ax.tick_params(colors='#cccccc')
        self.ax.grid(True, alpha=0.3, color='#444466')

        # 预设波长范围 100nm ~ 3000nm
        self.wavelengths = np.linspace(100e-9, 3000e-9, 500)
        self.spectrum_line, = self.ax.plot([], [], 'y-', linewidth=2, label='光谱')
        self.peak_marker, = self.ax.plot([], [], 'ro', markersize=6, label='峰值')
        self.filter_line = self.ax.axvline(x=params.wavelength_nm, color='#00ff88',
                                            linestyle=':', linewidth=1.5, label=f'滤光片 {params.wavelength_nm}nm')
        self.ax.legend(loc='upper right', fontsize=7, facecolor='#1a1a2eaa',
                      edgecolor='#444466', labelcolor='white')

        self.canvas = FigureCanvasTkAgg(self.figure, master=parent_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def update(self, temperature_celsius):
        """根据当前温度更新辐射光谱"""
        T_kelvin = celsius_to_kelvin(temperature_celsius)
        if T_kelvin <= 0:
            return

        radiance = get_radiation_spectrum(self.wavelengths, T_kelvin)
        wl_nm = self.wavelengths * 1e9

        self.spectrum_line.set_data(wl_nm, radiance)

        # 峰值波长
        peak_wl = get_peak_wavelength(T_kelvin) * 1e9
        if 100 <= peak_wl <= 3000:
            peak_radiance = planck_spectral_radiance(peak_wl * 1e-9, T_kelvin)
            self.peak_marker.set_data([peak_wl], [peak_radiance])
        else:
            self.peak_marker.set_data([], [])

        # 动态调整Y轴
        max_r = np.max(radiance)
        if max_r > 0:
            self.ax.set_ylim(0, max_r * 1.2)
        self.ax.set_xlim(100, 3000)

        # 标记滤光片波长 (830nm)
        self.filter_line.set_xdata([params.wavelength_nm])

        self.canvas.draw_idle()


class InfoPanel(ttk.LabelFrame):
    """信息面板"""

    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self._create_widgets()

    def _create_widgets(self):
        # 配置样式
        style = ttk.Style()
        style.configure('Title.TLabel', font=('Microsoft YaHei', 14, 'bold'), foreground='#00d4ff')
        style.configure('Value.TLabel', font=('Consolas', 18, 'bold'), foreground='#ffffff')
        style.configure('Unit.TLabel', font=('Microsoft YaHei', 9), foreground='#888888')
        style.configure('SubTitle.TLabel', font=('Microsoft YaHei', 10, 'bold'), foreground='#aaaaaa')
        style.configure('Info.TLabel', font=('Microsoft YaHei', 9), foreground='#cccccc')

        # 当前温度显示
        row = 0
        ttk.Label(self, text='当前温度', style='Title.TLabel').grid(
            row=row, column=0, columnspan=4, sticky='w', padx=10, pady=(10, 0))

        row += 1
        ttk.Label(self, text='Tp 内侧实测:', style='SubTitle.TLabel').grid(
            row=row, column=0, sticky='w', padx=(15, 5), pady=2)
        self.lbl_Tp = ttk.Label(self, text='---', style='Value.TLabel')
        self.lbl_Tp.grid(row=row, column=1, sticky='e', padx=5)
        ttk.Label(self, text='°C', style='Unit.TLabel').grid(row=row, column=2, sticky='w')

        row += 1
        ttk.Label(self, text='Tg 外推温度:', style='SubTitle.TLabel').grid(
            row=row, column=0, sticky='w', padx=(15, 5), pady=2)
        self.lbl_Tg = ttk.Label(self, text='---', style='Value.TLabel')
        self.lbl_Tg.grid(row=row, column=1, sticky='e', padx=5)
        ttk.Label(self, text='°C', style='Unit.TLabel').grid(row=row, column=2, sticky='w')

        # 温差
        row += 1
        self.lbl_delta = ttk.Label(self, text='ΔT = --- °C', style='Info.TLabel')
        self.lbl_delta.grid(row=row, column=0, columnspan=4, sticky='w', padx=(20, 5))

        # 分隔
        row += 1
        ttk.Separator(self, orient='horizontal').grid(
            row=row, column=0, columnspan=4, sticky='ew', padx=10, pady=8)

        # 运行参数
        row += 1
        ttk.Label(self, text='运行参数', style='Title.TLabel').grid(
            row=row, column=0, columnspan=4, sticky='w', padx=10)

        row += 1
        ttk.Label(self, text='采样率:', style='Info.TLabel').grid(
            row=row, column=0, sticky='w', padx=(15, 5))
        self.lbl_rate = ttk.Label(self, text='100 Hz', style='Info.TLabel')
        self.lbl_rate.grid(row=row, column=1, sticky='e', padx=5)

        row += 1
        ttk.Label(self, text='运行时间:', style='Info.TLabel').grid(
            row=row, column=0, sticky='w', padx=(15, 5))
        self.lbl_elapsed = ttk.Label(self, text='00:00', style='Info.TLabel')
        self.lbl_elapsed.grid(row=row, column=1, sticky='e', padx=5)

        row += 1
        ttk.Label(self, text='数据点数:', style='Info.TLabel').grid(
            row=row, column=0, sticky='w', padx=(15, 5))
        self.lbl_samples = ttk.Label(self, text='0', style='Info.TLabel')
        self.lbl_samples.grid(row=row, column=1, sticky='e', padx=5)

        # 分隔
        row += 1
        ttk.Separator(self, orient='horizontal').grid(
            row=row, column=0, columnspan=4, sticky='ew', padx=10, pady=8)

        # 系统状态
        row += 1
        ttk.Label(self, text='系统状态', style='Title.TLabel').grid(
            row=row, column=0, columnspan=4, sticky='w', padx=10)

        row += 1
        ttk.Label(self, text='采集状态:', style='Info.TLabel').grid(
            row=row, column=0, sticky='w', padx=(15, 5))
        self.lbl_status = ttk.Label(self, text='● 就绪', style='Info.TLabel')
        self.lbl_status.grid(row=row, column=1, sticky='e', padx=5)

        row += 1
        ttk.Label(self, text='测试场景:', style='Info.TLabel').grid(
            row=row, column=0, sticky='w', padx=(15, 5))
        self.lbl_scenario = ttk.Label(self, text='稳态升温', style='Info.TLabel')
        self.lbl_scenario.grid(row=row, column=1, sticky='e', padx=5)

        row += 1
        ttk.Label(self, text='外推模式:', style='Info.TLabel').grid(
            row=row, column=0, sticky='w', padx=(15, 5))
        self.lbl_extrap = ttk.Label(self, text='关闭', style='Info.TLabel')
        self.lbl_extrap.grid(row=row, column=1, sticky='e', padx=5)

        row += 1
        ttk.Label(self, text='信号电压:', style='Info.TLabel').grid(
            row=row, column=0, sticky='w', padx=(15, 5))
        self.lbl_voltage = ttk.Label(self, text='--- V', style='Info.TLabel')
        self.lbl_voltage.grid(row=row, column=1, sticky='e', padx=5)

        # 置信度
        row += 1
        ttk.Label(self, text='置信度:', style='Info.TLabel').grid(
            row=row, column=0, sticky='w', padx=(15, 5))
        self.lbl_confidence = ttk.Label(self, text='---', style='Info.TLabel')
        self.lbl_confidence.grid(row=row, column=1, sticky='e', padx=5)

        # 温度计
        row += 1
        ttk.Separator(self, orient='horizontal').grid(
            row=row, column=0, columnspan=4, sticky='ew', padx=10, pady=8)

        row += 1
        ttk.Label(self, text='温度条', style='Title.TLabel').grid(
            row=row, column=0, columnspan=4, sticky='w', padx=10)

        row += 1
        self.thermo_canvas = tk.Canvas(self, height=30, bg='#0d1117', highlightthickness=0)
        self.thermo_canvas.grid(row=row, column=0, columnspan=4, sticky='ew', padx=10, pady=(0, 10))

    def update(self, data_point: DataPoint = None, stats: dict = None, elapsed: float = 0):
        """更新面板信息"""
        if data_point:
            self.lbl_Tp.config(text=f'{data_point.Tp_celsius:.1f}')
            self.lbl_Tg.config(text=f'{data_point.Tg_celsius:.1f}')

            delta = data_point.Tg_celsius - data_point.Tp_celsius
            if delta > 1:
                self.lbl_delta.config(text=f'ΔT = +{delta:.1f} °C (外推温差)')
            else:
                self.lbl_delta.config(text=f'ΔT = {delta:.1f} °C')

            self.lbl_voltage.config(text=f'{data_point.voltage:.4f} V')
            self.lbl_confidence.config(text=f'{data_point.confidence:.2%}')

            # 外推模式指示
            if data_point.is_extrapolated:
                self.lbl_extrap.config(text='● 已启用 (>1200°C)', foreground='#ff6600')
            else:
                self.lbl_extrap.config(text='○ 关闭 (<1200°C)', foreground='#888888')

            # Tp颜色 (温度越高越红)
            self._update_temperature_color(data_point.Tp_celsius)
            self._update_thermometer(data_point.Tg_celsius)

        if stats:
            self.lbl_samples.config(text=str(stats.get('buffer_count', 0)))

        # 运行时间
        mins = int(elapsed // 60)
        secs = int(elapsed % 60)
        self.lbl_elapsed.config(text=f'{mins:02d}:{secs:02d}')

    def _update_temperature_color(self, temp_c):
        """根据温度改变显示颜色"""
        if temp_c < 500:
            color = '#00ff88'  # 绿
        elif temp_c < 1200:
            color = '#ffcc00'  # 黄
        elif temp_c < 1800:
            color = '#ff8800'  # 橙
        elif temp_c < 2500:
            color = '#ff4400'  # 红
        else:
            color = '#ff0044'  # 深红
        self.lbl_Tp.config(foreground=color)

    def _update_thermometer(self, temp_c):
        """更新温度条"""
        self.thermo_canvas.delete('all')
        w = self.thermo_canvas.winfo_width()
        h = 30
        if w < 50:
            w = 200

        max_temp = 3200
        ratio = min(temp_c / max_temp, 1.0)

        # 背景
        self.thermo_canvas.create_rectangle(0, 5, w, h - 5, fill='#333333', outline='#555555')

        # 温度填充
        fill_w = int(w * ratio)
        if temp_c < 500:
            gradient = '#00ff88'
        elif temp_c < 1200:
            gradient = '#ffcc00'
        elif temp_c < 1800:
            gradient = '#ff8800'
        elif temp_c < 2500:
            gradient = '#ff4400'
        else:
            gradient = '#ff0044'

        if fill_w > 0:
            self.thermo_canvas.create_rectangle(0, 5, fill_w, h - 5, fill=gradient, outline='')

        # 刻度标记
        for mark_c in [0, 500, 1000, 1500, 2000, 2500, 3000]:
            mark_x = int(w * mark_c / max_temp)
            self.thermo_canvas.create_line(mark_x, 2, mark_x, h - 2, fill='#888888', width=1)

        # 温度标签
        self.thermo_canvas.create_text(w // 2, h // 2, text=f'{temp_c:.0f} °C',
                                       fill='white', font=('Consolas', 10, 'bold'))

    def set_status(self, text, color):
        self.lbl_status.config(text=text, foreground=color)

    def set_scenario(self, name):
        self.lbl_scenario.config(text=name)


class MainWindow:
    """主窗口"""

    def __init__(self):
        self.root = tk.Tk()
        self.root.title('蓝宝石光纤黑体腔温度传感器 - 高温测试系统 V1.0')
        self.root.geometry('1400x900')
        self.root.configure(bg='#0d1117')

        # 设置图标（如果有的话）
        try:
            self.root.iconbitmap(default='')
        except:
            pass

        # 数据采集器
        self.acquisition = DataAcquisition(sample_rate=50.0)  # 50Hz采样率
        self.acquisition.on_data_callback = self._on_new_data
        self.acquisition.on_status_callback = self._on_status_change

        # 当前场景
        self.current_scenario = TestScenario.STEADY_HEATING

        # UI更新定时器
        self._update_job = None
        self._update_interval = 100  # ms

        # 构建界面
        self._build_ui()

        # 绑定关闭事件
        self.root.protocol('WM_DELETE_WINDOW', self._on_close)

        # 启动UI更新
        self._schedule_update()

    def _build_ui(self):
        """构建用户界面"""
        # 顶部控制栏
        self._build_control_bar()

        # 主内容区
        main_pw = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_pw.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # 左侧：图表区
        left_frame = ttk.Frame(main_pw)
        main_pw.add(left_frame, weight=7)

        # 实时温度曲线
        chart_frame = ttk.Frame(left_frame)
        chart_frame.pack(fill=tk.BOTH, expand=True)
        self.realtime_chart = RealTimeChart(chart_frame, max_history=60)

        # 底部：光谱图
        bottom_frame = ttk.Frame(left_frame)
        bottom_frame.pack(fill=tk.BOTH, expand=False, pady=(5, 0))
        self.spectrum_chart = SpectrumChart(bottom_frame)

        # 右侧：信息面板
        right_frame = ttk.Frame(main_pw, width=280)
        main_pw.add(right_frame, weight=3)

        self.info_panel = InfoPanel(right_frame, text='测量信息', style='TLabelframe')
        self.info_panel.pack(fill=tk.BOTH, expand=True)

        # 操作按钮区
        btn_frame = ttk.Frame(right_frame)
        btn_frame.pack(fill=tk.X, pady=(5, 0))

        ttk.Button(btn_frame, text='开始采集', command=self._on_start).pack(
            side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text='停止采集', command=self._on_stop).pack(
            side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text='重置数据', command=self._on_reset).pack(
            side=tk.LEFT, padx=2)

        export_frame = ttk.Frame(right_frame)
        export_frame.pack(fill=tk.X, pady=(5, 0))
        ttk.Button(export_frame, text='导出CSV', command=self._on_export).pack(
            side=tk.LEFT, padx=2)
        ttk.Button(export_frame, text='导出截图', command=self._on_screenshot).pack(
            side=tk.LEFT, padx=2)

        # 参数设置区
        param_frame = ttk.LabelFrame(right_frame, text='参数设置')
        param_frame.pack(fill=tk.X, pady=(5, 0))

        # 发射率
        row = 0
        ttk.Label(param_frame, text='发射率 ε:', font=('Microsoft YaHei', 9)).grid(
            row=row, column=0, sticky='w', padx=5, pady=2)
        self.var_emissivity = tk.StringVar(value='0.96')
        emiss_entry = ttk.Entry(param_frame, textvariable=self.var_emissivity, width=8)
        emiss_entry.grid(row=row, column=1, sticky='e', padx=5)
        ttk.Button(param_frame, text='应用', command=self._apply_params, width=5).grid(
            row=row, column=2, padx=2)

        # 膜层厚度
        row += 1
        ttk.Label(param_frame, text='膜层厚度 L:', font=('Microsoft YaHei', 9)).grid(
            row=row, column=0, sticky='w', padx=5, pady=2)
        self.var_thickness = tk.StringVar(value='10')
        ttk.Entry(param_frame, textvariable=self.var_thickness, width=8).grid(
            row=row, column=1, sticky='e', padx=5)
        ttk.Label(param_frame, text='μm', font=('Microsoft YaHei', 9)).grid(
            row=row, column=2, sticky='w')

        # 热扩散系数
        row += 1
        ttk.Label(param_frame, text='热扩散系数 α:', font=('Microsoft YaHei', 9)).grid(
            row=row, column=0, sticky='w', padx=5, pady=2)
        self.var_diffusivity = tk.StringVar(value='1.2e-6')
        ttk.Entry(param_frame, textvariable=self.var_diffusivity, width=8).grid(
            row=row, column=1, sticky='e', padx=5)
        ttk.Label(param_frame, text='m²/s', font=('Microsoft YaHei', 9)).grid(
            row=row, column=2, sticky='w')

    def _build_control_bar(self):
        """构建顶部控制栏"""
        bar = tk.Frame(self.root, bg='#161b22', height=40)
        bar.pack(fill=tk.X, side=tk.TOP)
        bar.pack_propagate(False)

        # 标题
        title_lbl = tk.Label(bar, text='蓝宝石光纤黑体腔温度传感器 - 高温测试系统',
                            font=('Microsoft YaHei', 12, 'bold'), fg='#00d4ff', bg='#161b22')
        title_lbl.pack(side=tk.LEFT, padx=15, pady=5)

        # 场景选择
        tk.Label(bar, text='测试场景:', fg='#cccccc', bg='#161b22',
                font=('Microsoft YaHei', 9)).pack(side=tk.LEFT, padx=(20, 5))

        self.scenario_var = tk.StringVar(value='稳态升温')
        scenario_combo = ttk.Combobox(bar, textvariable=self.scenario_var,
                                       values=[s.value for s in TestScenario],
                                       state='readonly', width=14)
        scenario_combo.pack(side=tk.LEFT, padx=5)
        scenario_combo.bind('<<ComboboxSelected>>', self._on_scenario_changed)

        # 采样率
        tk.Label(bar, text='采样率:', fg='#cccccc', bg='#161b22',
                font=('Microsoft YaHei', 9)).pack(side=tk.LEFT, padx=(15, 5))
        self.rate_var = tk.StringVar(value='50')
        rate_combo = ttk.Combobox(bar, textvariable=self.rate_var,
                                   values=['10', '25', '50', '100', '200'],
                                   state='readonly', width=6)
        rate_combo.pack(side=tk.LEFT, padx=5)
        rate_combo.bind('<<ComboboxSelected>>', self._on_rate_changed)

        # 系统信息按钮
        tk.Button(bar, text='系统参数', command=self._show_system_info,
                 font=('Microsoft YaHei', 9)).pack(side=tk.RIGHT, padx=10)

        # 时钟显示
        self.clock_lbl = tk.Label(bar, text='', fg='#888888', bg='#161b22',
                                  font=('Consolas', 10))
        self.clock_lbl.pack(side=tk.RIGHT, padx=15)
        self._update_clock()

    # ========== 事件处理 ==========

    def _on_start(self):
        """开始采集"""
        scenario_name = self.scenario_var.get()
        scenario = next((s for s in TestScenario if s.value == scenario_name), TestScenario.STEADY_HEATING)
        self.current_scenario = scenario
        self.acquisition.set_scenario(scenario)
        self.acquisition.start()
        self.info_panel.set_scenario(scenario.value)

    def _on_stop(self):
        """停止采集"""
        self.acquisition.stop()

    def _on_reset(self):
        """重置数据"""
        self.acquisition.reset()

    def _on_scenario_changed(self, event=None):
        """切换测试场景"""
        name = self.scenario_var.get()
        scenario = next((s for s in TestScenario if s.value == name), TestScenario.STEADY_HEATING)
        self.current_scenario = scenario
        if self.acquisition.is_running:
            self.acquisition.set_scenario(scenario)
        self.info_panel.set_scenario(name)

    def _on_rate_changed(self, event=None):
        """切换采样率"""
        try:
            rate = float(self.rate_var.get())
            was_running = self.acquisition.is_running
            if was_running:
                self.acquisition.stop()
            self.acquisition = DataAcquisition(sample_rate=rate)
            self.acquisition.on_data_callback = self._on_new_data
            self.acquisition.on_status_callback = self._on_status_change
            self.acquisition.set_scenario(self.current_scenario)
            if was_running:
                self.acquisition.start()
        except ValueError:
            pass

    def _on_export(self):
        """导出CSV"""
        filepath = filedialog.asksaveasfilename(
            defaultextension='.csv',
            filetypes=[('CSV文件', '*.csv'), ('所有文件', '*.*')],
            initialfile=f'温度数据_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
        )
        if filepath:
            try:
                self.acquisition.export_csv(filepath)
                messagebox.showinfo('导出成功', f'数据已保存至:\n{filepath}')
            except Exception as e:
                messagebox.showerror('导出失败', str(e))

    def _on_screenshot(self):
        """导出图表截图"""
        filepath = filedialog.asksaveasfilename(
            defaultextension='.png',
            filetypes=[('PNG图片', '*.png'), ('所有文件', '*.*')],
            initialfile=f'温度曲线_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
        )
        if filepath:
            try:
                self.realtime_chart.figure.savefig(filepath, dpi=200, facecolor='#1a1a2e')
                messagebox.showinfo('保存成功', f'截图已保存至:\n{filepath}')
            except Exception as e:
                messagebox.showerror('保存失败', str(e))

    def _apply_params(self):
        """应用参数设置"""
        try:
            emiss = float(self.var_emissivity.get())
            thick = float(self.var_thickness.get()) * 1e-6  # μm -> m
            alpha = float(self.var_diffusivity.get())

            if not 0.5 <= emiss <= 1.0:
                messagebox.showwarning('参数错误', '发射率应在 0.5 ~ 1.0 之间')
                return
            if not 1 <= thick * 1e6 <= 100:
                messagebox.showwarning('参数错误', '膜层厚度应在 1 ~ 100 μm 之间')
                return

            params.emissivity = emiss
            params.coating_thickness = thick
            params.thermal_diffusivity = alpha

            messagebox.showinfo('参数已更新',
                               f'发射率: {emiss}\n膜层厚度: {thick*1e6:.0f}μm\n热扩散系数: {alpha:.2e}m²/s')
        except ValueError as e:
            messagebox.showerror('参数错误', f'请输入有效数值: {e}')

    def _show_system_info(self):
        """显示系统参数信息"""
        info = get_measurable_range()
        msg = '蓝宝石光纤黑体腔温度传感器 - 系统参数\n'
        msg += '=' * 45 + '\n\n'
        for key, val in info.items():
            if isinstance(val, dict):
                msg += f'{key}:\n'
                for k, v in val.items():
                    msg += f'  {k}: {v}\n'
            else:
                msg += f'{key}: {val}\n'
        msg += '\n物理常量:\n'
        msg += f'  C₁ = {3.7418e-16:.4e} W·m³\n'
        msg += f'  C₂ = {1.43879e-2:.6f} m·K\n'
        msg += f'  蓝宝石熔点: 2050°C\n'
        msg += f'  膜层耐温: 3000°C+\n'
        messagebox.showinfo('系统参数', msg)

    # ========== 回调处理 ==========

    def _on_new_data(self, data_point: DataPoint):
        """收到新数据点（在采集线程中调用）"""
        # 不做耗时操作，只标记需要更新
        pass

    def _on_status_change(self, text, color):
        """状态变更"""
        self.root.after(0, lambda: self.info_panel.set_status(text, color))

    def _update_ui(self):
        """定时更新UI"""
        try:
            # 获取最新数据
            ts, tp, tg, vol, conf = self.acquisition.get_data_arrays()

            # 更新实时曲线
            self.realtime_chart.update(ts, tp, tg)

            # 更新光谱图（使用最新Tp或默认温度）
            latest = self.acquisition.get_latest_data()
            if latest:
                display_temp = latest.Tg_celsius if latest.is_extrapolated else latest.Tp_celsius
                self.spectrum_chart.update(max(display_temp, 300))
            else:
                self.spectrum_chart.update(500)

            # 更新信息面板
            stats = self.acquisition.get_statistics()
            self.info_panel.update(
                data_point=latest,
                stats=stats,
                elapsed=self.acquisition.time_elapsed
            )

        except Exception:
            pass  # 界面关闭时可能出错

        self._schedule_update()

    def _schedule_update(self):
        """安排下一次UI更新"""
        self._update_job = self.root.after(self._update_interval, self._update_ui)

    def _update_clock(self):
        """更新时钟"""
        now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        self.clock_lbl.config(text=now)
        self.root.after(1000, self._update_clock)

    def _on_close(self):
        """关闭窗口"""
        if self.acquisition.is_running:
            self.acquisition.stop()
        if self._update_job:
            self.root.after_cancel(self._update_job)
        self.root.destroy()

    def run(self):
        """启动主循环"""
        self.root.mainloop()
