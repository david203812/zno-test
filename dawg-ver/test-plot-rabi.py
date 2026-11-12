"""
RabiODMR 真实硬件版本 —— 连接实际 RFSoC4x2 板卡运行
================================================================
这是 test-plot-rabi-simulate.py (离线 dummy 配置仿真版) 的硬件对应版本，
结构与 test-plot-real-rfsoc4x2.py (PulsedODMR 硬件版) 完全一致：

  1. 不再手工构造 dummy QickConfig 字典，而是通过 Pyro4 连接到真实跑在
     RFSoC4x2 上的 qick_server，直接拿到板卡真实的 soccfg。
  2. RabiODMR 子类代码本身完全不变 —— 固定微波频率、扫描微波脉冲长度，
     复现论文 Fig.5 的 Init-MW(sweep length)-Read 序列。
  3. 不做 ADC 数据采集/分析，只让 tProc 循环播放波形 reps(=10000) 次，
     方便用示波器直接探测 Laser PMOD / MW DAC 输出。
  4. 最后用 QICK 原生 plot_pulses() 画出真正下发到板卡的脉冲序列（方法 A），
     不再使用手工重建的示意波形。

使用前准备
----------
1. 确保板子上已经启动了 QICK 的 Pyro4 服务：
       python -m qick.pyro
2. 把下面的 BOARD_IP / NS_PORT / PROXY_NAME 改成你实际的板子配置。
3. 核实 MW_CHANNEL / ADC_CHANNEL / LASER_PMOD 是否对应你板子上的真实接线。
"""

import sys
from copy import copy
import matplotlib.pyplot as plt
import numpy as np

import Pyro4
from qick import QickConfig
from qick.averager_program import QickSweep
import qickdawg as qd
from qickdawg.nvpulsing.nvaverageprogram import NVAveragerProgram

DAC_OFFSET_NS = 150 # this have to be calibrated with the exact signal chain. TODO extract as env

# ==============================================================================
# 0. 连接真实 RFSoC4x2 (把下面三个变量改成你自己的板子配置)
# ==============================================================================
BOARD_IP = "128.95.31.224"    # <<< 改成你的 RFSoC4x2 / Name Server 所在 IP TODO extract as env
NS_PORT = 8888                # QICK Pyro4 Name Server 默认端口
PROXY_NAME = "myqick"         # 板子上 qick_server 启动时注册的代理名

Pyro4.config.SERIALIZER = "pickle"
Pyro4.config.PICKLE_PROTOCOL_VERSION = 4
Pyro4.config.SERIALIZERS_ACCEPTED = {"pickle"}

print(f"[连接] 正在连接 RFSoC4x2 @ {BOARD_IP}:{NS_PORT} (proxy='{PROXY_NAME}') ...")
ns = Pyro4.locateNS(host=BOARD_IP, port=NS_PORT)
soc = Pyro4.Proxy(ns.lookup(PROXY_NAME))
soccfg = QickConfig(soc.get_cfg())

print(soccfg)

qd.soc = soc
qd.soccfg = soccfg


# ==============================================================================
# 1. RabiODMR 子类：Init-MW(扫描脉冲长度)-Read，复现论文 Fig.5 Rabi 振荡
# ==============================================================================
# (与离线仿真版完全相同的实现，直接复用 —— 这个类不关心 soc 是真实板卡还是
#  dummy 配置，差别完全由 soccfg 决定)
#
#   Laser_ON(Init) -> Laser_OFF -> MW_ON(暗场, 脉宽被扫描) -> MW_OFF -> Laser_ON(Read)
#
class RabiODMR(NVAveragerProgram):
    '''
    固定微波频率、扫描微波脉冲长度的 NVAveragerProgram 子类，用于复现
    Hansen et al. (arXiv:2606.19016) Fig.5 的脉冲 Rabi 振荡测量。

    Parameters (cfg 需要的属性)
    -------------------------------------------------------------------
    adc_channel, laser_gate_pmod, mw_channel, mw_nqz, mw_gain, reps
                       -- 含义同 PulsedODMR / LockinODMR
    mw_fMHz            -- 固定的微波频率（对应某一条超精细跃迁）
    nsweep_points      -- 脉冲长度扫描点数
    init_treg          -- Init 激光脉冲宽度，寄存器单位
    dark_pre_treg      -- Init 结束到 MW 开始之间的暗场间隔，寄存器单位
    mw_treg_start      -- MW 脉冲长度扫描起点，寄存器单位
    mw_treg_stop       -- MW 脉冲长度扫描终点，寄存器单位（同时用作固定窗口宽度）
    dark_post_treg     -- MW 窗口结束到 Read 开始之间的暗场间隔，寄存器单位
    read_treg          -- Read 激光脉冲宽度 / ADC 积分窗口，寄存器单位
    relax_delay_treg   -- rep 之间的间隔，寄存器单位
    '''

    required_cfg = [
        "adc_channel",
        "laser_gate_pmod",
        "mw_channel",
        "mw_nqz",
        "mw_gain",
        "mw_fMHz",
        "nsweep_points",
        "reps",
        "init_treg",
        "dark_pre_treg",
        "mw_treg_start",
        "mw_treg_stop",
        "dark_post_treg",
        "read_treg",
        "relax_delay_treg"]

    def initialize(self):
        self.check_cfg()

        if self.cfg.mw_gain > 30000:
            assert 0, 'Microwave gain exceeds maximum value'

        self.cfg.readout_integration_treg = self.cfg.read_treg
        self.setup_readout()

        self.declare_gen(ch=self.cfg.mw_channel, nqz=self.cfg.mw_nqz)

        self.set_pulse_registers(
            ch=self.cfg.mw_channel,
            style='const',
            freq=self.cfg.mw_freg,
            gain=self.cfg.mw_gain,
            length=self.cfg.mw_treg_start,
            phase=0)

        # 注意：真实硬件(FullSpeedGenManager)的寄存器映射里没有独立的 "length" 寄存器
        # ——脉冲长度被打包编码进 "mode" 寄存器的低 16 位(mode = (flags << 16) | length，
        # 参见 qick.asm_v1.get_mode_code())。dummy 配置的字典是手工写的，没有做这层校验，
        # 所以之前能跑；真实板卡严格按真实寄存器映射解析，get_gen_reg(ch, "length") 会
        # KeyError。这里改为直接对 "mode" 寄存器做线性扫描：由于 set_pulse_registers() 已经
        # 把 stdysel/mode/outsel 等标志位写入了 mode 寄存器的高位，只要递增量不溢出 16 位
        # (expts 个 1-tick 步长远小于 65536)，对 mode 寄存器整体做 QickSweep 等价于只改变
        # 低 16 位的脉冲长度，不会影响其余标志位。
        self.mw_length_register = self.get_gen_reg(self.cfg.mw_channel, "mode")

        self.add_sweep(QickSweep(self,
                                  self.mw_length_register,
                                  self.cfg.mw_treg_start,
                                  self.cfg.mw_treg_stop,
                                  self.cfg.nsweep_points))

        self.synci(100)
        if (self.cfg.ddr4 is True) or (self.cfg.mr is True):
            self.trigger(ddr4=self.cfg.ddr4, mr=self.cfg.mr, adc_trig_offset=0)
        self.synci(100)

    def body(self):
        # --- Init: 激光 ON，共振光泵浦自旋极化 ---
        self.trigger(
            pins=[self.cfg.laser_gate_pmod],
            width=self.cfg.init_treg,
            adc_trig_offset=0,
            t=0)

        # --- MW: 纯暗场，脉冲长度被 QickSweep 扫描 (Rabi 振荡的时间轴) ---
        t_mw = self.cfg.init_treg + self.cfg.dark_pre_treg
        self.pulse(ch=self.cfg.mw_channel, t=t_mw - ns_to_treg(DAC_OFFSET_NS))

        # --- Read: 固定窗口，起始时刻按扫描上限(最长可能的MW脉宽)计算，
        #           与当前这一步实际的 MW 脉宽无关，保证每个 rep 总时长恒定 ---
        t_read = t_mw + self.cfg.mw_treg_stop + self.cfg.dark_post_treg
        self.trigger(
            adcs=self.cfg.adcs,
            pins=[self.cfg.laser_gate_pmod],
            width=self.cfg.read_treg,
            adc_trig_offset=0,
            t=t_read)

        self.wait_all()
        self.sync_all(self.cfg.relax_delay_treg)

    def acquire(self, raw_data=False, *arg, **kwarg):
        return super().acquire(readouts_per_experiment=1, *arg, **kwarg)


# ==============================================================================
# 2. 根据 Hansen et al. (arXiv:2606.19016) 的 Rabi 实验参数配置 RabiODMR
# ==============================================================================
#
# 论文 Sec. III.C / Fig.5 的关键数值 (mI = -9/2 跃迁, σ- 光泵浦, Bext=319mT,
# fMW=8.20GHz, T=5.5K):
#   - 最高功率(107W)实测最大 Rabi 频率 ΩR/2π = 36.2 ± 0.7 MHz，
#     对应 π 脉冲 tπ = 13.8 ± 0.3 ns
#   - MW 脉冲扫描范围 0 ~ ~130 ns (Fig.5(a) 横轴范围)
#
# !! 请根据你板子上实际的微波链路核实下面这一点 !!
# RFSoC4x2 的 DAC 本身通常到不了 8.2GHz。下面默认先尝试直接用论文的
# 8.2GHz；如果你的硬件链路做不到，会在编译/freq2reg 阶段直接报
# RuntimeError，报错信息会给出该 gen 实际允许的频率范围 [-f_dds/2, f_dds/2]，
# 到时候请按下面"降频"的思路改：
#   MW_FIXED_FMHZ = soccfg['gens'][MW_CHANNEL]['f_dds'] / 2 - guard
# (与 test-plot-real-rfsoc4x2.py 处理频率上限超限的方法完全一致)

MW_CHANNEL = 0          # 改成你板子上实际接了微波链路的 DAC 通道
ADC_CHANNEL = 0         # 改成你板子上实际接了 APD/PMT 输出的 ADC 通道
LASER_PMOD = 0          # 改成你板子上实际接了激光快门/AOM TTL 的 PMOD pin
MW_NQZ = 1              # 1 或 2，取决于 fMW 落在哪个奈奎斯特区

RABI_FREQ_MAX_MHZ = 36.2            # 107W 实测值 (正文)
T_PI_NS = 1.0 / (2 * RABI_FREQ_MAX_MHZ) * 1000.0   # ≈13.8 ns，硬件编译用的脉宽参考

MW_FMHZ_PAPER = 300.0   # 论文原始中心频率；若超出硬件范围请参考上面注释改成降频值

MW_PULSE_SCAN_MAX_NS = 130.0   # Fig.5(a) 横轴范围
N_SWEEP_POINTS = 50            # 脉宽扫描点数

T_INIT_NS = 200.0    # Init 激光脉冲宽度（共振泵浦），请按实际光泵浦动力学调整
T_DARK_NS = 30.0     # Init->MW 以及 MW->Read 之间的暗场间隔
T_READ_NS = 200.0    # Read 激光脉冲宽度 / ADC 积分窗口

TPROC_CLK_MHZ = soccfg['tprocs'][0]['f_time']   # 真实板卡的 tProc 时钟
NS_PER_TICK = 1000.0 / TPROC_CLK_MHZ


def ns_to_treg(t_ns):
    return max(3, round(t_ns / NS_PER_TICK))


default_config = qd.NVConfiguration()
default_config.test = False             # 真实硬件：不是 test 模式
default_config.mw_readout_channel = 1
default_config.ddr4 = False             # 按需开启
default_config.adc_channel = ADC_CHANNEL
default_config.mw_channel = MW_CHANNEL
default_config.mw_nqz = MW_NQZ
default_config.mw_gain = 15000          # 请先用较低增益测试，再按需调高
default_config.reps = 1000000             # 波形循环次数，示波器触发/稳定观测用
default_config.laser_gate_pmod = LASER_PMOD

default_config.init_treg = ns_to_treg(T_INIT_NS)
default_config.dark_pre_treg = ns_to_treg(T_DARK_NS)
default_config.dark_post_treg = ns_to_treg(T_DARK_NS)
default_config.read_treg = ns_to_treg(T_READ_NS)
default_config.relax_delay_treg = ns_to_treg(1000.0)

config = copy(default_config)
config.mw_fMHz = MW_FMHZ_PAPER          # 固定频率（mI=-9/2 跃迁），超限请参考上方注释降频
config.nsweep_points = N_SWEEP_POINTS
config.mw_treg_start = ns_to_treg(1.0)                      # 近似 0，避免零长度脉冲
config.mw_treg_stop = ns_to_treg(MW_PULSE_SCAN_MAX_NS)       # 扫描上限，同时作为固定窗口宽度

print(f"Rabi 扫描: MW 脉宽 {1.0:.1f} - {MW_PULSE_SCAN_MAX_NS:.1f} ns "
      f"({config.mw_treg_start} - {config.mw_treg_stop} ticks), {N_SWEEP_POINTS} 点")
print(f"硬件编译参考 tπ = {T_PI_NS:.2f} ns (对应论文最大 Rabi 频率 ΩR/2π={RABI_FREQ_MAX_MHZ}MHz)")
print(f"Init/Read 激光脉宽假设值 = {T_INIT_NS:.0f} ns -> {config.init_treg} ticks, "
      f"暗场间隔假设值 = {T_DARK_NS:.0f} ns -> {config.dark_post_treg} ticks")

# 编译程序 (连接到真实板卡后，这一步会在板子上真正配置 tProc 汇编)
prog = RabiODMR(config)

print("\n=== tProcessor 汇编代码编译成功 (RabiODMR: Init-MW(sweep length)-Read, 真实硬件) ===")
print(prog.asm())


# ==============================================================================
# 3. 在真实板卡上循环播放脉冲序列（示波器观测用，不做 ADC 数据采集/分析）
# ==============================================================================
# 目的只是让 Init-MW-Read 这组波形在板卡上连续循环输出 reps (=10000) 次，
# 方便用示波器探头接在：
#   - 激光 PMOD TTL 输出 (LASER_PMOD)
#   - 微波 DAC 输出 (MW_CHANNEL)
# 上直接观察波形，不需要任何光电探测器或 ADC 数据处理。
print(f"\n[运行] 正在板卡上循环播放 RabiODMR 波形 ({config.reps} 次循环)，"
      f"请用示波器探头观测 Laser PMOD / MW DAC 输出 ...")
prog.acquire(soc, progress=True)
print("[完成] 波形播放结束。")


# ==============================================================================
# 4. 画出实际下发到板卡的脉冲序列 (方法 A：QICK 原生 plot_pulses)
# ==============================================================================
try:
    fig_dac = prog.plot_pulses()
    plt.suptitle("QICK DAC Pulse Synthesis (RabiODMR: Init-MW(sweep length)-Read, real board)")
    plt.show()
except Exception as e:
    print(f"DAC波形细节绘制跳过: {e}")
