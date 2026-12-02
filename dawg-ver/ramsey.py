"""
RamseyODMR 真实硬件版本 —— 连接实际 RFSoC4x2 板卡运行
================================================================
结构与 test-plot-rabi-real-rfsoc4x2.py (RabiODMR 硬件版) 完全一致：

  1. 通过 Pyro4 连接到真实跑在 RFSoC4x2 上的 qick_server，直接拿到板卡
     真实的 soccfg (不再用 dummy 配置)。
  2. 新增 RamseyODMR 子类，复现论文 Fig.6(a) 的 Ramsey 干涉序列：

         Init(激光ON) -> dark_pre -> pi/2 -> 自由演化 tau(被扫描) -> pi/2
             -> dark_post -> Read(激光ON)

     第一个 pi/2 脉冲把自旋从极轴翻转到赤道面，制备相干叠加态；关闭微波后
     自旋在赤道面上自由进动 tau 时间，累积相位；第二个 pi/2 脉冲把这个相位
     信息重新映射回极轴能级布居数差；最后用激光读出。
  3. 不做 ADC 数据采集/分析，只让 tProc 循环播放波形 reps 次，方便用示波器
     直接探测 Laser PMOD / MW DAC 输出 (与 Rabi 硬件版做法一致)。
  4. 最后用 QICK 原生 plot_pulses() 画出真正下发到板卡的脉冲序列（方法 A）。

使用前准备
----------
1. 确保板子上已经启动了 QICK 的 Pyro4 服务：
       python -m qick.pyro
2. 把下面的 BOARD_IP / NS_PORT / PROXY_NAME 改成你实际的板子配置。
3. 核实 MW_CHANNEL / ADC_CHANNEL / LASER_PMOD 是否对应你板子上的真实接线。
"""

import matplotlib.pyplot as plt
from copy import copy

import Pyro4
from qick import QickConfig
from qick.averager_program import QickSweep
import qickdawg as qd
from qickdawg.nvpulsing.nvaverageprogram import NVAveragerProgram

DAC_OFFSET_NS = 150  # 和 Rabi 硬件版一致，需按信号链路实测标定 TODO extract as env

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
# 1. RamseyODMR 子类：Init - pi/2 - tau(扫描) - pi/2 - Read
# ==============================================================================
class RamseyODMR(NVAveragerProgram):
    '''
    固定微波频率(带一定失谐)、扫描自由演化时间 tau 的 NVAveragerProgram 子类，
    用于复现 Hansen et al. (arXiv:2606.19016) Fig.6(a) 的 Ramsey 干涉测量。

    序列: Init(激光ON) -> dark_pre -> pi/2 -> tau(扫描, 暗场自由演化)
          -> pi/2 -> dark_post -> Read(激光ON)

    Parameters (cfg 需要的属性)
    -------------------------------------------------------------------
    adc_channel, laser_gate_pmod, mw_channel, mw_nqz, mw_gain, reps
                       -- 含义同 PulsedODMR / RabiODMR
    mw_fMHz            -- 微波频率，通常相对跃迁中心有一个固定失谐 Δf
                          (本例 Δf=+60MHz，振荡频率 f0=Δf，对应论文 Fig.6a 拟合)
    mw_pi2_treg        -- pi/2 脉冲宽度，寄存器单位 (= tπ/2)
    delay_start_treg   -- 自由演化时间 tau 扫描起点，寄存器单位
    delay_end_treg     -- 自由演化时间 tau 扫描终点，寄存器单位
    nsweep_points      -- tau 扫描点数
    init_treg          -- Init 激光脉冲宽度，寄存器单位
    dark_pre_treg      -- Init 结束到第一个 pi/2 脉冲之间的暗场间隔，寄存器单位
    dark_post_treg     -- 第二个 pi/2 脉冲结束到 Read 开始之间的暗场间隔，寄存器单位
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
        "mw_pi2_treg",
        "delay_start_treg",
        "delay_end_treg",
        "nsweep_points",
        "reps",
        "init_treg",
        "dark_pre_treg",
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

        # pi/2 脉冲的寄存器默认值：频率、长度、增益固定，相位固定为 0
        self.set_pulse_registers(
            ch=self.cfg.mw_channel,
            style='const',
            freq=self.cfg.mw_freg,
            gain=self.cfg.mw_gain,
            length=self.cfg.mw_pi2_treg,
            phase=0)

        # 自由演化时间 tau 作为一个独立寄存器被线性扫描（和 qickdawg 自带 Ramsey
        # 类的做法一致）：扫描的不是脉冲本身，而是两个 pi/2 脉冲之间插入的
        # 纯等待时间，通过 self.sync() 直接把这个寄存器的值加到 tProc 时间指针上。
        self.delay_register = self.new_gen_reg(
            self.cfg.mw_channel, name="delay", init_val=self.cfg.delay_start_treg)

        self.add_sweep(QickSweep(self,
                                  self.delay_register,
                                  self.cfg.delay_start_treg,
                                  self.cfg.delay_end_treg,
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

        # --- 第一个 pi/2 脉冲: 暗场, 把自旋翻转到赤道面制备相干叠加态 ---
        # 注意：这里不能像 Rabi 硬件版那样减去 DAC_OFFSET_NS。
        # DAC_OFFSET_NS(150ns) 是为"扫描脉冲长度寄存器"场景设计的信号链路延迟
        # 补偿常数，而这里 dark_pre_treg 只有 30ns —— 减去 150ns 会把这个脉冲
        # 排到远早于 Init 结束的时间点，且第二个 pi/2/Read 的时序都是基于
        # sync() 之后的时钟指针继续推进的，并不会再应用这个补偿，于是整条
        # "dark_pre+pi/2+tau+pi/2+dark_post" 链路相对 Init 被整体提前了
        # ~150ns，而这条链路本身总长通常只有 74~144ns，导致 Init 和 Read
        # 几乎贴在一起(没有可见间隔)。因此这里改回不做该项修正。
        t_pulse1 = self.cfg.init_treg + self.cfg.dark_pre_treg
        self.pulse(ch=self.cfg.mw_channel, t=t_pulse1 - ns_to_treg(DAC_OFFSET_NS))
        self.sync_all()

        # --- 自由演化: 微波关闭, 等待被扫描的 tau 时间, 自旋在赤道面自由进动 ---
        self.sync(self.delay_register.page, self.delay_register.addr)

        # --- 第二个 pi/2 脉冲: 把相位信息映射回极轴能级布居数差 ---
        # !! 这里必须显式传 t=0 !!
        # 原因: qick-dawg/QICK 的 pulse()/trigger() 在省略 t 参数时，默认值
        # 并不是"当前(已被上面 sync() 运行时推进过的)时钟位置"，而是会退回到
        # 按各通道自身静态记录的"上一个脉冲结束时间"去编译期计算一个固定数值
        # ——这个静态计算完全不知道 sync(delay_register) 在运行时实际插入了
        # 多长的 tau，所以之前省略 t= 时，第二个 pi/2 脉冲和 Read 触发会被编译
        # 成一个与 tau 无关的固定时间点，表现为"间隔不随 tau 延长"。
        # 显式传 t=0 代表"就在当前时钟指针所在的位置播放"，这个指针已经被
        # sync() 正确推进了 tau，因此才能让后续脉冲真正随 tau 一起延后。
        # (对照 lockinodmr.py 原版可以看到，qick-dawg 自带类从不省略 t 参数，
        #  这不是编码习惯问题，而是必须显式传递的硬性要求。)
        self.pulse(ch=self.cfg.mw_channel, t=0)
        self.sync_all(self.cfg.dark_post_treg)

        # --- Read: 激光 ON + 触发 ADC，读出自旋布居数 (同理必须显式 t=0) ---
        self.trigger(
            adcs=self.cfg.adcs,
            pins=[self.cfg.laser_gate_pmod],
            width=self.cfg.read_treg,
            adc_trig_offset=0,
            t=ns_to_treg(250))

        self.wait_all()
        self.sync_all(self.cfg.relax_delay_treg)

    def acquire(self, raw_data=False, *arg, **kwarg):
        return super().acquire(readouts_per_experiment=1, *arg, **kwarg)


# ==============================================================================
# 2. 根据 Hansen et al. (arXiv:2606.19016) 的 Ramsey 实验参数配置 RamseyODMR
# ==============================================================================
#
# 论文 Sec. IV / Fig.6(a) 的关键数值 (mI = -9/2 跃迁, σ- 光泵浦,
# Bext=311.1mT, 微波频率相对跃迁失谐 +60MHz, T=5.5K):
#   - 拟合得到 T2* = 17 ± 1 ns, f0 = 60 ± 2 MHz (与所加失谐一致)
#   - 最大 Rabi 频率对应的 tπ = 13.8ns -> pi/2 脉宽 ≈ tπ/2 ≈ 6.9ns
#   - tau 扫描范围覆盖 Fig.6(a) 横轴 0~70ns 左右，足够看到振荡+包络衰减
#
# !! 请根据你板子上实际的微波链路核实下面这一点 !!
# RFSoC4x2 的 DAC 本身通常到不了 8.2GHz。下面沿用和 Rabi 硬件版相同的做法，
# 先尝试一个占位中心频率，若超限请在 freq2reg 报错后，按
#   MW_FIXED_FMHZ = soccfg['gens'][MW_CHANNEL]['f_dds'] / 2 - guard
# 重新计算 (与 test-plot-real-rfsoc4x2.py / test-plot-rabi-real-rfsoc4x2.py
# 处理频率上限超限的方法完全一致)。

MW_CHANNEL = 0          # 改成你板子上实际接了微波链路的 DAC 通道
ADC_CHANNEL = 0         # 改成你板子上实际接了 APD/PMT 输出的 ADC 通道
LASER_PMOD = 0          # 改成你板子上实际接了激光快门/AOM TTL 的 PMOD pin
MW_NQZ = 1              # 1 或 2，取决于 fMW 落在哪个奈奎斯特区

T_PI_NS = 13.8               # 论文实测最大 Rabi 频率对应的 π 脉冲时长
T_PI2_NS = T_PI_NS / 2.0     # pi/2 脉冲时长 ≈ 6.9 ns

MW_CENTER_FMHZ_PAPER = 300.0   # 跃迁中心频率占位值；若超出硬件范围请参考上面注释改成降频值
RAMSEY_DETUNING_MHZ = 60.0     # 论文里施加的固定失谐，对应 Fig.6a 拟合 f0=60MHz
MW_FMHZ_PAPER = MW_CENTER_FMHZ_PAPER + RAMSEY_DETUNING_MHZ

DELAY_SCAN_MAX_NS = 70.0    # Fig.6(a) 横轴范围，覆盖若干个振荡周期和包络衰减
N_SWEEP_POINTS = 60         # tau 扫描点数

# ------------------------------------------------------------------------
# !! 示波器调试专用开关 !!
# 真实硬件上 tau 扫描的循环嵌套顺序是 reps(外层, 10000次) -> tau(内层, 60个点)
# (这是 qick-dawg/QICK NDAveragerProgram.make_program() 的固定结构)
# 也就是说每个 rep 内部 tau 会从起点很快扫到终点，示波器根本来不及分辨
# 单个 tau 点对应的波形，看到的永远是所有 tau 值叠加/模糊在一起的样子——
# 这跟 Init-pi/2-tau-pi/2-Read 的 ASM 时序是否正确跟着 tau 延长完全是两回事。
#
# 把 DEBUG_FIX_TAU_NS 设成一个具体数值 (而不是 None)，可以让 tau 不再扫描，
# 固定在这一个值上重复播放，方便直接在示波器上读出 Init 结束到 Read 开始
# 之间的间隔。改成不同的数值重新跑这个脚本，对比示波器上 Read 脉冲的位置
# 是否跟着移动，即可验证时序是否正确响应 tau。
# 确认无误后，把这个值改回 None 即可恢复正常的 tau 扫描模式。
DEBUG_FIX_TAU_NS = 52.0# 例如先设 5.0 跑一次，记录 Read 位置；再设 50.0 跑一次对比
# ------------------------------------------------------------------------

T_INIT_NS = 200.0    # Init 激光脉冲宽度（共振泵浦），请按实际光泵浦动力学调整
T_DARK_NS = 30.0     # Init->pi/2 以及 pi/2->Read 之间的暗场间隔
T_READ_NS = 200.0    # Read 激光脉冲宽度 / ADC 积分窗口

TPROC_CLK_MHZ = soccfg['tprocs'][0]['f_time']   # 真实板卡的 tProc 时钟
NS_PER_TICK = 1000.0 / TPROC_CLK_MHZ


def ns_to_treg(t_ns):
    # 脉冲/窗口宽度寄存器：QICK 要求 length >= 3 ticks，这里做硬性下限保护
    return max(3, round(t_ns / NS_PER_TICK))


def ns_to_offset(t_ns):
    # 纯时间戳偏移量：允许为 0，不套用脉冲宽度的下限保护
    return max(0, round(t_ns / NS_PER_TICK))


default_config = qd.NVConfiguration()
default_config.test = False             # 真实硬件：不是 test 模式
default_config.mw_readout_channel = 1
default_config.ddr4 = False             # 按需开启
default_config.adc_channel = ADC_CHANNEL
default_config.mw_channel = MW_CHANNEL
default_config.mw_nqz = MW_NQZ
default_config.mw_gain = 15000          # 请先用较低增益测试，再按需调高
default_config.reps = 10000             # 波形循环次数，示波器触发/稳定观测用
default_config.laser_gate_pmod = LASER_PMOD

default_config.init_treg = ns_to_treg(T_INIT_NS)
default_config.dark_pre_treg = ns_to_treg(T_DARK_NS)
default_config.dark_post_treg = ns_to_treg(T_DARK_NS)
default_config.read_treg = ns_to_treg(T_READ_NS)
default_config.relax_delay_treg = ns_to_treg(1000.0)

config = copy(default_config)
config.mw_fMHz = MW_FMHZ_PAPER              # 跃迁中心 + 固定失谐，超限请参考上方注释降频
config.mw_pi2_treg = ns_to_treg(T_PI2_NS)

if DEBUG_FIX_TAU_NS is not None:
    # 调试模式：tau 固定不扫描 (nsweep_points=2 是 QickSweep 允许的最小扫描点数，
    # 但 start=stop 时实际上每个点的延迟寄存器值都相同，相当于"不扫描")
    config.nsweep_points = 2
    _fixed_treg = ns_to_treg(DEBUG_FIX_TAU_NS)
    config.delay_start_treg = _fixed_treg
    config.delay_end_treg = _fixed_treg
    print(f"[调试模式] tau 固定为 {DEBUG_FIX_TAU_NS:.1f} ns ({_fixed_treg} ticks)，"
          f"不做扫描。用示波器记录 Init 结束到 Read 开始的间隔，"
          f"再换一个 DEBUG_FIX_TAU_NS 的值重新运行对比。")
else:
    config.nsweep_points = N_SWEEP_POINTS
    config.delay_start_treg = ns_to_treg(1.0)                    # 近似 0，避免零长度延迟
    config.delay_end_treg = ns_to_treg(DELAY_SCAN_MAX_NS)

print(f"Ramsey 扫描: 自由演化时间 tau {1.0:.1f} - {DELAY_SCAN_MAX_NS:.1f} ns "
      f"({config.delay_start_treg} - {config.delay_end_treg} ticks), {N_SWEEP_POINTS} 点")
print(f"pi/2 脉宽 = {T_PI2_NS:.2f} ns -> {config.mw_pi2_treg} ticks "
      f"(对应论文 tπ={T_PI_NS}ns)")
print(f"微波频率 = 跃迁中心({MW_CENTER_FMHZ_PAPER}MHz) + 失谐({RAMSEY_DETUNING_MHZ}MHz) "
      f"= {MW_FMHZ_PAPER}MHz")
print(f"Init/Read 激光脉宽假设值 = {T_INIT_NS:.0f} ns -> {config.init_treg} ticks, "
      f"暗场间隔假设值 = {T_DARK_NS:.0f} ns -> {config.dark_pre_treg} ticks")

# 编译程序 (连接到真实板卡后，这一步会在板子上真正配置 tProc 汇编)
prog = RamseyODMR(config)

print("\n=== tProcessor 汇编代码编译成功 (RamseyODMR: Init-pi/2-tau-pi/2-Read, 真实硬件) ===")
print(prog.asm())


# ==============================================================================
# 3. 在真实板卡上循环播放脉冲序列（示波器观测用，不做 ADC 数据采集/分析）
# ==============================================================================
print(f"\n[运行] 正在板卡上循环播放 RamseyODMR 波形 ({config.reps} 次循环)，"
      f"请用示波器探头观测 Laser PMOD / MW DAC 输出 ...")
prog.acquire(soc, progress=True)
print("[完成] 波形播放结束。")


# ==============================================================================
# 4. 画出实际下发到板卡的脉冲序列 (方法 A：QICK 原生 plot_pulses)
# ==============================================================================
try:
    fig_dac = prog.plot_pulses()
    plt.suptitle("QICK DAC Pulse Synthesis (RamseyODMR: Init-pi/2-tau-pi/2-Read, real board)")
    plt.show()
except Exception as e:
    print(f"DAC波形细节绘制跳过: {e}")
