"""
Shared board setup for the RFSoC4x2 pulse scripts (odmr.py, rabi.py, ramsey.py, cpmg.py).

* Loads hardware parameters from the environment (optionally from a .env file).
* Provides connect_board(), which connects to the QICK Pyro4 server and returns
  (soc, soccfg). It also records the board's tProc clock.
* Provides the ns -> tProc register tick helpers (ns_to_treg, ns_to_offset,
  tau_ns_to_half_gap_treg). They depend on the tProc clock, so they can only be
  used after connect_board() has been called.
* Provides build_default_config(), the NVConfiguration shared by all four scripts.

Import this module BEFORE reading any of the exported constants.
"""

import os

try:  # optional: pip install python-dotenv. Otherwise export the vars yourself.
    from dotenv import load_dotenv

    load_dotenv()  # shell variables take precedence over .env
except ImportError:
    pass

import Pyro4
from qick import QickConfig
import qickdawg as qd


def _env(name, cast=str):
    try:
        return cast(os.environ[name])
    except KeyError:
        raise RuntimeError(
            f"Missing environment variable {name}. Define it in .env "
            f"(and load it, e.g. `set -a; source .env; set +a`)."
        ) from None


# string to bool helper function
def strtobool(s):
    if s == "true":
        return True
    elif s == "false":
        return False
    else:
        raise ValueError(f"Not support bool value {s}")


# ---- values taken from .env -------------------------------------------------
BOARD_IP = _env("BOARD_IP")
NS_PORT = _env("NS_PORT", int)
PROXY_NAME = _env("PROXY_NAME")
DAC_OFFSET_NS = _env("DAC_OFFSET_NS", float)
MW_CHANNEL = _env("MW_CHANNEL", int)
ADC_CHANNEL = _env("ADC_CHANNEL", int)
LASER_PMOD = _env("LASER_PMOD", int)
MW_NQZ = _env("MW_NQZ", int)
DEV = _env("DEV", strtobool)

# ---- timing shared by all sequences ----------------------------------------
T_INIT_NS = 50000.0  # Init laser pulse width
T_DARK_NS = 300.0  # dark gaps around the MW sequence (must exceed DAC_OFFSET_NS by >= ~50 ns)
T_READ_NS = 150000.0  # Read laser pulse width / ADC integration window
T_DELAY_NS = 200.0

if DEV:
    T_INIT_NS = 200.0
    T_READ_NS = 200.0

# ---- tProc clock (filled in by connect_board) ------------------------------
_tproc_clk_mhz = None
_ns_per_tick = None


def connect_board():
    """Connect to the RFSoC4x2 through the Pyro4 name server.

    Also registers the connection on qickdawg (qd.soc / qd.soccfg).

    Returns
    -------
    soc    : Pyro4 proxy of the QICK server running on the board
    soccfg : QickConfig describing the board's firmware
    """
    Pyro4.config.SERIALIZER = "pickle"
    Pyro4.config.PICKLE_PROTOCOL_VERSION = 4
    Pyro4.config.SERIALIZERS_ACCEPTED = {"pickle"}

    print(
        f"[Connect] Connecting to RFSoC4x2 @ {BOARD_IP}:{NS_PORT} (proxy='{PROXY_NAME}') ..."
    )
    ns = Pyro4.locateNS(host=BOARD_IP, port=NS_PORT)
    soc = Pyro4.Proxy(ns.lookup(PROXY_NAME))
    soccfg = QickConfig(soc.get_cfg())

    print(soccfg)

    qd.soc = soc
    qd.soccfg = soccfg

    global _tproc_clk_mhz, _ns_per_tick
    _tproc_clk_mhz = soccfg["tprocs"][0]["f_time"]  # tProc clock of the real board
    _ns_per_tick = 1000.0 / _tproc_clk_mhz
    return soc, soccfg


# ---- tProc timing helpers (require connect_board() first) -------------------
def tproc_clk_mhz():
    """tProc clock frequency in MHz."""
    if _tproc_clk_mhz is None:
        raise RuntimeError("tProc clock unknown: call connect_board() first.")
    return _tproc_clk_mhz


def ns_per_tick():
    """Duration of one tProc tick in ns."""
    if _ns_per_tick is None:
        raise RuntimeError("tProc clock unknown: call connect_board() first.")
    return _ns_per_tick


def ns_to_treg(t_ns, min_ticks=3):
    """ns -> tProc register ticks, for pulse/window lengths.

    QICK requires a length of at least 3 ticks, hence the default min_ticks.
    """
    return max(min_ticks, round(t_ns / ns_per_tick()))


def ns_to_offset(t_ns):
    """ns -> tProc ticks for pure time offsets (may be 0)."""
    return max(0, round(t_ns / ns_per_tick()))


def tau_ns_to_half_gap_treg(tau_ns, n):
    """Total free-evolution time tau (ns) -> half-gap g = tau/(2N) in ticks (tau = 2*N*g)."""
    return ns_to_treg(tau_ns / (2.0 * n))


def build_default_config(reps):
    """Return the default NVConfiguration (requires connect_board() first).

    reps : number of waveform repetitions (script-specific)
    """
    cfg = qd.NVConfiguration()
    cfg.test = False
    cfg.mw_readout_channel = 1
    cfg.ddr4 = False
    cfg.adc_channel = ADC_CHANNEL
    cfg.mw_channel = MW_CHANNEL
    cfg.mw_nqz = MW_NQZ
    cfg.mw_gain = 15000  # start low, increase as needed
    cfg.reps = reps
    cfg.laser_gate_pmod = LASER_PMOD

    cfg.init_treg = ns_to_treg(T_INIT_NS)
    cfg.dark_pre_treg = ns_to_treg(T_DARK_NS)
    cfg.dark_post_treg = ns_to_treg(T_DARK_NS)
    cfg.read_treg = ns_to_treg(T_READ_NS)
    cfg.relax_delay_treg = ns_to_treg(T_DELAY_NS)
    return cfg


if __name__ == "main":
    soc, soccfg = connect_board()
    print(build_default_config(1).__dict__)
