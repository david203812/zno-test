# QT3 testing
1. Make sure RFSoC4x2 board is on. It should display the `<RFSoC_IP>` on the led screen.
2. Make sure the oscilloscope is on, then connect to it @ `128.95.31.216/Instrument/novnc/vnc_auto.php`
3. Connect to RFSoC4x2 and start Pyro server @ `<RFSoC_IP>`
4. Click on `name_server.ipynb`, Run every cell.
5. Click on `qick_daemon.ipynb`, Run every cell.
6. Run tests //TODO

// add check version sync for server and client



### ODMR
- delay 200
- offset 100

### RABI
- delay 1000
- offset 200

### RAMSEY
- delay 500
- offset N/A

### CPMG
- delay 
- offset 380

phase analyze:
`python phase_analyze.py "usr_wf_datap.csv" -f 100`

### Waveform Verification CLI (`dawg-ver/verify_waveforms.py`)
Run from `dawg-ver/` after starting the Pyro server on the RFSoC4x2 and powering on the oscilloscope:

```bash
# List all registered waveform tests
python verify_waveforms.py --list

# Offline self-check using synthetic captures (no board or oscilloscope needed)
python verify_waveforms.py --all --dry-run

# Verify all registered sequences against live hardware + SCPI scope capture
python verify_waveforms.py --all --save-dir ./verify_out

# Verify one or more specific sequences
python verify_waveforms.py odmr
python verify_waveforms.py rabi --fixed-mw-ns 28.0
python verify_waveforms.py ramsey cpmg --n-pulses 2 --fixed-tau-ns 120

# Play waveform on the RFSoC without pulling scope captures via SCPI
python verify_waveforms.py odmr --skip-scope
```

Useful options:
- `--laser-ch C1` / `--mw-ch C2`: Oscilloscope channels wired to Laser PMOD and MW DAC.
- `--scale 100ns`: Override the default oscilloscope horizontal timebase.
- `--time-tol-ns 5.0`, `--freq-tol-mhz 2.0`, `--phase-tol-deg 5.0`: Pass/fail verification tolerances.
- `--save-dir <dir>`: Save comparison plots and `verify_summary.json`.
- Note: Confirm `*IDN?` and the Siglent SCPI dialect in `dawg-ver/scpi.py` (`fetch_waveform`, `wait_for_trigger`) on first lab run.
