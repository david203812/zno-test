#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import socket
import sys
import time

remote_ip = "128.95.31.216"  # instrument ip
port = 5025  # SCPI port


def SocketConnect():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(5)  # 5s timeout
        s.connect((remote_ip, port))
    except socket.error as e:
        print(f"Failed to connect to {remote_ip}:{port} - {e}")
        sys.exit(1)
    return s


def SocketQuery(sock, cmd):
    try:
        sock.sendall(cmd + b"\n")
        time.sleep(1)
        reply = sock.recv(4096)
    except socket.error as e:
        print(f"Query failed: {e}")
        sys.exit(1)
    return reply.decode("utf-8", errors="replace").strip()


def SocketClose(sock):
    sock.close()
    time.sleep(0.3)


def main():
    s = SocketConnect()
    try:
        for count in range(10):
            qStr = SocketQuery(s, b"*IDN?")
            print(f"{count}:: {qStr}")
    finally:
        SocketClose(s)

    input('Press "Enter" to exit')


def SocketSend(sock, cmd):
    """Send a SCPI command without waiting for a reply from the instrument."""
    try:
        sock.sendall(cmd + b"\n")
        time.sleep(0.1)
    except socket.error as e:
        print(f"Send failed: {e}")
        sys.exit(1)


def set_trigger(mode="SING"):
    s = SocketConnect()
    try:
        cmd = f"TRIG:MODE {mode}"
        SocketSend(s, cmd.encode())
    except Exception as e:
        print(f"Failed: {e}")
    finally:
        SocketClose(s)


def set_scale(scale):
    d = {"20ns": "2.00E-08", "50ns": "5.00E-08", "100ns": "1.00E-07", "5us": "5.00E-06"}
    s = SocketConnect()
    try:
        cmd = f":TIMebase:SCALe {d.get(scale, '1.00')}"
        SocketSend(s, cmd.encode())

        # Optional: query back the setting to verify it took effect
        current_scale = SocketQuery(s, b":TIMebase:SCALe?")
        print("Current scale:", current_scale)
    except Exception as e:
        print(f"Failed: {e}")
    finally:
        SocketClose(s)


def _connect_or_raise(ip=remote_ip, port_num=port, timeout_s=5.0):
    """Open a TCP socket to the oscilloscope without calling sys.exit on error."""
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout_s)
        sock.connect((ip, port_num))
        return sock
    except OSError as exc:
        raise ConnectionError(f"Failed to connect to oscilloscope {ip}:{port_num}: {exc}") from exc


def _recv_exact(sock, n_bytes):
    """Receive exactly n_bytes from a TCP socket across multiple chunks."""
    chunks = []
    remaining = n_bytes
    while remaining > 0:
        chunk = sock.recv(min(65536, remaining))
        if not chunk:
            raise ConnectionError("Oscilloscope closed connection during binary transfer")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def query_text(sock, cmd):
    """Send an ASCII SCPI query and return the stripped response line."""
    payload = cmd.encode("ascii") if isinstance(cmd, str) else cmd
    if not payload.endswith(b"\n"):
        payload += b"\n"
    sock.sendall(payload)
    buf = bytearray()
    while True:
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf.extend(chunk)
        if b"\n" in chunk:
            break
    return buf.decode("utf-8", errors="replace").strip()


def query_binary_block(sock, cmd):
    """Send a SCPI query and read an IEEE 488.2 definite-length binary block (#<n><len><data>)."""
    payload = cmd.encode("ascii") if isinstance(cmd, str) else cmd
    if not payload.endswith(b"\n"):
        payload += b"\n"
    sock.sendall(payload)

    # Read up to '#' and the digit count
    prefix = bytearray()
    while True:
        b = _recv_exact(sock, 1)
        prefix.extend(b)
        if b == b"#":
            break
    n_digits = int(_recv_exact(sock, 1).decode("ascii"))
    if n_digits <= 0:
        raise ValueError(f"Unsupported IEEE 488.2 indefinite block header: #{n_digits}")
    data_len = int(_recv_exact(sock, n_digits).decode("ascii"))
    data = _recv_exact(sock, data_len)

    # Drain trailing newline if present
    try:
        sock.settimeout(0.05)
        sock.recv(16)
    except OSError:
        pass
    finally:
        sock.settimeout(5.0)
    return data


def identify_scope(ip=remote_ip, port_num=port):
    """Query *IDN? from the oscilloscope and return the identification string."""
    sock = _connect_or_raise(ip, port_num)
    try:
        return query_text(sock, "*IDN?")
    finally:
        sock.close()


def wait_for_trigger(timeout_s=10.0, poll_interval_s=0.1, ip=remote_ip, port_num=port):
    """Poll the oscilloscope until single-shot acquisition completes.

    TODO: Verify the status query for your exact Siglent model after running *IDN?
    (e.g., ':TRIGger:STATus?' returning 'Stop' vs 'INR?').
    """
    sock = _connect_or_raise(ip, port_num)
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            status = query_text(sock, ":TRIGger:STATus?").upper()
            if "STOP" in status:
                return True
            time.sleep(poll_interval_s)
        raise TimeoutError(f"Oscilloscope did not trigger within {timeout_s:.1f} s")
    finally:
        sock.close()


def fetch_waveform(channel="C1", ip=remote_ip, port_num=port):
    """Pull a captured waveform from the oscilloscope and convert it to (t_s, v_volts).

    TODO: Confirm exact Siglent SCPI dialect with *IDN? at the lab:
      - Newer SDS2000X+/SDS1000X-HD: ':WAVeform:SOURce C1', ':WAVeform:DATA?', ':WAVeform:PREamble?'
      - Older SDS1000X-E / SDS2000X: 'C1:WF? DAT2', 'C1:VDIV?', 'C1:OFST?', 'SARA?'
    """
    import numpy as np

    sock = _connect_or_raise(ip, port_num)
    try:
        # Skeleton implementation targeting Siglent ':WAVeform:*' SCPI commands;
        # update command strings here if *IDN? indicates legacy 'Cx:WF? DAT2' syntax.
        sock.sendall(f":WAVeform:SOURce {channel}\n".encode("ascii"))
        sock.sendall(b":WAVeform:WIDTh BYTE\n")
        vdiv = float(query_text(sock, f":{channel}:VDIV?").split()[-1].rstrip("V"))
        ofst = float(query_text(sock, f":{channel}:OFST?").split()[-1].rstrip("V"))
        sara = float(query_text(sock, ":ACQuire:SRATe?").split()[-1].rstrip("Sa/s"))
        raw_bytes = query_binary_block(sock, ":WAVeform:DATA?")

        codes = np.frombuffer(raw_bytes, dtype=np.int8).astype(np.float64)
        # Siglent 8-bit scaling: V = code * (vdiv / 25) - ofst (verify grid factor for model)
        volts = codes * (vdiv / 25.0) - ofst
        dt = 1.0 / sara
        t_s = np.arange(len(volts), dtype=np.float64) * dt
        return t_s, volts
    finally:
        sock.close()


if __name__ == "__main__":
    main()
