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
    """只发送设置命令，不等待仪器回复"""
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

        # 可选：发送查询命令验证是否设置成功
        current_scale = SocketQuery(s, b":TIMebase:SCALe?")
        print("Current scale:", current_scale)
    except Exception as e:
        print(f"Failed: {e}")
    finally:
        SocketClose(s)


if __name__ == "__main__":
    main()
