"""只读查看 JAKA TCP 10004 的六维力。每一行输出一帧 JSON。"""
import argparse
import json
import math
from pathlib import Path
import socket
import sys
import time
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.drivers.native_sdk import observation_from_status
from src.drivers.status_10004 import StatusDecoder


def read_frame(sock, decoder):
    # read_chunk 在新请求时只发送一次 {"cmdName":"data_request"}。
    # 响应可被拆成多个 TCP 块，等收到完整的 zlib 流才返回。
    while True:
        frames, stamp, _ = decoder.read_chunk(sock)
        if frames:
            if len(frames) != 1 or decoder.pending:
                raise ValueError("单次请求收到多份响应")
            return frames[0], stamp


def show(frame, stamp, full):
    if full:
        print(json.dumps(frame, ensure_ascii=False), flush=True)
    sensor = frame.get("torqsensor")
    if not sensor or len(sensor) < 2 or len(sensor[1]) < 4:
        raise ValueError("报文缺少完整的 torqsensor 字段")
    working, error = sensor[1][:2]
    if working != 1 or error != 0 or frame.get("errcode") not in (0, "0x0"):
        raise ValueError(f"控制柜 errcode={frame.get('errcode')}, 传感器 working={working}, error={error}")
    if not full:
        # 与实际控制器共用解析器，contact 取 [1][2]，raw 取 [1][3]。
        force = observation_from_status(frame, stamp)["force"]
        print(json.dumps({
            "host_monotonic_s": stamp,
            "axes": ["Fx_N", "Fy_N", "Fz_N", "Mx_Nm", "My_Nm", "Mz_Nm"],
            "raw": force["raw"],
            "contact": force["contact"],
        }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ip", help="控制柜 IP，读取 TCP 10004")
    group.add_argument("--replay", type=Path, help="离线读取一帧 .zlib 文件")
    parser.add_argument("--count", type=int, default=1, help="实时读取帧数，默认 1")
    parser.add_argument("--interval", type=float, default=0.1, help="相邻请求之间等待的秒数，默认 0.1")
    parser.add_argument("--full", action="store_true", help="显示解压后的完整状态 JSON")
    args = parser.parse_args()
    if args.count < 1 or not math.isfinite(args.interval) or args.interval < 0:
        parser.error("帧数应为正整数，等待时间应为非负有限数值")
    decoder = StatusDecoder()
    if args.replay is not None:
        frames = decoder.feed(args.replay.read_bytes())
        if len(frames) != 1 or decoder.pending:
            raise ValueError("回放文件应包含一帧完整的 zlib 数据")
        show(frames[0], None, args.full)
        return
    with socket.create_connection((args.ip, 10004), timeout=2) as sock:
        for i in range(args.count):
            if i:
                time.sleep(args.interval)
            frame, stamp = read_frame(sock, decoder)
            show(frame, stamp, args.full)


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, RuntimeError, ValueError, zlib.error) as exc:
        sys.exit(f"读取失败，{exc}")
