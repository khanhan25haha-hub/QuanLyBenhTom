"""Điểm chạy demo trong PyCharm hoặc từ tệp mở nhanh ở thư mục Đồ Án 2."""
import argparse
import json
import os
from pathlib import Path
from shutil import which
import socket
import subprocess
import sys
import time
import urllib.request

from shrimp_ml import runtime


def open_in_chrome(address):
    chrome_on_path = which("chrome.exe")
    candidates = [
        Path(folder) / "Google/Chrome/Application/chrome.exe"
        for variable in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")
        if (folder := os.environ.get(variable))
    ]
    if chrome_on_path:
        candidates.append(Path(chrome_on_path))
    chrome = next((path for path in candidates if path.is_file()), None)
    if chrome is None:
        print(f"Không tìm thấy Google Chrome. Địa chỉ website: {address}", flush=True)
        return
    try:
        subprocess.Popen([str(chrome), "--new-tab", address])
    except OSError as error:
        print(f"Không mở được Google Chrome ({error}). Địa chỉ website: {address}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Chạy website đồ án nhận diện bệnh tôm trong mạng Wi-Fi")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    project = Path(__file__).resolve().parent
    python = project / ".venv/Scripts/python.exe"
    if not python.is_file():
        raise FileNotFoundError("Không tìm thấy Python của đồ án: " + str(python))
    try:
        last = json.loads((project / "work/server_pid.json").read_text("utf8"))
        prior = int(last.get("port",8502)) if last.get("project_root")==str(project) else None
    except (OSError,ValueError,TypeError):
        prior = None
    for port in range(8502, 8550):
        with socket.socket() as sock:
            try:
                sock.bind(("0.0.0.0",port))
            except OSError:
                if prior == port:
                    try:
                        with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health",timeout=1) as check:
                            if check.status == 200:
                                break
                    except OSError:
                        pass
                continue
            break
    else:
        raise RuntimeError("Không có cổng trống từ 8502 đến 8549")
    address = f"http://127.0.0.1:{port}"
    try:
        addresses = sorted({ip for ip in socket.gethostbyname_ex(socket.gethostname())[2] if not ip.startswith("127.")})
    except OSError:
        addresses = []
    urls = {"Trên máy này": address, **{"Trong mạng Wi-Fi " + str(i + 1): f"http://{ip}:{port}" for i, ip in enumerate(addresses)}}
    print("HỆ THỐNG HỖ TRỢ NHẬN DIỆN BỆNH TÔM", flush=True)
    for name, url in urls.items():
        print(name + ": " + url, flush=True)
    (project / "ĐỊA CHỈ WEBSITE TRONG MẠNG WI-FI.txt").write_text("\n".join(name + ": " + url for name, url in urls.items()) + "\nThiết bị khác cần kết nối cùng mạng và tường lửa cho phép Python trên mạng riêng.\n", encoding="utf-8")
    running = False
    try:
        with urllib.request.urlopen(address + "/_stcore/health", timeout=1) as response:
            running = response.status == 200
    except OSError:
        pass
    if running:
        try:
            previous = json.loads((project / "work/server_pid.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = {}
        if Path(previous.get("project_root", "")).resolve() != project:
            print("Cổng 8502 đang được ứng dụng khác sử dụng. Chưa khởi chạy bản mới.", flush=True)
            return 1
        print("Website đồ án đang chạy. Sử dụng phiên hiện có.", flush=True)
        if not args.no_browser:
            open_in_chrome(address)
        return 0
    process = subprocess.Popen([str(python), "-m", "streamlit", "run", str(project / "app.py"),
        "--server.address=0.0.0.0", f"--server.port={port}", "--server.headless=true", "--browser.gatherUsageStats=false"], cwd=project, env=os.environ.copy())
    (project / "work/server_pid.json").write_text(json.dumps({"port":port, "launcher_pid": os.getpid(), "server_pid": process.pid, "project_root": str(project), "urls": urls}, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        if not args.no_browser:
            for _ in range(180):
                if process.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(address + "/_stcore/health", timeout=1) as response:
                        if response.status == 200:
                            open_in_chrome(address)
                            break
                except OSError:
                    time.sleep(.5)
        return process.wait()
    except KeyboardInterrupt:
        process.terminate()
        process.wait(timeout=15)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
