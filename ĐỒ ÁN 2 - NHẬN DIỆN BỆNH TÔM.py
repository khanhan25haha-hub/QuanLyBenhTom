"""Chọn tệp này trong PyCharm để mở website đồ án."""
from pathlib import Path
import subprocess
import sys


def main():
    parent = Path(__file__).resolve().parent
    projects = [folder for folder in parent.iterdir() if folder.is_dir() and not folder.is_symlink() and not folder.is_junction() and (folder / "app.py").is_file() and (folder / ".venv/Scripts/python.exe").is_file()]
    if len(projects) != 1:
        raise RuntimeError("Cần đúng một thư mục mã nguồn đồ án có app.py và .venv bên trong Đồ Án 2.")
    project = projects[0]
    import ctypes, hashlib
    try:
        for lib in ("msvcp140.dll", "msvcp140_atomic_wait.dll", "vcruntime140_threads.dll"):
            ctypes.WinDLL(lib, winmode=0x800)
    except OSError:
        installer = parent / "KiemThu/VC_redist.x64.exe"
        print("Windows thiếu thư viện Microsoft Visual C++ x64.", flush=True)
        if not installer.is_file() or hashlib.sha256(installer.read_bytes()).hexdigest().upper() != "DBCC159853D8B83C1DF0A0A698127AB98E926AF1B6DEE86E96F541DC94B34948":
            print("Cần tải bộ cài chính thức từ Microsoft.")
            return 1
        if ctypes.windll.user32.MessageBoxW(None,"Mở bộ cài Microsoft Visual C++ x64 đi kèm để bổ sung thư viện còn thiếu?", "Đồ án 2", 0x24) != 6:
            return 1
        if ctypes.windll.shell32.ShellExecuteW(None,"open",str(installer),None,None,1) <= 32:
            print("Hãy mở",installer)
        print("Sau khi cài xong, mở lại tệp CMD.")
        return 1
    home = project / "work/python312"
    venv = project / ".venv"
    def update(name, content):
        target = venv / name
        if not target.exists() or target.read_text("utf8") != content:
            temp = target.with_suffix("." + str(__import__("os").getpid()) + ".tmp")
            temp.write_text(content, encoding="utf8")
            temp.replace(target)
    update("pyvenv.cfg", f"home = {home}\ninclude-system-site-packages = false\nversion = 3.12.10\nexecutable = {home / 'python.exe'}\n")
    update("pip.ini", f"[global]\ncache-dir = {project / 'work/pip_cache'}\n")
    if sys.argv[1:] == ["--tests"]:
        return subprocess.call([str(venv / "Scripts/python.exe"), "-B", "-u", str(parent / "KiemThu/suite.py")], cwd=project)
    return subprocess.call([str(project / ".venv/Scripts/python.exe"), str(project / "Chạy đồ án nhận diện bệnh tôm.py"), *sys.argv[1:]], cwd=project)


if __name__ == "__main__":
    raise SystemExit(main())
