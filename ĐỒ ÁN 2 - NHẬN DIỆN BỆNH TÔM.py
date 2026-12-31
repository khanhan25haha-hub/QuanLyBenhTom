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
    return subprocess.call([str(project / ".venv/Scripts/python.exe"), str(project / "Chạy đồ án nhận diện bệnh tôm.py"), *sys.argv[1:]], cwd=project)


if __name__ == "__main__":
    raise SystemExit(main())
