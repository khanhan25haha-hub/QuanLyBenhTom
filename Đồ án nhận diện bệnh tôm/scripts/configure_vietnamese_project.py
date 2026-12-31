"""Set Vietnamese PyCharm names and navigation without renaming dependencies."""
import html
import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
NAME = "Đồ án 2 - Hệ thống hỗ trợ nhận diện bệnh tôm"


def write_xml(path, root):
    ET.indent(root, space="  ")
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def configure(project, inner=False):
    idea = project / ".idea"
    idea.mkdir(exist_ok=True)
    (idea / ".name").write_text(NAME, encoding="utf-8")
    module_name = "Đồ án nhận diện bệnh tôm"
    module_file = idea / (module_name + ".iml")
    module = ET.Element("module", type="PYTHON_MODULE", version="4")
    manager = ET.SubElement(module, "component", name="NewModuleRootManager")
    content = ET.SubElement(manager, "content", url="file://$PROJECT_DIR$")
    relative_root = "" if inner else ROOT.name + "/"
    for excluded in [".venv", "data", "models", "experiments", "work"]:
        ET.SubElement(content, "excludeFolder", url="file://$PROJECT_DIR$/" + relative_root + excluded)
    legacy = PARENT / "shrimp_ml_thesis_project"
    if not inner and legacy.exists() and legacy.resolve() == ROOT.resolve() and legacy != ROOT:
        ET.SubElement(content, "excludeFolder", url="file://$PROJECT_DIR$/shrimp_ml_thesis_project")
    sdk_name = str(legacy / ".venv") if legacy.exists() else str(ROOT / ".venv")
    ET.SubElement(manager, "orderEntry", type="jdk", jdkName=sdk_name, jdkType="Python SDK")
    ET.SubElement(manager, "orderEntry", type="sourceFolder", forTests="false")
    write_xml(module_file, module)
    config = ET.Element("project", version="4")
    modules = ET.SubElement(ET.SubElement(config, "component", name="ProjectModuleManager"), "modules")
    ET.SubElement(modules, "module", fileurl="file://$PROJECT_DIR$/.idea/" + module_file.name, filepath="$PROJECT_DIR$/.idea/" + module_file.name)
    write_xml(idea / "modules.xml", config)
    misc_file = idea / "misc.xml"
    misc = ET.parse(misc_file).getroot() if misc_file.is_file() else ET.Element("project", version="4")
    sdk = misc.find("component[@name='ProjectRootManager']")
    if sdk is None:
        sdk = ET.SubElement(misc, "component", name="ProjectRootManager")
    sdk.set("version", "2"); sdk.set("project-jdk-name", sdk_name); sdk.set("project-jdk-type", "Python SDK")
    write_xml(misc_file, misc)
    for stale in idea.glob("*.iml"):
        if stale != module_file:
            stale.unlink()
    config = ET.Element("component", name="ProjectRunConfigurationManager")
    run = ET.SubElement(config, "configuration", default="false", name="Chạy đồ án nhận diện bệnh tôm", type="PythonConfigurationType", factoryName="Python")
    ET.SubElement(run, "module", name=module_name)
    options = {"SDK_HOME": str(ROOT / ".venv/Scripts/python.exe"), "WORKING_DIRECTORY": "$PROJECT_DIR$",
               "SCRIPT_NAME": "$PROJECT_DIR$/Chạy đồ án nhận diện bệnh tôm.py" if inner else "$PROJECT_DIR$/ĐỒ ÁN 2 - NHẬN DIỆN BỆNH TÔM.py",
               "PARAMETERS": "", "IS_MODULE_SDK": "false", "ADD_CONTENT_ROOTS": "true", "ADD_SOURCE_ROOTS": "true", "MODULE_MODE": "false"}
    for key, value in options.items():
        ET.SubElement(run, "option", name=key, value=value)
    envs = ET.SubElement(run, "envs")
    ET.SubElement(envs, "env", name="PYTHONUTF8", value="1")
    ET.SubElement(envs, "env", name="PYTHONDONTWRITEBYTECODE", value="1")
    ET.SubElement(run, "method", v="2")
    write_xml(idea / "runConfigurations/Chay_do_an_nhan_dien_benh_tom.xml", config)
    workspace = idea / "workspace.xml"
    if workspace.is_file():
        document = ET.parse(workspace)
        run_manager = document.getroot().find("component[@name='RunManager']")
        if run_manager is None:
            run_manager = ET.SubElement(document.getroot(), "component", name="RunManager")
        run_manager.set("selected", "Python.Chạy đồ án nhận diện bệnh tôm")
        write_xml(workspace, document.getroot())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--navigation-only", action="store_true")
    args = parser.parse_args()
    if not args.navigation_only:
        configure(ROOT, inner=True)
        configure(PARENT)
    targets = [
        ("Mở website trong PyCharm", "ĐỒ ÁN 2 - NHẬN DIỆN BỆNH TÔM.py"),
        ("Mở nhanh website", "MỞ WEBSITE ĐỒ ÁN.cmd"),
        ("Mã nguồn và môi trường Python", ROOT.name),
        ("Dữ liệu D1–D4 đã chia tập", ROOT.name + "/data/processed"),
        ("Dữ liệu gốc và nguồn tải", ROOT.name + "/data/raw"),
        ("Kết quả huấn luyện mới", ROOT.name + "/experiments/huan_luyen_2026-11-24"),
        ("Hồ sơ tra cứu và phiếu kết quả", ROOT.name + "/reports/casebook"),
        ("Nhật ký ao", ROOT.name + "/reports/pond_diary.csv"),
        ("Hướng dẫn và biên bản", ROOT.name + "/docs"),
    ]
    items = "".join(f'<li><a href="{html.escape(path, quote=True)}">{html.escape(title)}</a><small>{html.escape(str(PARENT / path))}</small></li>' for title, path in targets)
    page = f'<!doctype html><html lang="vi"><meta charset="utf-8"><title>Vị trí các tệp đồ án nhận diện bệnh tôm</title><style>body{{font:17px/1.6 Segoe UI,sans-serif;background:#0b2530;color:#e5f7f5;max-width:1000px;margin:40px auto;padding:0 24px}}a{{color:#77e5cf}}li{{margin:16px 0}}small{{display:block;color:#a5bec5;overflow-wrap:anywhere}}h1{{font-size:29px}}</style><h1>{NAME}</h1><p>Mở tệp <b>ĐỒ ÁN 2 - NHẬN DIỆN BỆNH TÔM.py</b> trong PyCharm, chọn cấu hình <b>Chạy đồ án nhận diện bệnh tôm</b> rồi bấm Run. Để mở nhanh, nhấp đúp <b>MỞ WEBSITE ĐỒ ÁN.cmd</b>.</p><ul>{items}</ul><p>Các thư mục kỹ thuật bên trong mã nguồn và thư viện .venv giữ định danh để Python, mô hình và tập dữ liệu tiếp tục hoạt động. Tên dự án, tệp mở, hướng dẫn và lối tắt sử dụng tiếng Việt. Thư mục trước đây mang tên shrimp_ml_thesis_project đã được chuyển sang tên tiếng Việt; manifest và hồ sơ lịch sử giữ thông tin tại thời điểm phát sinh, còn hướng dẫn này chỉ vị trí hiện hành.</p></html>'
    (PARENT / "HƯỚNG DẪN VỊ TRÍ CÁC TỆP.html").write_text(page, encoding="utf-8")
    mapping = [{"Tên dễ hiểu": title, "Đường dẫn": str(PARENT / path)} for title, path in targets]
    (ROOT / "reports/vi_tri_cac_tep_tieng_viet.json").write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Configured both PyCharm projects, Vietnamese entrypoints and file-location guide:", PARENT)


if __name__ == "__main__": main()
