import json, shutil, cv2, re
from pathlib import Path
from utils import render_to_images, merge_results
from parsers.worker import get_parser_process, unload_parser

TELEOCR_DIR = Path.home() / "TeleOCR"
TELEOCR_PYTHON = TELEOCR_DIR / ".venv" / "bin" / "python"
RUNNER_PATH = Path(__file__).resolve().parent / "runner.py"


def unload():
    """Выгрузка TeleOCR"""
    unload_parser("teleocr")


def parse_with_teleocr(filepath: str, layout_mode: str = "Detection") -> dict:
    """Парсинг через TeleOCR ("Detection" or "Segmentation")"""
    pages = render_to_images(filepath, max_width=1800, min_width=1600)
    temp_in = Path("temp_teleocr_in").resolve()
    temp_out = Path("temp_teleocr_out").resolve()
    temp_in.mkdir(exist_ok=True)
    temp_out.mkdir(exist_ok=True)

    chunk_results = []
    try:
        for i, (page_num, img) in enumerate(pages, start=1):
            img_path = temp_in / f"p{page_num:04d}_{i:04d}.png"
            cv2.imwrite(str(img_path), img)

        proc = get_parser_process("teleocr", TELEOCR_PYTHON, RUNNER_PATH, cwd=TELEOCR_DIR)
        task = {
            "image_dir": str(temp_in),
            "out_dir": str(temp_out),
            "layout_mode": layout_mode
        }
        proc.stdin.write(json.dumps(task) +"\n")
        proc.stdin.flush()

        while True:
            line = proc.stdout.readline()
            if not line or "__TELEOCR_DONE__" in line:
                break
            
        for i, md_path in enumerate(sorted(temp_out.rglob("*.md")), start=1):
            text = md_path.read_text(encoding="utf-8").strip()
            if text:
                match = re.search(r"p(\d+)_\d+", str(md_path))
                page_num = int(match.group(1)) if match else i
                chunk_results.append((page_num, text))

    finally:
        shutil.rmtree(temp_in, ignore_errors=True)
        shutil.rmtree(temp_out, ignore_errors=True)

    return merge_results(chunk_results)