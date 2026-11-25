import json, os, shutil, signal, subprocess, cv2
from pathlib import Path
from common import render_to_images, extract_html

TELEOCR_DIR = Path.home() / "TeleOCR"
TELEOCR_PYTHON = TELEOCR_DIR / ".venv" / "bin" / "python"
RUNNER_PATH = Path(__file__).resolve().parent / "runner.py"

teleocr_proc = None


def get_teleocr_process():
    """Запуск фонового процесса teleocr в vllm"""
    global teleocr_proc 
    if teleocr_proc is None or teleocr_proc.poll() is not None:
        teleocr_proc = subprocess.Popen(
            [str(TELEOCR_PYTHON), "-u", str(RUNNER_PATH)],
            cwd=TELEOCR_DIR,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace",
            start_new_session=True
        )
        while True:
            line = teleocr_proc.stdout.readline()
            if not line or "__TELEOCR_READY__" in line:
                break
    return teleocr_proc


def unload():
    """Выгрузка TeleOCR из видеопамяти"""
    global teleocr_proc
    if teleocr_proc is not None:
        try:
            os.killpg(teleocr_proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        teleocr_proc.wait()
        teleocr_proc = None
        print("TeleOCR выгружен из видеопамяти", flush=True)


def parse_with_teleocr(filepath: str, layout_mode: str = "Detection") -> dict:
    """Парсинг через TeleOCR ("Detection" or "Segmentation")"""
    pages = render_to_images(filepath)
    temp_in = Path("temp_teleocr_in").resolve()
    temp_out = Path("temp_teleocr_out").resolve()
    temp_in.mkdir(exist_ok=True)
    temp_out.mkdir(exist_ok=True)

    full_markdown_parts = []
    try:
        for i in range(len(pages)):
            img_path = temp_in / f"page_{i+1:04d}.png"
            cv2.imwrite(str(img_path), pages[i])

        proc = get_teleocr_process()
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
            
        for md_path in sorted(temp_out.rglob("*.md")):
            text = md_path.read_text(encoding="utf-8").strip()
            if text:
                full_markdown_parts.append(text)

    finally:
        shutil.rmtree(temp_in, ignore_errors=True)
        shutil.rmtree(temp_out, ignore_errors=True)

    return extract_html("\n\n".join(full_markdown_parts))