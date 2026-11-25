import json, shutil, subprocess, cv2
from pathlib import Path
from common import render_to_images
from schemas import TableStructure

BASE_DIR = Path(__file__).resolve().parent
RUNNER_PATH = BASE_DIR / "runner.py"
PADDLE_PYTHON = BASE_DIR / ".venv_paddle" / "bin" / "python"

paddle_proc = None


def get_paddle_process():
    """Фоновый процесс PaddleOCR"""
    global paddle_proc
    if paddle_proc is None or paddle_proc.poll() is not None:
        paddle_proc = subprocess.Popen(
            [str(PADDLE_PYTHON), "-u", str(RUNNER_PATH)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace"
        )

        while True:
            line = paddle_proc.stdout.readline()
            if not line or "__PADDLE_READY__" in line:
                break
    return paddle_proc


def unload():
    """Выгрузка и очистка памяти"""
    global paddle_proc
    if paddle_proc is not None:
        paddle_proc.terminate()
        paddle_proc.wait()
        paddle_proc = None
        print("PaddleOCR выгружен из видеопамяти", flush=True)


def parse_with_paddle(file_path: str, lang: str = 'auto') -> dict:
    """Парсинг через Paddle"""
    pages = render_to_images(file_path)
    temp_in = Path("temp_paddle_in").resolve()
    temp_out = Path("temp_paddle_out").resolve()
    temp_in.mkdir(exist_ok=True)
    temp_out.mkdir(exist_ok=True)

    full_text = ""
    tables_data = []

    try:
        for i in range(len(pages)):
            img_path = temp_in / f"page_{i+1:04d}.png"
            cv2.imwrite(str(img_path), pages[i])

        proc = get_paddle_process()
        task = {"image_dir": str(temp_in), "out_dir": str(temp_out), "lang": lang}
        proc.stdin.write(json.dumps(task) + "\n")
        proc.stdin.flush()

        while True:
            line = proc.stdout.readline()
            if not line or "__PADDLE_DONE__" in line:
                break

        json_path = temp_out / "result.json"
        if json_path.exists():
            data = json.loads(json_path.read_text(encoding="utf-8"))
            full_text = data.get("markdown", "")
            for table in data.get("tables", []):
                tables_data.append(
                    TableStructure(
                        headers = table.get("headers", []),
                        cells = table.get("cells", []),
                        raw_html = table.get("raw_html")
                    )
                )
    finally:
        shutil.rmtree(temp_in, ignore_errors=True)
        shutil.rmtree(temp_out, ignore_errors=True)

    return {
        "markdown": full_text,
        "tables": tables_data
    }