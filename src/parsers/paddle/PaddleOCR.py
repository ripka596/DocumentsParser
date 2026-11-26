import json, shutil, cv2
from pathlib import Path
from common import render_to_images, htmlTable_to_markdown, merge_results
from parsers.worker import get_parser_process, unload_parser

BASE_DIR = Path(__file__).resolve().parent
RUNNER_PATH = BASE_DIR / "runner.py"
PADDLE_PYTHON = BASE_DIR / ".venv_paddle" / "bin" / "python"


def unload():
    """Выгрузка PaddleOCR"""
    unload_parser("paddle")


def parse_with_paddle(file_path: str, lang: str = 'auto') -> dict:
    """Парсинг через Paddle"""
    pages = render_to_images(file_path, max_width=1800, min_width=1600)

    temp_in = Path("temp_paddle_in").resolve()
    temp_out = Path("temp_paddle_out").resolve()
    temp_in.mkdir(exist_ok=True)
    temp_out.mkdir(exist_ok=True)

    chunk_results = []
    tables_data = []

    try:
        for i, (page_num, img) in enumerate(pages, start=1):
            img_path = temp_in / f"p{page_num:04d}_{i:04d}.png"
            cv2.imwrite(str(img_path), img)

        proc = get_parser_process("paddle", PADDLE_PYTHON, RUNNER_PATH)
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

            for page in data.get("pages", []):
                page_num = int(page["file"].split("_")[0][1:])
                page_parts = []

                for item in page["items"]:
                    if item["type"] == "table":
                        parsed = htmlTable_to_markdown(item["content"])
                        tables_data.append(parsed["structure"])
                        page_parts.append("\n" + parsed["markdown"] + "\n")
                    else:
                        page_parts.append(item["content"])

                chunk_results.append((page_num, "\n".join(page_parts).strip()))

    finally:
        shutil.rmtree(temp_in, ignore_errors=True)
        shutil.rmtree(temp_out, ignore_errors=True)

    return merge_results(chunk_results, parse_html=False, parsed_tables=tables_data)