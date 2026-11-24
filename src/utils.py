import pypdfium2 as pdfium, numpy as np, pandas as pd, cv2, gc

from io import StringIO
from pptx import Presentation

from docling.document_converter import DocumentConverter
import paddle, os, subprocess, ollama, shutil
from paddleocr import PPStructureV3, PaddleOCR
from schemas import TableStructure

WSL_FALCON_DIR = "~/Falcon-Perception"
WSL_FALCON_PYTHON = ".venv/bin/python"

WSL_TELEOCR_DIR = "~/TeleOCR"
WSL_TELEOCR_PYTHON = ".venv/bin/python"
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
FALCON = os.path.join(CURRENT_DIR, "falcon.py")


doc_converter = DocumentConverter()
paddle_engines = {}
ocr_engines = {}


def create_structure_engine(lang: str) -> PPStructureV3:
    return PPStructureV3(
        lang=lang,
        device="gpu",
        use_formula_recognition=False,
        use_seal_recognition=False,
        text_det_unclip_ratio=1.25,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False
    )


def create_ocr_engine(lang: str) -> PaddleOCR:
    return PaddleOCR(
        lang=lang,
        device="gpu",
        text_det_box_thresh=0.5,
        text_det_unclip_ratio=1.68,
        text_det_limit_side_len=1500,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False
    )


def get_paddle_engine(lang: str) -> PPStructureV3:
    """Выбор табличного движка"""
    target_lang = "ru" if lang == "auto" else lang
    if target_lang not in paddle_engines:
        paddle_engines[target_lang] = create_structure_engine(target_lang)
    return paddle_engines[target_lang]


def get_ocr_engine(lang: str) -> PaddleOCR:
    """Выбор движка OCR"""
    target_lang = "ru" if lang == "auto" else lang
    if target_lang not in ocr_engines:
        ocr_engines[target_lang] = create_ocr_engine(target_lang)
    return ocr_engines[target_lang]


def detect_lang(text: str) -> str:
    """Определение языка текста"""
    ru_count, en_count = 0, 0
    for c in text.lower():
        if "а" <= c <= "я" or c == "ё":
            ru_count += 1
        elif "a" <= c <= "z":
            en_count += 1
    if en_count > ru_count:
        return "en"
    return "ru"


def is_scanned_pdf(file_path: str) -> bool:
    """Проверка не является ли pdf набором изображений"""
    try:
        pdf = pdfium.PdfDocument(file_path)
        total_pages = len(pdf)
        if total_pages == 0:
            pdf.close()
            return True
        
        empty_pages = 0
        for page in pdf:
            textpage = page.get_textpage()
            page_text = textpage.get_text_range().strip()
            textpage.close()
            page.close()

            if len(page_text) < 40:
                empty_pages += 1

        pdf.close()

        return (empty_pages / total_pages) >= 0.3
    except Exception:
        return True


def is_scanned_pptx(file_path: str) -> bool:
    """Проверка не является ли презентация набором изображений"""
    try:
        prs = Presentation(file_path)
        total_slides = len(prs.slides)
        if total_slides == 0:
            return True

        empty_slides = 0
        for slide in prs.slides:
            slide_text = ""
            for shape in slide.shapes:
                if shape.has_text_frame:
                    slide_text += shape.text_frame.text
                elif shape.has_table:
                    for row in shape.table.rows:
                        for cell in row.cells:
                            slide_text += cell.text
            if len(slide_text.strip()) < 40:
                empty_slides += 1

        return (empty_slides / total_slides) >= 0.3
    except Exception:
        return False


def prepare_images(img: np.ndarray) -> list:
    """Подготовка изображений для OCR"""
    if img is None:
        return []

    h, w = img.shape[:2]
    step = int(w*0.8)
    if h <= int(w*1.5):
        return [img]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    row_stds = gray.std(axis=1)

    chunks = []
    y = 0
    while y < h:
        if y + step >= h - 200:
            chunks.append(img[y:h])
            break
        start = max(y + 200, y + step - 250)
        end = min(h-10, y+step+250)
        best_y = start + int(np.argmin(row_stds[start:end]))
        chunks.append(img[y:best_y])
        y = best_y

    return chunks


def render_to_images(file_path: str) -> list:
    """Рендер в список изображений"""
    ext = file_path.lower().split(".")[-1]
    images = []

    if ext == "pdf":
        pdf = pdfium.PdfDocument(file_path)
        for page in pdf:
            page_w = page.get_width()
            page_h = page.get_height()
            if page_h > page_w * 1.42:
                scale = min(3.0, 2000/max(1, page_w))
            else:
                scale = min(2.5, 2000/max(1, max(page_w, page_h)))
            
            bitmap = page.render(scale=max(1.0, scale))
            pil_image = bitmap.to_pil()
            img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
            images.extend(prepare_images(img))

            bitmap.close()
            pil_image.close()
            page.close()
        pdf.close()

    elif ext == "pptx":
        prs = Presentation(file_path)
        for slide in prs.slides:
            for shape in slide.shapes:
                try:
                    raw = np.frombuffer(shape.image.blob, dtype=np.uint8)
                    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                    images.extend(prepare_images(img))
                except Exception:
                    continue

    else:
        raw = np.fromfile(file_path, dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        images.extend(prepare_images(img))

    return images


def htmlTable_to_markdown(table: str) -> dict:
    """Конвертация HTML таблицы в markdown"""
    try:
        df = pd.read_html(StringIO(table))[0].fillna("").astype(str)

        if list(df.columns) == list(range(len(df.columns))) and not df.empty:
            headers = df.iloc[0].tolist()
            cells = df.iloc[1:].values.tolist()
        else:
            headers = [str(col) for col in df.columns]
            cells = df.values.tolist()

        headers = [h.replace("\n", " ").replace("|", "/").strip() for h in headers]
        clean_cells = []
        for row in cells:
            clean_cells.append([c.replace("\n", " ").replace("|", "/").strip() for c in row])

        md_lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"]*len(headers)) + " |"
            ]
        
        for row in clean_cells:
            md_lines.append("| " + " | ".join(row) + " | ")

        return {
            "structure": TableStructure(headers=headers, cells=clean_cells, raw_html=table),
            "markdown": "\n".join(md_lines)
        }
    except Exception:
        return {
            "structure": TableStructure(raw_html=table),
            "markdown": table
        }


def parse_with_docling(file_path: str) -> dict:
    """Парсинг через Docling"""
    result = doc_converter.convert(file_path)
    md_text = result.document.export_to_markdown()

    tables_data = []
    for table in result.document.tables:
        df = table.export_to_dataframe(doc=result.document)
        df = df.dropna(how="all").dropna(axis=1, how="all").replace([np.inf, -np.inf], "").fillna("").astype(str)

        if not df.empty:
            headers = [str(col) for col in df.columns]
            cells = df.values.tolist()
            tables_data.append(TableStructure(headers=headers, cells=cells))

    return {
        "markdown": md_text,
        "tables": tables_data
    }


def parse_with_paddle(file_path: str, lang: str = 'auto') -> dict:
    """Парсинг через Paddle"""
    structure_engine = get_paddle_engine(lang)
    ocr_engine = get_ocr_engine(lang)

    pages = render_to_images(file_path)
    full_markdown_parts = []
    tables_data = []

    while pages:
        img = pages.pop(0)
        if img.shape[1] < 1800:
            img = cv2.resize(img, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_LANCZOS4)
        page_items = []
        results = structure_engine.predict(img)

        for res in results:
            if not isinstance(res, dict):
                continue

            table_y_coords = []
            for item in res.get("layout_det_res", {}).get("boxes", []):
                if isinstance(item, dict) and "table" in str(item.get("label", "")).lower():
                    box = item.get("coordinate", [])
                    if len(box) >= 4:
                        cv2.rectangle(img, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (255, 255, 255), -1)
                        table_y_coords.append(int(box[1]))

            tables_list = res.get("table_res_list", [])
            for i in range(len(tables_list)):
                table = tables_list[i]
                if isinstance(table, dict) and table.get("pred_html"):
                        parsed = htmlTable_to_markdown(table.get("pred_html"))
                        tables_data.append(parsed["structure"])
                        y_pos = table_y_coords[i] if i < len(table_y_coords) else 0
                        page_items.append([y_pos, "\n" + parsed["markdown"] + "\n"])

        ocr_results = ocr_engine.predict(img)
        for res in ocr_results:
            texts = res.get("rec_texts", [])
            polys = res.get("rec_polys", [])
            current_line = []
            line_y = None

            for i in range(len(texts)):
                word = str(texts[i].strip())
                if not word:
                    continue
                y = int(polys[i][0][1]) if i < len(polys) else 0

                if line_y is None or abs(y-line_y) <= 20:
                    current_line.append(word)
                    if line_y is None:
                        line_y = y
                else:
                    page_items.append([line_y, " ".join(current_line)])
                    current_line = [word]
                    line_y = y

            if current_line:
                page_items.append([line_y, " ".join(current_line)])

        def get_y(item):
            return item[0]
        
        page_items.sort(key=get_y)

        page_text = "\n".join(text for _, text in page_items).strip()
        if page_text:
            full_markdown_parts.append(page_text)

        del img, results, ocr_results
        gc.collect()
        paddle.device.cuda.empty_cache()

    return {
        "markdown": "\n\n".join(full_markdown_parts),
        "tables": tables_data
    }


def win_to_wsl(path: str) -> str:
    """Перевод win пути в wsl путь"""
    abs_path = os.path.abspath(path)
    drive = abs_path[0].lower()
    rest = abs_path[2:].replace("\\", "/")
    return f"/mnt/{drive}{rest}"


def parse_with_ollama(filepath: str, model: str = "Qwen3-VL-4B-Instruct") -> dict:
    """Парсинг через VLM в ollama"""
    pages = render_to_images(filepath)
    full_markdown_parts = []

    prompt = (
        "Перепиши весь текст и все таблицы с этого изображения в чистый Markdown. "
        "Сохраняй исходный язык (русский/английский), ничего не придумывай и не добавляй комментариев от себя."
    )

    while pages:
        img = pages.pop(0)
        _, buffer = cv2.imencode(".png", img)

        response = ollama.generate(
            model=model,
            prompt=prompt,
            images=[buffer.tobytes()]
        )
        page_text = response["response"].strip()
        if page_text:
            full_markdown_parts.append(page_text)

    ollama.generate(model=model, keep_alive=0)
    return {
        "markdown": "\n\n".join(full_markdown_parts),
        "tables": []
    }


def parse_with_falcon(filepath: str, use_layout: bool = False) -> dict:
    """Парсинг через Falcon-Perception"""
    pages = render_to_images(filepath)
    temp_in = "temp_falcon_in"
    temp_out = "temp_falcon_out"
    os.makedirs(temp_in, exist_ok=True)
    os.makedirs(temp_out, exist_ok=True)

    runner = win_to_wsl(FALCON)
    full_markdown_parts = []
    try:
        for i in range(len(pages)):
            if pages[i].shape[1] > 1024:
                scale = 1024 / pages[i].shape[1]
                pages[i] = cv2.resize(pages[i], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

            img_path = os.path.join(temp_in, f"page_{i+1:04d}.png")
            cv2.imwrite(img_path, pages[i])

        wsl_in = win_to_wsl(temp_in)
        wsl_out = win_to_wsl(temp_out)
        task_flag = "--task ocr_layout" if use_layout else ""

        cmd = [
            "wsl", "bash", "-c",
            f'cd {WSL_FALCON_DIR} && {WSL_FALCON_PYTHON} -u "{runner}" '
            f'--image-dir "{wsl_in}" --out-dir "{wsl_out}" --dtype bfloat16 '
            f'--flex-attn-safe --cudagraph --compile {task_flag}'
        ]

        result = subprocess.run(cmd)

        if result.returncode != 0:
            print("Ошибка Falcon-Perception: ", result.stderr)

        md_path = os.path.join(temp_out, "result.md")
        if os.path.exists(md_path):
            with open(md_path, "r", encoding="utf-8") as f:
                full_markdown_parts.append(f.read().strip())


    finally:
        shutil.rmtree(temp_in, ignore_errors=True)
        shutil.rmtree(temp_out, ignore_errors=True)

    return {
        "markdown": "\n\n".join(full_markdown_parts),
        "tables": []
    }


def parse_with_teleocr(filepath: str, layout_mode: str = "Detection") -> dict:
    """Парсинг через TeleOCR ("Detection" or "Segmentation")"""
    pages = render_to_images(filepath)
    temp_in = "temp_teleocr_in"
    temp_out = "temp_teleocr_out"
    os.makedirs(temp_in, exist_ok=True)
    os.makedirs(temp_out, exist_ok=True)

    full_markdown_parts = []
    try:
        for i in range(len(pages)):
            img_path = os.path.join(temp_in, f"page_{i+1:04d}.png")
            cv2.imwrite(img_path, pages[i])

        wsl_in = win_to_wsl(temp_in)
        wsl_out = win_to_wsl(temp_out)

        cmd = [
            "wsl", "bash", "-c",
            f'cd {WSL_TELEOCR_DIR} && {WSL_TELEOCR_PYTHON} infer.py '
            f'--image_sub_path "{wsl_in}" '
            f'--result_save_path "{wsl_out}" '
            f'--use_async --override '
            f'model_path="StarDoc-AI/TeleOCR" '
            f'BACKEND="vllm-async-engine" '
            f'LAYOUT_MODE="{layout_mode}" '
            f'GPU_MEMORY_UTILIZATION=0.75'
        ]
        results = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace"
            )
        if results.returncode != 0 :
            print("Ошибка TeleOCR: ", results.stderr)

        md_files = []
        for root, _, files in os.walk(temp_out):
            for fname in files:
                if fname.endswith(".md"):
                    md_files.append(os.path.join(root, fname))
        md_files.sort()

        for md_path in md_files:
            with open(md_path, "r", encoding="utf-8") as f:
                text = f.read().strip()
                if text:
                    full_markdown_parts.append(text)

    finally:
        shutil.rmtree(temp_in, ignore_errors=True)
        shutil.rmtree(temp_out, ignore_errors=True)

    return {
        "markdown": "\n\n".join(full_markdown_parts),
        "tables": []
    }