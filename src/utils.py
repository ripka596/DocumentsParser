import pypdfium2 as pdfium, numpy as np, cv2, pandas as pd, re
from io import StringIO
from schemas import TableStructure, PageContent
from pptx import Presentation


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


def prepare_images(img: np.ndarray, max_width: int=0, min_width: int=0) -> list:
    """Подготовка изображений для OCR"""
    if img is None:
        return []

    w = img.shape[1]
    if max_width and w > max_width:
        scale = max_width / w
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    elif min_width and w < min_width:
        scale = min(2.0, min_width / w)
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)

    h, w = img.shape[:2]
    step = int(w*1.3)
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
        if start >= end:
            chunks.append(img[y:h])
            break
        best_y = start + int(np.argmin(row_stds[start:end]))
        chunks.append(img[y:best_y])
        y = best_y

    return chunks


def render_to_images(file_path: str, max_width: int=2000, min_width: int=0) -> list:
    """Рендер в список: номер страницы, изображение"""
    ext = file_path.lower().split(".")[-1]
    images = []

    if ext == "pdf":
        pdf = pdfium.PdfDocument(file_path)
        for page_num, page in enumerate(pdf, start=1):
            page_w = page.get_width()
            scale = max(0.25, min(3.0, max_width / max(1, page_w)))
            bitmap = page.render(scale=scale)
            pil_image = bitmap.to_pil()
            img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

            for chunk in prepare_images(img):
                images.append((page_num, chunk))

            bitmap.close()
            pil_image.close()
            page.close()
        pdf.close()

    elif ext == "pptx":
        prs = Presentation(file_path)
        for slide_num, slide in enumerate(prs.slides, start=1):
            for shape in slide.shapes:
                try:
                    raw = np.frombuffer(shape.image.blob, dtype=np.uint8)
                    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)

                    for chunk in prepare_images(img, max_width=max_width, min_width=min_width):
                        images.append((slide_num, chunk))

                except Exception:
                    continue

    else:
        raw = np.fromfile(file_path, dtype=np.uint8)
        img = cv2.imdecode(raw, cv2.IMREAD_COLOR)

        for chunk in prepare_images(img, max_width=max_width, min_width=min_width):
            images.append((1, chunk))

    return images


def htmlTable_to_markdown(table: str) -> dict:
    """Конвертация HTML таблицы в markdown"""
    try:
        table = re.sub(r"<br\s*/?>", " ", table, flags=re.IGNORECASE)
        df = pd.read_html(StringIO(table))[0].fillna("").astype(str)

        if list(df.columns) == list(range(len(df.columns))) and not df.empty:
            headers = df.iloc[0].tolist()
            cells = df.iloc[1:].values.tolist()
        elif isinstance(df.columns, pd.MultiIndex):
            levels = []
            for lvl in range(df.columns.nlevels):
                levels.append(["" if str(v).startswith("Unnamed:") else str(v) for v in df.columns.get_level_values(lvl)])
            headers = levels[0]
            cells = levels[1:] + df.values.tolist()
        else:
            headers = ["" if str(col).startswith("Unnamed:") else str(col) for col in df.columns]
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


def extract_html(text: str) -> dict:
    """Поиск всех таблиц html и конвертация их в md"""
    tables_data = []
    html_tables = re.findall(r"<table\b[^>]*>(?:(?!<table\b).)*?</table>", text, flags=re.IGNORECASE | re.DOTALL,)

    for html_str in html_tables:
        parsed = htmlTable_to_markdown(html_str)
        tables_data.append(parsed["structure"])
        text = text.replace(html_str, "\n" + parsed["markdown"] + "\n", 1)

    return {
        "markdown": text.strip(),
        "tables": tables_data
    }


def merge_results(results: list, parse_html: bool=True, parsed_tables: list = None):
    """Сбор всех результатов по номерам страниц"""
    grouped = {}
    for page_num, text in results:
        text = text.strip()
        if text:
            grouped.setdefault(page_num, []).append(text)

    pages = []
    tables = list(parsed_tables) if parsed_tables else []
    md_parts = []

    for page_num in sorted(grouped):
        page_text = "\n\n".join(grouped[page_num])

        if parse_html:
            parsed = extract_html(page_text)
            page_text = parsed["markdown"]
            tables.extend(parsed["tables"])

        pages.append(PageContent(page_number=page_num, markdown=page_text))
        md_parts.append(f"<!-- page: {page_num} -->\n{page_text}")

    return {
        "markdown": "\n\n".join(md_parts),
        "pages": pages,
        "tables": tables
    }        


def get_vram_mb() -> int:
    """Текущая занятая видеопамять"""
    import pynvml
    
    pynvml.nvmlInit()
    GPU = pynvml.nvmlDeviceGetHandleByIndex(0)
    used = pynvml.nvmlDeviceGetMemoryInfo(GPU).used // (1024 ** 2)
    pynvml.nvmlShutdown()
    return used



def start_vram_track(interval: float=0.1) -> dict:
    """Трек отслеживания пика потребления видеопамяти"""
    import threading, pynvml

    pynvml.nvmlInit()
    GPU = pynvml.nvmlDeviceGetHandleByIndex(0)

    state = {"peak": 0, "stop": threading.Event()}

    def poll():
        while True:
            used = pynvml.nvmlDeviceGetMemoryInfo(GPU).used // (1024 ** 2)
            state["peak"] = max(state["peak"], used)
            if state["stop"].wait(interval):
                break

    state["thread"] = threading.Thread(target=poll, daemon=True)
    state["thread"].start()
    return state

def stop_vram_track(state: dict) -> int:
    """Остановка подсчета видеопамяти и фиксация"""
    import pynvml

    state["stop"].set()
    state["thread"].join(timeout=2)
    pynvml.nvmlShutdown()
    return state["peak"]