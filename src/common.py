import pypdfium2 as pdfium, numpy as np, cv2, pandas as pd, re
from io import StringIO
from schemas import TableStructure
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
        if start >= end:
            chunks.append(img[y:h])
            break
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


def extract_html(text: str) -> dict:
    """Поиск всех таблиц html и конвертация их в md"""
    tables_data = []
    html_tables = re.findall(r"<table.*?>.*?</table>", text, flags=re.IGNORECASE | re.DOTALL)

    for html_str in html_tables:
        parsed = htmlTable_to_markdown(html_str)
        tables_data.append(parsed["structure"])
        text = text.replace(html_str, "\n" + parsed["markdown"] + "\n", 1)

    return {
        "markdown": text.strip(),
        "tables": tables_data
    }