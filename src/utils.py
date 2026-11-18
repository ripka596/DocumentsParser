from schemas import TableStructure
from html_parser import *

import pypdfium2 as pdfium, cv2, numpy as np
from pptx import Presentation
from docling.document_converter import DocumentConverter
from paddleocr import PPStructureV3, PaddleOCR

doc_converter = DocumentConverter()

def create_structure_engine(lang: str) -> PPStructureV3:
    return PPStructureV3(
        lang=lang,
        device="gpu",
        use_formula_recognition=False,
        use_seal_recognition=False,
        text_det_unclip_ratio=1.4,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False
    )


def create_ocr_engine(lang: str) -> PaddleOCR:
    return PaddleOCR(
        lang=lang,
        device="gpu",
        text_det_box_thresh=0.3,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False
    )


paddle_engines = {
    "ru": create_structure_engine("ru")
}

ocr_engines = {
    "ru": create_ocr_engine("ru")
}


def get_paddle_engine(lang: str) -> PPStructureV3:
    """Выбор табличного движка для языка"""
    target_lang = "ru" if lang == "auto" else lang
    if target_lang not in paddle_engines:
        paddle_engines[target_lang] = create_structure_engine(target_lang)
    return paddle_engines[target_lang]


def get_ocr_engine(lang: str) -> PaddleOCR:
    """Выбор движка OCR для страниц без таблиц"""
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


def extract_images(file_path: str) -> list:
    """Все изображения из презентации"""
    prs = Presentation(file_path)
    images = []
    for slide in prs.slides:
        for shape in slide.shapes:
            try:
                image_bytes = shape.image.blob
                raw = np.frombuffer(image_bytes, dtype=np.uint8)
                img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                if img is not None:
                    images.extend(slice_and_upscale(img))
            except Exception:
                continue
    return images


def render_pdf_to_images(file_path: str, scale: float = 4.0) -> list:
    """Рендер pdf в картинки"""
    pdf = pdfium.PdfDocument(file_path)
    images = []
    for page in pdf:
        page_w = page.get_width()
        page_h = page.get_height()
        if page_h > page_w * 1.8:
            target_scale = min(scale, 1600 / max(1, page_w))
        else:
            target_scale = min(scale, 2000 / max(1, max(page_w, page_h)))

        target_scale = max(1.0, target_scale)

        bitmap = page.render(scale=target_scale)
        pil_image = bitmap.to_pil()
        img_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
        images.append(img_bgr)

        bitmap.close()
        pil_image.close()
        page.close()
    pdf.close()
    return images


def slice_and_upscale(img: np.ndarray) -> list:
    """Режет слишком длинные изображения и увеличивает мелкие"""
    height = img.shape[0]
    width = img.shape[1]

    chunks = []
    if height > width * 1.8:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        row_stds = gray.std(axis=1)
        target_chunk_h = int(width * 1.4)
        y_start = 0

        while y_start < height:
            y_ideal = y_start + target_chunk_h
            if y_ideal >= height - int(width * 0.3):
                chunks.append(img[y_start:height])
                break

            win_start = max(y_start + int(width * 0.5), y_ideal - 250)
            win_end = min(height - 3, y_ideal + 250)

            best_y = y_ideal
            lowest_score = 999999.0
            for y in range(win_start, win_end):
                score = float(
                    row_stds[y - 2] + row_stds[y - 1] + row_stds[y] + row_stds[y + 1] + row_stds[y + 2]
                )
                if score < lowest_score:
                    lowest_score = score
                    best_y = y

            chunks.append(img[y_start:best_y])
            y_start = best_y
    else:
        chunks.append(img)

    prepared = []
    for chunk in chunks:
        c_width = chunk.shape[1]
        if c_width < 1200:
            chunk = cv2.resize(chunk, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
        prepared.append(chunk)
    return prepared


def split_tall_image(file_path: str) -> list:
    """Чтение изображение и подготовка кусков"""
    raw = np.fromfile(file_path, dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_COLOR)

    return slice_and_upscale(img) if img is not None else []


def parse_with_docling(file_path: str) -> dict:
    """Парсинг через Docling"""
    result = doc_converter.convert(file_path)
    md_text = result.document.export_to_markdown()

    tables_data = []
    for table in result.document.tables:
        df = table.export_to_dataframe(doc=result.document)
        df = df.dropna(how="all").dropna(axis=1, how="all")

        if not df.empty:
            headers = [clean_cell_value(col) for col in df.columns]
            raw_cells = df.values.tolist()
            cells = [[clean_cell_value(cell) for cell in row] for row in raw_cells]
            tables_data.append(TableStructure(headers=headers, cells=cells))

    return {
        "markdown": md_text,
        "tables": tables_data
    }


def parse_with_paddle(file_path: str, lang: str = 'auto') -> dict:
    """Парсинг через Paddle"""
    structure_engine = get_paddle_engine(lang)
    ocr_engine = get_ocr_engine(lang)

    if file_path.lower().endswith(".pdf"):
        raw_pages = render_pdf_to_images(file_path, scale=4.0)
        pages = []
        for page in raw_pages:
            pages.extend(slice_and_upscale(page))
    elif file_path.lower().endswith(".pptx"):
        pages = extract_images(file_path)
    else:
        pages = split_tall_image(file_path)

    full_markdown_parts = []
    tables_data = []

    for img in pages:
        results = structure_engine.predict(img)
        for res in results:
            html_tables = extract_html_tables(res)
            unique_htmls = list(dict.fromkeys(html_tables))

            for html_str in unique_htmls:
                parsed_table = htmlTable_to_markdown(html_str)
                tables_data.append(parsed_table["table_structure"])
                full_markdown_parts.append(parsed_table["markdown"])

            if isinstance(res, dict) and "table_res_list" in res:
                for table in res["table_res_list"]:
                    if isinstance(table, dict) and "bbox" in table and table["bbox"] is not None:
                        box = table["bbox"]
                        if len(box) >= 4:
                            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), -1)

        ocr_results = ocr_engine.predict(img)
        texts = extract_plain_text(ocr_results)
        if texts:
            full_markdown_parts.append("\n".join(texts))

    return {
        "markdown": "\n\n".join(full_markdown_parts).strip(),
        "tables": tables_data
    }