from typing import List, Any, Dict
from html.parser import HTMLParser
from schemas import TableStructure
import math


class HTMLTableExtractor(HTMLParser):
    """Парсинг строк и ячеек из html-таблиц"""

    def __init__(self):
        super().__init__()
        self.in_cell = False
        self.rows: List[List[str]] = []
        self.current_row: List[str] = []
        self.current_cell: List[str] = []
        self.merged_info: List[Dict[str, int]] = []      
        self.row_idx = 0
        self.col_idx = 0
        self.last_colspan = 1


    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.current_row = []
            self.col_idx = 0
        elif tag in ("td", "th"):
            self.in_cell = True
            self.current_cell = []
            attrs_dict = dict(attrs)

            try:
                rowspan = int(attrs_dict.get("rowspan", 1))
            except ValueError:
                rowspan = 1
            try:
                colspan = int(attrs_dict.get("colspan", 1))
            except ValueError:
                colspan = 1
            self.last_colspan = colspan

            if rowspan > 1 or colspan > 1:
                self.merged_info.append({
                    "row": self.row_idx,
                    "col": self.col_idx,
                    "rowspan": rowspan,
                    "colspan": colspan
                })


    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self.in_cell = False
            cell_text = "".join(self.current_cell).strip()
            cell_text = cell_text.replace("\n", " ").replace("|", "/")
            self.current_row.append(cell_text)
            self.col_idx += 1

            for _ in range(self.last_colspan - 1):
                self.current_row.append("")
                self.col_idx += 1

            self.last_colspan = 1
        elif tag == "tr":
            if self.current_row:
                self.rows.append(self.current_row)
                self.row_idx += 1

    def handle_data(self, data):
        if self.in_cell:
            self.current_cell.append(data)


def htmlTable_to_markdown(html_str: str) -> dict:
    """Превращение html в markdown структуру"""
    parser = HTMLTableExtractor()
    parser.feed(html_str)
    rows = parser.rows

    if not rows:
        return {
            "table_structure": TableStructure(raw_html=html_str),
            "markdown": html_str
            }

    max_cols = max(len(r) for r in rows)
    normalized_rows = [r + [""] * (max_cols - len(r)) for r in rows]

    headers = normalized_rows[0]
    cells = normalized_rows[1:] if len(normalized_rows) > 1 else []

    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * max_cols) + " |"
    ]

    for row in cells:
        md_lines.append("| " + " | ".join(str(c) for c in row) + " |")

    table_struct = TableStructure(
        headers=headers,
        cells=cells,
        merged_info=parser.merged_info,
        raw_html=html_str
    )

    return {
        "table_structure": table_struct,
        "markdown": "\n".join(md_lines)
    }


def find_html_tables(data: Any) -> List[str]:
    """Поиск строк с тегом <table"""
    found = []
    if isinstance(data, str):
        if "<table" in data.lower():
            found.append(data)
    elif isinstance(data, dict):
        for value in data.values():
            found.extend(find_html_tables(value))
    elif isinstance(data, list):
        for item in data:
            found.extend(find_html_tables(item))
    elif hasattr(data, "dict"):
        found.extend(find_html_tables(data.dict()))
    elif hasattr(data, "__dict__"):
        found.extend(find_html_tables(data.__dict__))
    return found


def clean_cell_value(val: Any) -> str:
    """Очищает NaN и Infinity"""
    if val is None:
        return ""
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return ""
    return str(val).strip()


def extract_html_tables(res: Any) -> List[str]:
    """Достает HTML-таблицы из table_res_list"""
    if isinstance(res, dict) and "table_res_list" in res:
        tables = []
        for t in res["table_res_list"]:
            if isinstance(t, dict) and t.get("pred_html"):
                tables.append(t["pred_html"])
        if tables:
            return tables
    return find_html_tables(res)


def extract_plain_text(data: Any) -> List[str]:
    """Текст в правильном порядке чтения"""
    if isinstance(data, dict):
        if "rec_texts" in data and "rec_polys" in data:
            texts = data["rec_texts"]
            polys = data["rec_polys"]
            if isinstance(texts, list) and isinstance(polys, list) and len(texts) == len(polys):
                items = []
                for i in range(len(texts)):
                    poly = polys[i]
                    try:
                        y = int(poly[0][1])
                        x = int(poly[0][0])
                        h = abs(int(poly[3][1]) - int(poly[0][1]))
                    except Exception:
                        y = i * 20
                        x = 0
                        h = 20
                    text_val = str(texts[i]).strip()
                    if text_val:
                        items.append({"y": y, "x": x, "h": h, "text": text_val})

                def sort_by_y(item):
                    return item["y"]

                def sort_by_x(item):
                    return item["x"]

                items.sort(key=sort_by_y)

                lines = []
                current_line = []
                current_y = None
                current_h = 20

                for item in items:
                    threshold = max(10, int(current_h * 0.5))
                    if current_y is None or abs(item["y"] - current_y) <= threshold:
                        current_line.append(item)
                        if current_y is None:
                            current_y = item["y"]
                            current_h = item["h"]
                    else:
                        current_line.sort(key=sort_by_x)
                        words = []
                        for w in current_line:
                            words.append(w["text"])
                        lines.append(" ".join(words))
                        current_line = [item]
                        current_y = item["y"]
                        current_h = item["h"]

                if current_line:
                    current_line.sort(key=sort_by_x)
                    words = []
                    for w in current_line:
                        words.append(w["text"])
                    lines.append(" ".join(words))

                return lines
        all_texts = []
        for value in data.values():
            res = extract_plain_text(value)
            if res:
                all_texts.extend(res)
        return all_texts
    
    elif isinstance(data, list):
        all_texts = []
        for item in data:
            res = extract_plain_text(item)
            if res:
                all_texts.extend(res)
        return all_texts
    
    elif hasattr(data, "dict"):
        return extract_plain_text(data.dict())
    elif hasattr(data, "__dict__"):
        return extract_plain_text(data.__dict__)
    return []