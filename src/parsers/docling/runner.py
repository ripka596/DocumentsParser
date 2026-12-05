from utils import merge_results
from schemas import TableStructure
from pathlib import Path
import numpy as np, gc, torch
from docling.document_converter import DocumentConverter, PdfFormatOption, ImageFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import (
    PdfPipelineOptions,
    EasyOcrOptions,
    AcceleratorOptions,
    AcceleratorDevice
)

doc_converter = None

def get_converter() -> DocumentConverter:
    global doc_converter
    if doc_converter is None:
        pipeline_options = PdfPipelineOptions()
        pipeline_options.generate_picture_images = True
        pipeline_options.images_scale = 2.0
        pipeline_options.do_ocr = False
        #pipeline_options.do_formula_enrichment = True
        pipeline_options.do_table_structure = True
        pipeline_options.accelerator_options = AcceleratorOptions(device=AcceleratorDevice.CUDA)
        pipeline_options.ocr_options = EasyOcrOptions(lang=["ru", "en"])
        pipeline_options.layout_batch_size = 16
        pipeline_options.table_batch_size = 16

        doc_converter = DocumentConverter(
            format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
            InputFormat.IMAGE: ImageFormatOption(pipeline_options=pipeline_options)
            }
        )
    return doc_converter


def unload():
    """Выгрузка docling и очистка видеопамяти"""
    global doc_converter
    if doc_converter is not None:
        del doc_converter
        doc_converter = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print("Docling выгружен из памяти")


def parse_with_docling(file_path: str, images_dir: str | None = None) -> dict:
    """Парсинг через Docling"""
    converter = get_converter()
    result = converter.convert(file_path)

    tables_data = []
    if images_dir and result.document.pictures:
        out_dir = Path(images_dir)
    for i, pic in enumerate(result.document.pictures, start=1):
        img = pic.get_image(result.document)
        if img is None or img.width < 100 or img.height < 100:
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        if img.mode not in ("RGB", "RGBA", "L"):
            img = img.convert("RGB")
        page_no = pic.prov[0].page_no if pic.prov else 1
        img.save(out_dir / f"p{page_no:03d}_img_{i:03d}.png")
        
    for table in result.document.tables:
        df = table.export_to_dataframe(doc=result.document)
        df = df.dropna(how="all").dropna(axis=1, how="all").replace([np.inf, -np.inf], "").fillna("").astype(str)

        if not df.empty:
            headers = [str(col) for col in df.columns]
            cells = df.values.tolist()
            tables_data.append(TableStructure(headers=headers, cells=cells))

    full_md = result.document.export_to_markdown(page_break_placeholder="<!-- page_break -->")
    chunk_results = [(i, p) for i, p in enumerate(full_md.split("<!-- page_break -->"), start=1)]

    return merge_results(chunk_results, parse_html=False, parsed_tables=tables_data)