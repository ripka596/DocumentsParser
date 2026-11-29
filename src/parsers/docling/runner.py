from utils import merge_results
from schemas import TableStructure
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
        pipeline_options.do_ocr = False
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


def parse_with_docling(file_path: str) -> dict:
    """Парсинг через Docling"""
    converter = get_converter()
    result = converter.convert(file_path)

    tables_data = []
    for table in result.document.tables:
        df = table.export_to_dataframe(doc=result.document)
        df = df.dropna(how="all").dropna(axis=1, how="all").replace([np.inf, -np.inf], "").fillna("").astype(str)

        if not df.empty:
            headers = [str(col) for col in df.columns]
            cells = df.values.tolist()
            tables_data.append(TableStructure(headers=headers, cells=cells))

    chunk_results = []
    if result.document.pages:
        try:
            for page_num in sorted(result.document.pages):
                chunk_results.append((page_num, result.document.export_to_markdown()))
        except TypeError:
            chunk_results.append((1, result.document.export_to_markdown()))
    else: 
        chunk_results.append((1, result.document.export_to_markdown()))

    return merge_results(chunk_results, parse_html=False, parsed_tables=tables_data)