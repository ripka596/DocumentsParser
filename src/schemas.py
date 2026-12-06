from pydantic import BaseModel
from typing import List, Optional, Any, Dict

class Metadata(BaseModel):
    source_type: str
    filename: str
    engine_used: str
    language: str
    latency_sec: float
    pages_count: int = 1
    peak_vram_mb: str
    saved_to: Optional[str] = None

class TableStructure(BaseModel):
    headers: List[str] = []
    cells: List[List[Any]] = []
    raw_html: Optional[str] = None

class PageContent(BaseModel):
    page_number: int
    markdown: str

class ParseResponse(BaseModel):
    markdown: str
    pages: List[PageContent]
    tables_structure: List[TableStructure]
    metadata: Metadata