from pydantic import BaseModel
from typing import List, Optional, Any, Dict

class Metadata(BaseModel):
    source_type: str
    filename: str
    engine_used: str
    language: str
    latency_sec: float
    page_number: Optional[int] = 1
    saved_to: Optional[str] = None

class TableStructure(BaseModel):
    headers: List[str] = []
    cells: List[List[Any]] = []
    merged_info: List[Dict[str, int]] = []
    raw_html: Optional[str] = None

class ParseResponse(BaseModel):
    markdown: str
    tables_structure: List[TableStructure]
    metadata: Metadata