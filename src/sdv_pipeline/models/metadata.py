"""Enhanced metadata models."""

from typing import List, Optional
from pydantic import BaseModel


class ColumnMetadata(BaseModel):
    """Enhanced metadata for a single column."""

    name: str
    sdv_type: str  # numerical|categorical|datetime|boolean|text
    datetime_format: Optional[str] = None
    faker_provider: Optional[str] = None
    id_regex: Optional[str] = None
    notes: Optional[str] = None


class EnhancedMetadata(BaseModel):
    """Enhanced SDV metadata with Faker providers and ID regex."""

    columns: List[ColumnMetadata]