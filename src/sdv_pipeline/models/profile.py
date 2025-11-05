"""Data Profile models."""

from typing import Dict, List, Optional, Union, Any
from pydantic import BaseModel


class ColumnProfile(BaseModel):
    """Profile information for a single column."""

    name: str
    dtype: str  # numeric|categorical|datetime|boolean|text|unknown
    unique: int
    null_pct: float
    min: Optional[Union[int, float, str]] = None
    max: Optional[Union[int, float, str]] = None
    top_values: Optional[Dict[str, int]] = None
    examples: Optional[List[Any]] = None
    semantic: Optional[str] = None  # email, phone, iban, cc_number, etc.


class DataProfile(BaseModel):
    """Complete data profile for a dataset."""

    n_rows: int
    columns: List[ColumnProfile]