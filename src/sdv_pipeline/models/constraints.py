"""Constraint specification models."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel


class ConstraintPredicate(BaseModel):
    """Predicate for when-scoped constraints."""

    column: str
    op: str  # =, !=, in, not in, >, >=, <, <=, isnull, notnull
    value: Any


class Constraint(BaseModel):
    """Single constraint specification."""

    name: str
    params: Dict[str, Any]
    when: Optional[List[ConstraintPredicate]] = None
    severity: Optional[str] = "HARD"  # HARD|SOFT
    confidence: Optional[float] = None


class ConstraintSpec(BaseModel):
    """Complete constraint specification."""

    constraints: List[Constraint]