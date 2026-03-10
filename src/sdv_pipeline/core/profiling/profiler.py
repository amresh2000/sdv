"""Data profiler with semantic tagging."""

import re
from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np
from sdv.metadata import SingleTableMetadata

from ...models.profile import DataProfile, ColumnProfile


class DataProfiler:
    """Data profiler with semantic analysis."""

    def __init__(self, max_samples_per_column: int = 5):
        """Initialize profiler.

        Args:
            max_samples_per_column: Maximum examples to include per column
        """
        self.max_samples_per_column = max_samples_per_column

    def _detect_semantic_type(self, series: pd.Series, column_name: str) -> Optional[str]:
        """Detect semantic type for a column.

        Args:
            series: Pandas series to analyze
            column_name: Column name

        Returns:
            Semantic type if detected
        """
        # Skip if mostly null
        if series.isnull().sum() / len(series) > 0.8:
            return None

        # Get sample of non-null string values
        sample_values = series.dropna().astype(str).head(100).tolist()
        if not sample_values:
            return None

        # Email pattern
        email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
        if any(re.match(email_pattern, str(val)) for val in sample_values[:10]):
            return "email"

        # Phone patterns
        phone_patterns = [
            r'^\+?1?[-.\s]?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}$',
            r'^\+?[1-9]\d{1,14}$'
        ]
        for pattern in phone_patterns:
            if any(re.match(pattern, str(val)) for val in sample_values[:10]):
                return "phone"

        # IBAN pattern
        iban_pattern = r'^[A-Z]{2}[0-9]{2}[A-Z0-9]{4}[0-9]{7}([A-Z0-9]?){0,16}$'
        if any(re.match(iban_pattern, str(val).replace(' ', '')) for val in sample_values[:10]):
            return "iban"

        # Credit card pattern (basic)
        cc_pattern = r'^\d{4}[-\s]?\d{4}[-\s]?\d{4}[-\s]?\d{4}$'
        if any(re.match(cc_pattern, str(val)) for val in sample_values[:10]):
            return "cc_number"

        # Name patterns (heuristic)
        name_indicators = ['name', 'first_name', 'last_name', 'full_name']
        if any(indicator in column_name.lower() for indicator in name_indicators):
            return "name"

        # Address patterns (heuristic)
        address_indicators = ['address', 'addr', 'street', 'city']
        if any(indicator in column_name.lower() for indicator in address_indicators):
            return "address"

        # Company patterns (heuristic)
        company_indicators = ['company', 'organization', 'org', 'business']
        if any(indicator in column_name.lower() for indicator in company_indicators):
            return "company"

        return None

    def _infer_dtype(self, series: pd.Series) -> str:
        """Infer data type category.

        Args:
            series: Pandas series to analyze

        Returns:
            Data type category
        """
        # Check pandas dtype
        if pd.api.types.is_numeric_dtype(series):
            return "numeric"
        elif pd.api.types.is_datetime64_any_dtype(series):
            return "datetime"
        elif pd.api.types.is_bool_dtype(series):
            return "boolean"

        # Check if string contains dates
        if series.dtype == 'object':
            sample_values = series.dropna().head(10)
            if len(sample_values) > 0:
                # Try parsing as datetime
                try:
                    # Try common date formats first to avoid warnings
                    common_formats = ['%Y-%m-%d', '%d/%m/%Y', '%m/%d/%Y', '%Y-%m-%d %H:%M:%S']

                    for fmt in common_formats:
                        try:
                            pd.to_datetime(sample_values, format=fmt, errors='raise')
                            return "datetime"
                        except:
                            continue

                    # Fallback to auto-detection (suppress warnings)
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        pd.to_datetime(sample_values, errors='raise')
                    return "datetime"
                except:
                    pass

        # Check if categorical (limited unique values)
        unique_ratio = series.nunique() / len(series.dropna())
        if unique_ratio < 0.1 and series.nunique() < 50:
            return "categorical"

        # Default to text
        return "text"

    def _get_column_examples(self, series: pd.Series) -> List[Any]:
        """Get representative examples from column.

        Args:
            series: Pandas series

        Returns:
            List of examples (PII masked if detected)
        """
        # Get non-null values
        non_null = series.dropna()
        if len(non_null) == 0:
            return []

        # Sample up to max_samples_per_column
        if len(non_null) > self.max_samples_per_column:
            examples = non_null.sample(n=self.max_samples_per_column, random_state=42).tolist()
        else:
            examples = non_null.head(self.max_samples_per_column).tolist()

        return examples

    def _mask_pii_examples(self, examples: List[Any], semantic_type: Optional[str]) -> List[Any]:
        """Mask PII in examples.

        Args:
            examples: Original examples
            semantic_type: Detected semantic type

        Returns:
            Masked examples
        """
        if not semantic_type or semantic_type not in ['email', 'phone', 'cc_number', 'iban']:
            return examples

        masked = []
        for example in examples:
            example_str = str(example)
            if semantic_type == 'email':
                # Keep domain structure but mask user
                if '@' in example_str:
                    user, domain = example_str.split('@', 1)
                    masked_user = '*' * min(len(user), 5)
                    masked.append(f"{masked_user}@{domain}")
                else:
                    masked.append(example)
            elif semantic_type == 'phone':
                # Keep length and pattern but mask digits
                masked_phone = re.sub(r'\d', '*', example_str)
                masked.append(masked_phone)
            elif semantic_type in ['cc_number', 'iban']:
                # Mask middle digits, keep first/last few
                if len(example_str) > 8:
                    masked.append(example_str[:4] + '*' * (len(example_str) - 8) + example_str[-4:])
                else:
                    masked.append('*' * len(example_str))
            else:
                masked.append(example)

        return masked

    def profile_dataset(self, df: pd.DataFrame) -> DataProfile:
        """Create data profile for dataset.

        Args:
            df: Input dataframe

        Returns:
            DataProfile object
        """
        columns = []

        for col_name in df.columns:
            series = df[col_name]

            # Basic stats
            unique_count = series.nunique()
            null_pct = series.isnull().sum() / len(series)

            # Infer data type
            dtype = self._infer_dtype(series)

            # Detect semantic type
            semantic = self._detect_semantic_type(series, col_name)

            # Get min/max for numeric and datetime
            min_val = None
            max_val = None
            if dtype in ['numeric', 'datetime'] and not series.empty:
                try:
                    min_val = series.min()
                    max_val = series.max()
                    # Convert numpy types to Python types for JSON serialization
                    if pd.isna(min_val):
                        min_val = None
                    elif hasattr(min_val, 'item'):
                        min_val = min_val.item()

                    if pd.isna(max_val):
                        max_val = None
                    elif hasattr(max_val, 'item'):
                        max_val = max_val.item()
                except:
                    pass

            # Get top values for categorical
            top_values = None
            if dtype == 'categorical' and not series.empty:
                value_counts = series.value_counts().head(10)
                top_values = value_counts.to_dict()

            # Get examples
            examples = self._get_column_examples(series)
            examples = self._mask_pii_examples(examples, semantic)

            column_profile = ColumnProfile(
                name=col_name,
                dtype=dtype,
                unique=unique_count,
                null_pct=round(null_pct, 4),
                min=min_val,
                max=max_val,
                top_values=top_values,
                examples=examples,
                semantic=semantic
            )

            columns.append(column_profile)

        return DataProfile(n_rows=len(df), columns=columns)

    def get_sdv_metadata(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get SDV auto-detected metadata.

        Args:
            df: Input dataframe

        Returns:
            SDV metadata dictionary
        """
        try:
            metadata = SingleTableMetadata()
            metadata.detect_from_dataframe(df)
            return metadata.to_dict()
        except Exception as e:
            # Fallback to basic metadata if SDV detection fails
            return {
                "columns": {
                    col: {"sdv_type": "categorical"}
                    for col in df.columns
                }
            }