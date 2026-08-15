"""
DQ Helpers: Domain knowledge utilities for data quality analysis.

Provides functions to query column metadata and domain values, helping
agents make informed decisions about categorical validation.
"""

from typing import Any, Dict, List

import pandas as pd


def get_column_unique_values(csv_path: str, column: str) -> Dict[str, Any]:
    """
    Get all unique values in a column, excluding nulls.

    Used by agents to prime domain knowledge before validation checks.
    Helps ensure check_invalid_values is called with correct allowed_values.

    Args:
        csv_path: Path to the CSV file
        column: Column name to analyze

    Returns:
        Dict containing:
        - column: Column name
        - unique_values: Sorted list of unique non-null values
        - value_counts: Dict mapping each value to its frequency
        - total_unique: Count of unique values

    Raises:
        FileNotFoundError: If CSV file doesn't exist
        ValueError: If column doesn't exist
    """
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in CSV")

    # Get unique values, excluding nulls
    unique_vals = df[column].dropna().astype(str).unique()
    sorted_unique = sorted(list(unique_vals))

    # Get value counts
    value_counts = df[column].dropna().astype(str).value_counts().to_dict()

    return {
        "column": column,
        "unique_values": sorted_unique,
        "value_counts": value_counts,
        "total_unique": len(sorted_unique),
    }


def get_column_stats(csv_path: str, column: str) -> Dict[str, Any]:
    """
    Get basic statistics about a column.

    Useful for understanding column characteristics before running checks.

    Args:
        csv_path: Path to the CSV file
        column: Column name to analyze

    Returns:
        Dict containing column stats (type, nulls, duplicates, etc.)
    """
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in CSV")

    col_data = df[column]
    null_count = col_data.isna().sum()
    duplicate_count = col_data.duplicated().sum()

    return {
        "column": column,
        "dtype": str(col_data.dtype),
        "total_rows": len(col_data),
        "non_null_rows": len(col_data) - null_count,
        "null_count": int(null_count),
        "null_percentage": (null_count / len(col_data) * 100) if len(col_data) > 0 else 0,
        "unique_values": col_data.nunique(),
        "duplicate_rows": int(duplicate_count),
    }
