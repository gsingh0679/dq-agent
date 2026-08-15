import pandas as pd
import numpy as np
from typing import List, Dict, Any, Optional


def check_nulls(csv_path: str, column: Optional[str] = None, columns: Optional[List[str]] = None) -> Dict[str, Any]:
    """Find rows with null/missing values. Can check a single column or multiple columns.

    Args:
        csv_path: Path to the CSV file to analyze
        column: Single column name to check for nulls (backward compatible)
        columns: List of column names to check for nulls

    Returns:
        Dict with check results including affected row indices
    """
    df = pd.read_csv(csv_path)

    # Handle single column vs multiple columns
    if column is not None and columns is not None:
        return {"error": "Specify either 'column' (single) or 'columns' (multiple), not both"}

    if column is None and columns is None:
        return {"error": "Must specify either 'column' or 'columns'"}

    # Single column mode (backward compatible)
    if column is not None:
        if column not in df.columns:
            return {"error": f"Column '{column}' not found"}
        null_rows = df[df[column].isna()].index.tolist()
        return {
            "check": "nulls",
            "column": column,
            "count": len(null_rows),
            "row_indices": null_rows
        }

    # Multiple columns mode
    if columns is not None:
        missing = set(columns) - set(df.columns)
        if missing:
            return {"error": f"Columns not found: {missing}"}

        # Find rows with nulls in ANY of the specified columns
        null_mask = df[columns].isna().any(axis=1)
        null_rows = df[null_mask].index.tolist()

        return {
            "check": "nulls",
            "columns": columns,
            "count": len(null_rows),
            "row_indices": null_rows
        }


def check_duplicates(csv_path: str, subset_columns: Optional[List[str]] = None) -> Dict[str, Any]:
    """Find duplicate rows. If subset_columns is provided, checks only those columns. Flags only rows after the first occurrence."""
    df = pd.read_csv(csv_path)

    # Validate subset_columns if provided
    if subset_columns:
        missing = set(subset_columns) - set(df.columns)
        if missing:
            return {"error": f"Columns not found: {missing}"}
        duplicate_mask = df.duplicated(subset=subset_columns, keep='first')
    else:
        duplicate_mask = df.duplicated(keep='first')

    duplicate_rows = sorted(df[duplicate_mask].index.tolist())

    return {
        "check": "duplicates",
        "column": subset_columns if subset_columns else "all",
        "count": len(duplicate_rows),
        "row_indices": duplicate_rows
    }


def check_type_drift(csv_path: str, column: str, expected_type: str) -> Dict[str, Any]:
    """Detect rows where values fail to parse as the expected type. Skips actual nulls."""
    df = pd.read_csv(csv_path)

    if column not in df.columns:
        return {"error": f"Column '{column}' not found"}

    if expected_type not in ["numeric", "integer", "date"]:
        return {"error": f"Invalid expected_type: {expected_type}. Must be 'numeric', 'integer', or 'date'"}

    bad_rows = []

    for idx, value in df[column].items():
        # Skip actual nulls
        if pd.isna(value):
            continue

        try:
            if expected_type == "numeric":
                float(value)
            elif expected_type == "integer":
                int(value)
            elif expected_type == "date":
                pd.to_datetime(value)
        except (ValueError, TypeError):
            bad_rows.append(idx)

    return {
        "check": "type_drift",
        "column": column,
        "expected_type": expected_type,
        "count": len(bad_rows),
        "row_indices": bad_rows
    }


def check_outliers(csv_path: str, column: str, method: str = "iqr", threshold: float = 1.5) -> Dict[str, Any]:
    """Detect statistical outliers using IQR or z-score method."""
    df = pd.read_csv(csv_path)

    if column not in df.columns:
        return {"error": f"Column '{column}' not found"}

    if method not in ["iqr", "zscore"]:
        return {"error": f"Invalid method: {method}. Must be 'iqr' or 'zscore'"}

    # Try to convert to numeric, coerce errors to NaN
    try:
        numeric_col = pd.to_numeric(df[column], errors='coerce')
    except Exception:
        return {"error": f"Column '{column}' cannot be converted to numeric"}

    # Get rows with actual numeric values (not NaN)
    valid_mask = numeric_col.notna()
    valid_values = numeric_col[valid_mask]

    if len(valid_values) == 0:
        return {
            "check": "outliers",
            "column": column,
            "method": method,
            "count": 0,
            "row_indices": []
        }

    outlier_indices = []

    if method == "iqr":
        Q1 = valid_values.quantile(0.25)
        Q3 = valid_values.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR

        for idx in valid_values.index:
            if numeric_col[idx] < lower_bound or numeric_col[idx] > upper_bound:
                outlier_indices.append(idx)

    elif method == "zscore":
        mean = valid_values.mean()
        std = valid_values.std()

        if std > 0:
            for idx in valid_values.index:
                z_score = abs((numeric_col[idx] - mean) / std)
                if z_score > threshold:
                    outlier_indices.append(idx)

    return {
        "check": "outliers",
        "column": column,
        "method": method,
        "count": len(outlier_indices),
        "row_indices": sorted(outlier_indices)
    }


def check_invalid_values(csv_path: str, column: str, allowed_values: List[str]) -> Dict[str, Any]:
    """Find rows with values outside the allowed set. Skips actual nulls."""
    df = pd.read_csv(csv_path)

    if column not in df.columns:
        return {"error": f"Column '{column}' not found"}

    if not allowed_values:
        return {"error": "allowed_values cannot be empty"}

    allowed_set = set(str(v) for v in allowed_values)
    bad_rows = []

    for idx, value in df[column].items():
        # Skip actual nulls
        if pd.isna(value):
            continue

        if str(value) not in allowed_set:
            bad_rows.append(idx)

    return {
        "check": "invalid_values",
        "column": column,
        "allowed_values": allowed_values,
        "count": len(bad_rows),
        "row_indices": bad_rows
    }


# Tool schemas for Anthropic Messages API
TOOL_SCHEMAS = [
    {
        "name": "check_nulls",
        "description": "Find rows with null/missing values. Can check a single column or multiple columns.",
        "input_schema": {
            "type": "object",
            "properties": {
                "csv_path": {
                    "type": "string",
                    "description": "Path to the CSV file to analyze"
                },
                "column": {
                    "type": "string",
                    "description": "Single column name to check for null values"
                },
                "columns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of column names to check for null values"
                }
            },
            "required": ["csv_path"]
        }
    },
    {
        "name": "check_duplicates",
        "description": "Find duplicate rows in the CSV. Can check all columns or a subset.",
        "input_schema": {
            "type": "object",
            "properties": {
                "csv_path": {
                    "type": "string",
                    "description": "Path to the CSV file to analyze"
                },
                "subset_columns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Columns to check for duplicates. If null, checks all columns."
                }
            },
            "required": ["csv_path"]
        }
    },
    {
        "name": "check_type_drift",
        "description": "Detect rows where values fail to parse as the expected type (numeric, integer, or date). Ignores actual null values.",
        "input_schema": {
            "type": "object",
            "properties": {
                "csv_path": {
                    "type": "string",
                    "description": "Path to the CSV file to analyze"
                },
                "column": {
                    "type": "string",
                    "description": "Column name to check for type drift"
                },
                "expected_type": {
                    "type": "string",
                    "enum": ["numeric", "integer", "date"],
                    "description": "Expected data type for the column"
                }
            },
            "required": ["csv_path", "column", "expected_type"]
        }
    },
    {
        "name": "check_outliers",
        "description": "Detect statistical outliers in a numeric column using IQR or z-score method.",
        "input_schema": {
            "type": "object",
            "properties": {
                "csv_path": {
                    "type": "string",
                    "description": "Path to the CSV file to analyze"
                },
                "column": {
                    "type": "string",
                    "description": "Column name to check for outliers"
                },
                "method": {
                    "type": "string",
                    "enum": ["iqr", "zscore"],
                    "description": "Detection method: 'iqr' (Interquartile Range) or 'zscore'. Default: 'iqr'"
                },
                "threshold": {
                    "type": "number",
                    "description": "Threshold for outlier detection (IQR multiplier or z-score cutoff). Default: 1.5"
                }
            },
            "required": ["csv_path", "column"]
        }
    },
    {
        "name": "check_invalid_values",
        "description": "Find rows with values outside the allowed set. Ignores actual null values.",
        "input_schema": {
            "type": "object",
            "properties": {
                "csv_path": {
                    "type": "string",
                    "description": "Path to the CSV file to analyze"
                },
                "column": {
                    "type": "string",
                    "description": "Column name to check"
                },
                "allowed_values": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of allowed values"
                }
            },
            "required": ["csv_path", "column", "allowed_values"]
        }
    }
]

# Map tool names to functions
TOOL_FUNCTIONS = {
    "check_nulls": check_nulls,
    "check_duplicates": check_duplicates,
    "check_type_drift": check_type_drift,
    "check_outliers": check_outliers,
    "check_invalid_values": check_invalid_values
}


def run_tool(name: str, tool_input: Dict[str, Any]) -> Dict[str, Any]:
    """Dispatch a tool by name with the given input."""
    if name not in TOOL_FUNCTIONS:
        return {"error": f"Unknown tool: {name}"}

    try:
        func = TOOL_FUNCTIONS[name]
        return func(**tool_input)
    except TypeError as e:
        return {"error": f"Invalid arguments for {name}: {str(e)}"}
    except Exception as e:
        return {"error": f"Error executing {name}: {str(e)}"}


if __name__ == "__main__":
    import json

    print("=" * 70)
    print("Running Data Quality Checks on data/orders.csv")
    print("=" * 70)

    # Test check_nulls
    print("\n1. CHECK_NULLS: customer_id")
    result = check_nulls("data/orders.csv", "customer_id")
    print(f"   Found {result['count']} rows with nulls")
    print(f"   Row indices: {result['row_indices']}")
    print(f"   Expected: [10, 11, 12, 13, 14, 15]")
    print(f"   Match: {result['row_indices'] == [10, 11, 12, 13, 14, 15]}")

    # Test check_duplicates
    print("\n2. CHECK_DUPLICATES: all columns")
    result = check_duplicates("data/orders.csv")
    print(f"   Found {result['count']} duplicate rows")
    print(f"   Row indices: {result['row_indices']}")
    print(f"   Expected: [200, 201, 202, 203] (flagging only duplicates after first occurrence)")
    print(f"   Match: {result['row_indices'] == [200, 201, 202, 203]}")

    # Test check_type_drift
    print("\n3. CHECK_TYPE_DRIFT: amount (numeric)")
    result = check_type_drift("data/orders.csv", "amount", "numeric")
    print(f"   Found {result['count']} rows with type drift")
    print(f"   Row indices: {result['row_indices']}")
    print(f"   Expected: [50, 51, 52, 53, 54] (contains 'pending_review' string)")
    print(f"   Match: {result['row_indices'] == [50, 51, 52, 53, 54]}")

    # Test check_outliers
    print("\n4. CHECK_OUTLIERS: amount (IQR method, threshold=1.5)")
    result = check_outliers("data/orders.csv", "amount", method="iqr", threshold=1.5)
    print(f"   Found {result['count']} outlier rows")
    print(f"   Row indices: {result['row_indices']}")
    print(f"   Expected: [100, 101, 102] (amount = 999999.99)")
    print(f"   Match: {set(result['row_indices']) == {100, 101, 102}}")

    # Test check_invalid_values
    print("\n5. CHECK_INVALID_VALUES: status (allowed=[pending, shipped, delivered, cancelled])")
    result = check_invalid_values(
        "data/orders.csv",
        "status",
        ["pending", "shipped", "delivered", "cancelled"]
    )
    print(f"   Found {result['count']} rows with invalid values")
    print(f"   Row indices: {result['row_indices']}")
    print(f"   Expected: [150, 151, 152, 153] (contain: unknown, processing, on_hold, returned)")
    print(f"   Match: {result['row_indices'] == [150, 151, 152, 153]}")

    print("\n" + "=" * 70)
    print("All checks completed!")
    print("=" * 70)
