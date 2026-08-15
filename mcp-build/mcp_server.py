"""
MCP Server for Data Quality (DQ) Agent.

Exposes DQ tools (nulls, type drift, outliers, invalid values, duplicates)
via a server interface that integrates with the Anthropic SDK.
"""

import json
import sys
from typing import Any, Dict, List
from pathlib import Path

from pydantic import BaseModel, Field

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from tools.dq_tools import (
    check_nulls,
    check_type_drift,
    check_outliers,
    check_invalid_values,
    check_duplicates,
)
from tools.dq_helpers import get_column_unique_values


class DQCheckResult(BaseModel):
    """Structured result of a data quality check."""

    issue_type: str = Field(description="Type of quality issue (nulls, type_drift, outliers, invalid_values, duplicates)")
    row_indices: List[int] = Field(description="Indices of rows with the quality issue")
    count: int = Field(description="Total count of problematic rows")
    details: str = Field(description="Human-readable summary of the check result")


class MCPServer:
    """
    MCP Server for executing data quality checks.

    Provides a server interface for running DQ tools on CSV files
    with structured outputs and error handling.
    """

    def __init__(self) -> None:
        """Initialize the MCP server with tool definitions."""
        self.tool_definitions = [
            {
                "name": "check_nulls",
                "description": "Find rows with null/missing values. Can check a single column or multiple columns.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "csv_path": {
                            "type": "string",
                            "description": "Path to the CSV file to analyze",
                        },
                        "column": {
                            "type": "string",
                            "description": "Single column name to check for null values",
                        },
                        "columns": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of column names to check for null values",
                        },
                    },
                    "required": ["csv_path"],
                },
            },
            {
                "name": "check_type_drift",
                "description": "Detect rows where values fail to parse as the expected type (numeric, integer, or date). Ignores actual null values.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "csv_path": {
                            "type": "string",
                            "description": "Path to the CSV file to analyze",
                        },
                        "column": {
                            "type": "string",
                            "description": "Column name to check for type drift",
                        },
                        "expected_type": {
                            "type": "string",
                            "enum": ["numeric", "integer", "date"],
                            "description": "Expected data type for the column",
                        },
                    },
                    "required": ["csv_path", "column", "expected_type"],
                },
            },
            {
                "name": "check_outliers",
                "description": "Detect statistical outliers in a numeric column using IQR or z-score method.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "csv_path": {
                            "type": "string",
                            "description": "Path to the CSV file to analyze",
                        },
                        "column": {
                            "type": "string",
                            "description": "Column name to check for outliers",
                        },
                        "method": {
                            "type": "string",
                            "enum": ["iqr", "zscore"],
                            "description": "Detection method: 'iqr' (Interquartile Range) or 'zscore'. Default: 'iqr'",
                        },
                        "threshold": {
                            "type": "number",
                            "description": "Threshold for outlier detection (IQR multiplier or z-score cutoff). Default: 1.5",
                        },
                    },
                    "required": ["csv_path", "column"],
                },
            },
            {
                "name": "check_invalid_values",
                "description": "Find rows with values outside the allowed set. Ignores actual null values.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "csv_path": {
                            "type": "string",
                            "description": "Path to the CSV file to analyze",
                        },
                        "column": {
                            "type": "string",
                            "description": "Column name to check",
                        },
                        "allowed_values": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of allowed values",
                        },
                    },
                    "required": ["csv_path", "column", "allowed_values"],
                },
            },
            {
                "name": "check_duplicates",
                "description": "Find duplicate rows in the CSV. Can check all columns or a subset.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "csv_path": {
                            "type": "string",
                            "description": "Path to the CSV file to analyze",
                        },
                        "subset_columns": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Columns to check for duplicates. If null, checks all columns.",
                        },
                    },
                    "required": ["csv_path"],
                },
            },
            {
                "name": "get_column_unique_values",
                "description": "Get all unique values in a column. Use this BEFORE running check_invalid_values to discover allowed values.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "csv_path": {
                            "type": "string",
                            "description": "Path to the CSV file to analyze",
                        },
                        "column": {
                            "type": "string",
                            "description": "Column name to get unique values for",
                        },
                    },
                    "required": ["csv_path", "column"],
                },
            },
        ]

    def process_tool_call(self, tool_name: str, tool_input: Dict[str, Any]) -> DQCheckResult:
        """
        Process a tool call and return a structured result.

        Args:
            tool_name: Name of the tool to execute
            tool_input: Input parameters for the tool

        Returns:
            DQCheckResult containing the check results

        Raises:
            ValueError: If tool_name is unknown or inputs are invalid
            FileNotFoundError: If CSV file does not exist
        """
        if tool_name == "check_nulls":
            return self._process_check_nulls(tool_input)
        elif tool_name == "check_type_drift":
            return self._process_check_type_drift(tool_input)
        elif tool_name == "check_outliers":
            return self._process_check_outliers(tool_input)
        elif tool_name == "check_invalid_values":
            return self._process_check_invalid_values(tool_input)
        elif tool_name == "check_duplicates":
            return self._process_check_duplicates(tool_input)
        elif tool_name == "get_column_unique_values":
            return self._process_get_column_unique_values(tool_input)
        else:
            raise ValueError(f"Unknown tool: {tool_name}")

    def _validate_csv_path(self, csv_path: str) -> None:
        """Validate that CSV file exists."""
        path = Path(csv_path)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")
        if not path.suffix.lower() == ".csv":
            raise ValueError(f"File is not a CSV: {csv_path}")

    def _process_check_nulls(self, tool_input: Dict[str, Any]) -> DQCheckResult:
        """Process check_nulls tool call (single or multiple columns)."""
        csv_path = tool_input.get("csv_path")
        column = tool_input.get("column")
        columns = tool_input.get("columns")

        if not csv_path:
            raise ValueError("check_nulls requires: csv_path")

        if not column and not columns:
            raise ValueError("check_nulls requires either: column (single) or columns (multiple)")

        self._validate_csv_path(csv_path)

        result = check_nulls(csv_path, column=column, columns=columns)

        if "error" in result:
            raise ValueError(result["error"])

        # Build appropriate details message
        if column:
            details = f"Found {result['count']} null values in column '{column}'"
        else:
            details = f"Found {result['count']} rows with null values in columns {columns}"

        return DQCheckResult(
            issue_type="nulls",
            row_indices=result["row_indices"],
            count=result["count"],
            details=details,
        )

    def _process_check_type_drift(self, tool_input: Dict[str, Any]) -> DQCheckResult:
        """Process check_type_drift tool call."""
        csv_path = tool_input.get("csv_path")
        column = tool_input.get("column")
        expected_type = tool_input.get("expected_type")

        if not all([csv_path, column, expected_type]):
            raise ValueError("check_type_drift requires: csv_path, column, expected_type")

        self._validate_csv_path(csv_path)

        result = check_type_drift(csv_path, column, expected_type)

        if "error" in result:
            raise ValueError(result["error"])

        return DQCheckResult(
            issue_type="type_drift",
            row_indices=result["row_indices"],
            count=result["count"],
            details=f"Found {result['count']} rows in column '{column}' that don't match expected type '{expected_type}'",
        )

    def _process_check_outliers(self, tool_input: Dict[str, Any]) -> DQCheckResult:
        """Process check_outliers tool call."""
        csv_path = tool_input.get("csv_path")
        column = tool_input.get("column")
        method = tool_input.get("method", "iqr")
        threshold = tool_input.get("threshold", 1.5)

        if not csv_path or not column:
            raise ValueError("check_outliers requires: csv_path, column")

        self._validate_csv_path(csv_path)

        result = check_outliers(csv_path, column, method=method, threshold=threshold)

        if "error" in result:
            raise ValueError(result["error"])

        return DQCheckResult(
            issue_type="outliers",
            row_indices=result["row_indices"],
            count=result["count"],
            details=f"Found {result['count']} outliers in column '{column}' using {method} method (threshold={threshold})",
        )

    def _process_check_invalid_values(self, tool_input: Dict[str, Any]) -> DQCheckResult:
        """Process check_invalid_values tool call."""
        csv_path = tool_input.get("csv_path")
        column = tool_input.get("column")
        allowed_values = tool_input.get("allowed_values")

        if not all([csv_path, column, allowed_values is not None]):
            raise ValueError("check_invalid_values requires: csv_path, column, allowed_values")

        self._validate_csv_path(csv_path)

        result = check_invalid_values(csv_path, column, allowed_values)

        if "error" in result:
            raise ValueError(result["error"])

        return DQCheckResult(
            issue_type="invalid_values",
            row_indices=result["row_indices"],
            count=result["count"],
            details=f"Found {result['count']} rows in column '{column}' with values outside allowed set: {allowed_values}",
        )

    def _process_check_duplicates(self, tool_input: Dict[str, Any]) -> DQCheckResult:
        """Process check_duplicates tool call."""
        csv_path = tool_input.get("csv_path")
        subset_columns = tool_input.get("subset_columns")

        if not csv_path:
            raise ValueError("check_duplicates requires: csv_path")

        self._validate_csv_path(csv_path)

        result = check_duplicates(csv_path, subset_columns)

        if "error" in result:
            raise ValueError(result["error"])

        subset_desc = f"columns {subset_columns}" if subset_columns else "all columns"
        return DQCheckResult(
            issue_type="duplicates",
            row_indices=result["row_indices"],
            count=result["count"],
            details=f"Found {result['count']} duplicate rows checking {subset_desc}",
        )

    def _process_get_column_unique_values(self, tool_input: Dict[str, Any]) -> DQCheckResult:
        """Process get_column_unique_values tool call."""
        csv_path = tool_input.get("csv_path")
        column = tool_input.get("column")

        if not csv_path or not column:
            raise ValueError("get_column_unique_values requires: csv_path, column")

        self._validate_csv_path(csv_path)

        result = get_column_unique_values(csv_path, column)

        return DQCheckResult(
            issue_type="column_metadata",
            row_indices=[],
            count=result["total_unique"],
            details=f"Column '{result['column']}' has {result['total_unique']} unique values: {result['unique_values']}",
        )


def main() -> None:
    """
    CLI entry point for the MCP server.

    Parses command-line arguments and executes a single tool call,
    printing the result as JSON to stdout.

    Usage:
        python mcp_server.py check_nulls data/orders.csv customer_id
        python mcp_server.py check_nulls data/orders.csv customer_id email
        python mcp_server.py check_type_drift data/orders.csv amount numeric
        python mcp_server.py check_outliers data/orders.csv amount iqr 1.5
        python mcp_server.py check_invalid_values data/orders.csv status pending shipped delivered cancelled
        python mcp_server.py check_duplicates data/orders.csv
    """
    if len(sys.argv) < 2:
        print(
            json.dumps(
                {
                    "error": "Usage: python mcp_server.py <tool_name> <csv_path> [<args>...]"
                }
            )
        )
        sys.exit(1)

    tool_name = sys.argv[1]
    server = MCPServer()

    try:
        # Build tool input based on tool name
        if tool_name == "check_nulls":
            if len(sys.argv) < 3:
                raise ValueError("check_nulls requires: csv_path [column] [col1 col2 ...]")
            tool_input = {"csv_path": sys.argv[2]}
            if len(sys.argv) > 3:
                # If only one extra arg, treat as single column (backward compatible)
                if len(sys.argv) == 4:
                    tool_input["column"] = sys.argv[3]
                # If multiple args, treat as columns list
                else:
                    tool_input["columns"] = sys.argv[3:]

        elif tool_name == "check_type_drift":
            if len(sys.argv) < 5:
                raise ValueError("check_type_drift requires: csv_path, column, expected_type")
            tool_input = {
                "csv_path": sys.argv[2],
                "column": sys.argv[3],
                "expected_type": sys.argv[4],
            }

        elif tool_name == "check_outliers":
            if len(sys.argv) < 4:
                raise ValueError("check_outliers requires: csv_path, column [method] [threshold]")
            tool_input = {
                "csv_path": sys.argv[2],
                "column": sys.argv[3],
            }
            if len(sys.argv) > 4:
                tool_input["method"] = sys.argv[4]
            if len(sys.argv) > 5:
                tool_input["threshold"] = float(sys.argv[5])

        elif tool_name == "check_invalid_values":
            if len(sys.argv) < 5:
                raise ValueError(
                    "check_invalid_values requires: csv_path, column, allowed_value1 [allowed_value2 ...]"
                )
            tool_input = {
                "csv_path": sys.argv[2],
                "column": sys.argv[3],
                "allowed_values": sys.argv[4:],
            }

        elif tool_name == "check_duplicates":
            if len(sys.argv) < 3:
                raise ValueError("check_duplicates requires: csv_path [column1 column2 ...]")
            tool_input = {"csv_path": sys.argv[2]}
            if len(sys.argv) > 3:
                tool_input["subset_columns"] = sys.argv[3:]

        elif tool_name == "get_column_unique_values":
            if len(sys.argv) < 4:
                raise ValueError("get_column_unique_values requires: csv_path column")
            tool_input = {"csv_path": sys.argv[2], "column": sys.argv[3]}

        else:
            raise ValueError(f"Unknown tool: {tool_name}")

        # Execute the tool call
        result = server.process_tool_call(tool_name, tool_input)

        # Print result as JSON
        print(json.dumps(result.model_dump()))

    except (ValueError, FileNotFoundError) as e:
        error_result = {"error": str(e)}
        print(json.dumps(error_result))
        sys.exit(1)
    except Exception as e:
        error_result = {"error": f"Unexpected error: {str(e)}"}
        print(json.dumps(error_result))
        sys.exit(1)


if __name__ == "__main__":
    main()
