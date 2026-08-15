"""
Agent v2: Data Quality Orchestrator using MCP Server.

Orchestrates the MCP server to perform comprehensive data quality analysis
using the Anthropic SDK with multi-turn conversation and tool use.
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from anthropic import Anthropic


class MCPSubprocessManager:
    """Manages the MCP server subprocess."""

    def __init__(self, mcp_script_path: str) -> None:
        """Initialize the MCP manager.

        Args:
            mcp_script_path: Path to mcp_server.py
        """
        self.mcp_script_path = mcp_script_path
        self.process = None

    def start_mcp_server(self) -> None:
        """Start the MCP server as a subprocess."""
        try:
            self.process = subprocess.Popen(
                [sys.executable, self.mcp_script_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to start MCP server: {e}")

    def stop_mcp_server(self) -> None:
        """Stop the MCP server subprocess gracefully."""
        if self.process is None:
            return

        try:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        except Exception as e:
            print(f"Warning: Error stopping MCP server: {e}", file=sys.stderr)

    def call_tool(self, tool_name: str, tool_input: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute a tool via MCP server CLI.

        Args:
            tool_name: Name of the tool to execute
            tool_input: Input parameters for the tool

        Returns:
            JSON result from the tool

        Raises:
            RuntimeError: If tool execution fails
        """
        # Build command-line arguments
        args = [sys.executable, self.mcp_script_path, tool_name]

        # Add tool-specific arguments
        if tool_name == "check_nulls":
            csv_path = tool_input.get("csv_path")
            if not csv_path:
                raise ValueError("check_nulls requires csv_path")
            args.append(csv_path)
            if "column" in tool_input:
                args.append(tool_input["column"])
            elif "columns" in tool_input:
                args.extend(tool_input["columns"])

        elif tool_name == "check_type_drift":
            csv_path = tool_input.get("csv_path")
            column = tool_input.get("column")
            expected_type = tool_input.get("expected_type")
            if not all([csv_path, column, expected_type]):
                raise ValueError("check_type_drift requires: csv_path, column, expected_type")
            args.extend([csv_path, column, expected_type])

        elif tool_name == "check_outliers":
            csv_path = tool_input.get("csv_path")
            column = tool_input.get("column")
            if not csv_path or not column:
                raise ValueError("check_outliers requires: csv_path, column")
            args.extend([csv_path, column])
            if "method" in tool_input:
                args.append(tool_input["method"])
            if "threshold" in tool_input:
                args.append(str(tool_input["threshold"]))

        elif tool_name == "check_invalid_values":
            csv_path = tool_input.get("csv_path")
            column = tool_input.get("column")
            allowed_values = tool_input.get("allowed_values")
            if not all([csv_path, column, allowed_values]):
                raise ValueError("check_invalid_values requires: csv_path, column, allowed_values")
            args.extend([csv_path, column])
            args.extend(allowed_values)

        elif tool_name == "check_duplicates":
            csv_path = tool_input.get("csv_path")
            if not csv_path:
                raise ValueError("check_duplicates requires csv_path")
            args.append(csv_path)
            if "subset_columns" in tool_input:
                args.extend(tool_input["subset_columns"])

        else:
            raise ValueError(f"Unknown tool: {tool_name}")

        # Execute the tool
        try:
            result = subprocess.run(
                args,
                capture_output=True,
                text=True,
                timeout=30,
            )

            if result.returncode != 0:
                raise RuntimeError(f"Tool execution failed: {result.stderr}")

            return json.loads(result.stdout)

        except subprocess.TimeoutExpired:
            raise RuntimeError(f"Tool execution timed out: {tool_name}")
        except json.JSONDecodeError as e:
            raise RuntimeError(f"Invalid JSON response from tool: {e}")
        except Exception as e:
            raise RuntimeError(f"Tool execution error: {e}")


def get_tool_definitions() -> List[Dict[str, Any]]:
    """Get tool definitions for the Anthropic API."""
    return [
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
            "description": "Get all unique values in a column. Use this BEFORE running check_invalid_values to discover allowed values and prime domain knowledge.",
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


def run_dq_agent(csv_path: str) -> Dict[str, Any]:
    """
    Run the data quality agent.

    Args:
        csv_path: Path to the CSV file to analyze

    Returns:
        Dictionary containing the agent run results
    """
    start_time = time.time()
    mcp_manager = MCPSubprocessManager("mcp-build/mcp_server.py")
    dq_issues: Dict[str, Dict[str, Any]] = {}
    conversation_log: List[Dict[str, Any]] = []
    metrics = {
        "total_calls": 0,
        "successful_calls": 0,
        "failed_calls": 0,
    }

    try:
        # Start MCP server
        print(f"Starting MCP server...", file=sys.stderr)
        mcp_manager.start_mcp_server()

        # Load CSV data
        print(f"Loading CSV: {csv_path}", file=sys.stderr)
        df = pd.read_csv(csv_path)
        schema = {col: str(df[col].dtype) for col in df.columns}
        sample_data = df.head(5).to_dict(orient="records")

        # Initialize Anthropic client
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable not set")

        client = Anthropic(api_key=api_key)

        # Build user prompt
        user_prompt = f"""
Analyze the following CSV file for data quality issues.

**File**: {csv_path}
**Total Rows**: {len(df)}
**Columns**: {list(df.columns)}

**Schema**:
{json.dumps(schema, indent=2)}

**Sample Data (first 5 rows)**:
{json.dumps(sample_data, indent=2)}

Use the available tools to thoroughly check for:
1. Null/missing values across columns
2. Type mismatches and data drift
3. Statistical outliers
4. Invalid categorical values
5. Duplicate rows

Be thorough but efficient. After analyzing, provide a final summary of all issues found.
"""

        # Add to conversation log
        conversation_log.append({
            "role": "user",
            "content": user_prompt
        })

        # System prompt
        system_prompt = """You are a data quality expert. Analyze the provided CSV file for data quality issues using the available tools. Be thorough but efficient.

IMPORTANT: Before running check_invalid_values on any categorical column, FIRST use get_column_unique_values to discover the actual domain values in that column. This ensures you pass the correct allowed_values list to check_invalid_values and avoid false positives.

Workflow for categorical validation:
1. Call get_column_unique_values(csv_path, column) to see what values exist
2. Review the returned unique_values list
3. Call check_invalid_values(csv_path, column, allowed_values=<the values you found>)

After analyzing all issues, provide a final summary of all issues found."""

        # Multi-turn loop
        print("Starting agent conversation loop...", file=sys.stderr)
        messages = [{"role": "user", "content": user_prompt}]
        tool_definitions = get_tool_definitions()

        max_turns = 20
        turn = 0

        while turn < max_turns:
            turn += 1
            print(f"Turn {turn}...", file=sys.stderr)

            # Call Claude
            response = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=2048,
                system=system_prompt,
                tools=tool_definitions,
                messages=messages,
            )

            # Extract all tool_use blocks
            tool_uses = [block for block in response.content if block.type == "tool_use"]

            # Check if Claude wants to use tools
            if tool_uses:
                print(f"  Found {len(tool_uses)} tool calls", file=sys.stderr)

                # Log the assistant response with tool calls
                assistant_content = ""
                for block in response.content:
                    if hasattr(block, "text"):
                        assistant_content = block.text
                        break

                conversation_log.append({
                    "role": "assistant",
                    "content": assistant_content,
                })

                # IMPORTANT: Build tool_result blocks for ALL tool_uses
                tool_results = []
                for tool_use in tool_uses:
                    tool_name = tool_use.name
                    tool_input = tool_use.input
                    tool_use_id = tool_use.id

                    print(f"  Tool call: {tool_name}", file=sys.stderr)
                    metrics["total_calls"] += 1

                    try:
                        # Execute tool
                        tool_result = mcp_manager.call_tool(tool_name, tool_input)

                        # Extract issue data if successful
                        if "error" not in tool_result:
                            issue_type = tool_result.get("issue_type", tool_result.get("check", "unknown"))
                            if issue_type not in dq_issues:
                                dq_issues[issue_type] = {
                                    "count": 0,
                                    "row_indices": [],
                                }
                            dq_issues[issue_type]["count"] = tool_result.get("count", 0)
                            dq_issues[issue_type]["row_indices"] = tool_result.get("row_indices", [])

                        # Add to conversation log
                        conversation_log.append({
                            "tool_use": {
                                "id": tool_use_id,
                                "name": tool_name,
                                "input": tool_input,
                                "result": tool_result,
                            }
                        })

                        metrics["successful_calls"] += 1

                        # Build tool result block
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": tool_use_id,
                            "content": json.dumps(tool_result),
                        })

                    except Exception as e:
                        error_msg = f"Tool execution failed: {str(e)}"
                        print(f"  Error: {error_msg}", file=sys.stderr)
                        metrics["failed_calls"] += 1

                        conversation_log.append({
                            "tool_use": {
                                "id": tool_use_id,
                                "name": tool_name,
                                "input": tool_input,
                                "error": error_msg,
                            }
                        })

                        # Build error tool result block
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": tool_use_id,
                            "content": json.dumps({"error": error_msg}),
                            "is_error": True,
                        })

                # CRITICAL: Append assistant's tool_use response + all tool_results to messages
                messages.append({
                    "role": "assistant",
                    "content": response.content,
                })

                messages.append({
                    "role": "user",
                    "content": tool_results,
                })

            else:
                # Claude is done (stop_reason == "end_turn")
                # Extract final summary
                final_summary = ""
                for block in response.content:
                    if hasattr(block, "text"):
                        final_summary = block.text
                        break

                conversation_log.append({
                    "role": "assistant",
                    "content": final_summary,
                })

                print(f"Agent analysis complete.", file=sys.stderr)
                break

        # Calculate duration
        duration_seconds = time.time() - start_time

        # Compile results
        return {
            "timestamp": datetime.now().isoformat(),
            "csv_file": csv_path,
            "total_rows": len(df),
            "schema": schema,
            "dq_issues": dq_issues,
            "conversation_log": conversation_log,
            "final_summary": conversation_log[-1].get("content", "") if conversation_log else "",
            "metrics": {
                **metrics,
                "duration_seconds": duration_seconds,
            },
        }

    finally:
        # Always stop the MCP server
        print("Stopping MCP server...", file=sys.stderr)
        mcp_manager.stop_mcp_server()


def main() -> None:
    """Main entry point."""
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/orders.csv"

    if not Path(csv_path).exists():
        print(f"Error: CSV file not found: {csv_path}", file=sys.stderr)
        sys.exit(1)

    try:
        # Run the agent
        results = run_dq_agent(csv_path)

        # Write results to file
        output_path = Path("mcp-build/agent_run_log_v2.json")
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(results, f, indent=2)

        print(f"\nAgent run complete! Results saved to {output_path}", file=sys.stderr)
        print(f"\nSummary:")
        print(f"  Total rows: {results['total_rows']}")
        print(f"  DQ issues found: {len(results['dq_issues'])}")
        print(f"  Tool calls: {results['metrics']['successful_calls']}/{results['metrics']['total_calls']}")
        print(f"  Duration: {results['metrics']['duration_seconds']:.2f}s")

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
