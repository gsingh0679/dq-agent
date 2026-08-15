import os
import json
import re
import anthropic
import pandas as pd
from tools.dq_tools import TOOL_SCHEMAS, run_tool

# Get model from env var, with default
MODEL = os.getenv("DQ_AGENT_MODEL", "claude-haiku-4-5-20251001")


def extract_json_from_text(text: str) -> dict | None:
    """Extract JSON from text, handling markdown code blocks."""
    text = text.strip()

    # Try to extract from markdown code blocks first
    json_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
    if json_match:
        json_text = json_match.group(1).strip()
        try:
            return json.loads(json_text)
        except json.JSONDecodeError:
            pass

    # Try direct JSON parsing
    if text.startswith("{"):
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

    return None


def get_data_schema_preview(csv_path: str) -> str:
    """Get schema preview of CSV: columns, dtypes, and sample rows."""
    df = pd.read_csv(csv_path)

    schema_info = f"""
CSV File: {csv_path}
Shape: {df.shape[0]} rows, {df.shape[1]} columns

Columns and Data Types:
{df.dtypes.to_string()}

Sample Rows (first 5):
{df.head().to_string()}

Column Value Ranges/Samples:
{json.dumps({col: {
    'type': str(df[col].dtype),
    'null_count': int(df[col].isna().sum()),
    'sample_values': df[col].dropna().head(3).tolist()
} for col in df.columns}, indent=2, default=str)}
"""
    return schema_info


def run_agent_loop(csv_path: str, max_turns: int = 12) -> dict:
    """Run the agent tool-use loop."""

    # Initialize client with API key
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY environment variable not set")

    client = anthropic.Anthropic(api_key=api_key)

    # Get schema preview
    schema_preview = get_data_schema_preview(csv_path)

    system_prompt = f"""You are a data quality analyst. You have access to 5 data quality checking tools:
1. check_nulls - Find rows with missing values
2. check_duplicates - Find duplicate rows
3. check_type_drift - Detect type conversion errors
4. check_outliers - Find statistical outliers
5. check_invalid_values - Find values outside allowed sets

IMPORTANT SCHEMA CONSTRAINTS:
- status column: Valid values are 'pending', 'shipped', 'delivered', 'cancelled'
  When checking for invalid_values on the status column, use EXACTLY these allowed values.

Here's the data you'll be analyzing:

{schema_preview}

Your task:
- Examine the data schema and sample values
- Decide which checks are most relevant based on what you observe
- Use the available tools to investigate data quality issues
- For the status column check_invalid_values, always use: ['pending', 'shipped', 'delivered', 'cancelled']
- You may skip tools if they don't seem relevant
- You may call the same tool multiple times with different parameters
- Stop when you've investigated enough to provide a comprehensive assessment

At the end, provide a final JSON report with this structure:
{{
  "issues_found": [
    {{
      "issue_type": "nulls|duplicates|type_drift|outliers|invalid_values",
      "column": "column_name",
      "row_count": number,
      "row_indices": [list of row indices],
      "evidence": "brief description of the issue"
    }}
  ],
  "checks_not_needed": ["list of checks you decided not to run and why"]
}}

Only output valid JSON for the final report - no additional text."""

    # Initialize conversation
    messages = []
    transcript = []

    print("=" * 70)
    print(f"Starting Data Quality Analysis Agent")
    print(f"Model: {MODEL}")
    print(f"CSV: {csv_path}")
    print("=" * 70)
    print()

    # Initial message to agent
    initial_message = {
        "role": "user",
        "content": "Please analyze the data quality of this CSV file. Use your tools to investigate potential issues."
    }
    messages.append(initial_message)
    transcript.append({
        "type": "user_message",
        "content": initial_message["content"]
    })

    print("USER: Please analyze the data quality of this CSV file. Use your tools to investigate potential issues.\n")

    # Tool-use loop
    turn = 0
    final_report = None

    while turn < max_turns:
        turn += 1
        print(f"--- Turn {turn} ---")

        # Call model
        response = client.messages.create(
            model=MODEL,
            max_tokens=4096,
            system=system_prompt,
            tools=TOOL_SCHEMAS,
            messages=messages
        )

        # Process response content
        has_tool_use = False
        tool_use_blocks = []

        for block in response.content:
            if block.type == "text":
                print(f"AGENT: {block.text}\n")
                transcript.append({
                    "type": "agent_text",
                    "turn": turn,
                    "content": block.text
                })

                # Check if this is the final JSON report
                extracted = extract_json_from_text(block.text)
                if extracted:
                    final_report = extracted

            elif block.type == "tool_use":
                has_tool_use = True
                tool_use_blocks.append(block)

        # Execute all tool_use blocks
        if has_tool_use:
            # Add assistant message with all blocks
            messages.append({
                "role": "assistant",
                "content": response.content
            })

            # Process each tool_use block
            tool_results = []

            for block in tool_use_blocks:
                tool_name = block.name
                tool_input = block.input
                tool_use_id = block.id

                print(f"TOOL CALL: {tool_name}")
                print(f"  Input: {json.dumps(tool_input, indent=2)}")

                transcript.append({
                    "type": "tool_call",
                    "turn": turn,
                    "tool_name": tool_name,
                    "tool_input": tool_input,
                    "tool_use_id": tool_use_id
                })

                # Execute tool
                tool_result = run_tool(tool_name, tool_input)

                print(f"  Result: {json.dumps(tool_result, indent=2)}\n")

                transcript.append({
                    "type": "tool_result",
                    "turn": turn,
                    "tool_name": tool_name,
                    "tool_use_id": tool_use_id,
                    "result": tool_result
                })

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_use_id,
                    "content": json.dumps(tool_result)
                })

            # Add all tool results in a single user message
            messages.append({
                "role": "user",
                "content": tool_results
            })
        else:
            # No tool use, add assistant message
            messages.append({
                "role": "assistant",
                "content": response.content
            })

        # Stop if no tool use
        if not has_tool_use:
            print(f"--- End of Analysis (Turn {turn}) ---\n")
            break

        print()

    # If we hit max turns without a final report, make one from context
    if final_report is None:
        print("Warning: No valid JSON report generated by model")
        final_report = {
            "issues_found": [],
            "checks_not_needed": [],
            "note": "Agent reached max turns without generating final report"
        }

    # Save transcript
    transcript_data = {
        "model": MODEL,
        "csv_path": csv_path,
        "turns_completed": turn,
        "final_report": final_report,
        "transcript": transcript
    }

    with open("agent_run_log.json", "w") as f:
        json.dump(transcript_data, f, indent=2)

    print("\n" + "=" * 70)
    print("Analysis Complete")
    print("=" * 70)
    print(f"Transcript saved to: agent_run_log.json")
    print()

    if final_report:
        print("FINAL REPORT:")
        print(json.dumps(final_report, indent=2))

    return final_report


if __name__ == "__main__":
    csv_path = "data/orders.csv"
    run_agent_loop(csv_path)
