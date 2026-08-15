#!/usr/bin/env python3
"""
MCP Integration Test Suite

Verifies that:
1. All imports work correctly
2. All 6 MCP tools execute via subprocess
3. JSON responses are valid
4. System is ready for agent deployment
"""

import json
import subprocess
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_imports():
    """Test that all required modules can be imported."""
    print("\n" + "=" * 80)
    print("STEP 1: Testing Imports")
    print("=" * 80)

    try:
        from tools.dq_helpers import get_column_unique_values, get_column_stats
        print("✓ Imported from tools.dq_helpers:")
        print("  - get_column_unique_values")
        print("  - get_column_stats")

        from tools.dq_tools import (
            check_nulls,
            check_type_drift,
            check_outliers,
            check_invalid_values,
            check_duplicates,
        )
        print("✓ Imported from tools.dq_tools:")
        print("  - check_nulls")
        print("  - check_type_drift")
        print("  - check_outliers")
        print("  - check_invalid_values")
        print("  - check_duplicates")

        print("\n✓ All imports successful")
        return True

    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False


def test_mcp_tool(tool_name, args, expected_count=None):
    """
    Test a single MCP tool via subprocess.

    Args:
        tool_name: Name of the tool (e.g., "check_nulls")
        args: List of arguments for the tool
        expected_count: Expected count value in response (optional)

    Returns:
        Tuple of (success, message)
    """
    try:
        # Build command
        cmd = [sys.executable, "mcp-build/mcp_server.py", tool_name] + args

        # Execute
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)

        # Check return code
        if result.returncode != 0:
            return False, f"Return code: {result.returncode}"

        # Parse JSON
        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError as e:
            return False, f"Invalid JSON: {e}"

        # Validate structure
        required_fields = ["issue_type", "row_indices", "count", "details"]
        for field in required_fields:
            if field not in data:
                return False, f"Missing field: {field}"

        # Check expected count if provided
        if expected_count is not None and data["count"] != expected_count:
            return False, f"Expected count {expected_count}, got {data['count']}"

        return True, f"Count: {data['count']}, Type: {data['issue_type']}"

    except subprocess.TimeoutExpired:
        return False, "Timeout (>10s)"
    except Exception as e:
        return False, str(e)


def test_mcp_tools():
    """Test all 6 MCP tools via subprocess."""
    print("\n" + "=" * 80)
    print("STEP 2: Testing 6 MCP Tools via Subprocess")
    print("=" * 80)

    tools = [
        {
            "name": "check_nulls",
            "args": ["data/orders.csv", "customer_id"],
            "expected_count": 6,
        },
        {
            "name": "check_type_drift",
            "args": ["data/orders.csv", "amount", "numeric"],
            "expected_count": 5,
        },
        {
            "name": "check_outliers",
            "args": ["data/orders.csv", "amount", "iqr", "1.5"],
            "expected_count": 3,
        },
        {
            "name": "check_invalid_values",
            "args": ["data/orders.csv", "status", "pending", "shipped", "delivered", "cancelled"],
            "expected_count": 4,
        },
        {
            "name": "check_duplicates",
            "args": ["data/orders.csv"],
            "expected_count": 4,
        },
        {
            "name": "get_column_unique_values",
            "args": ["data/orders.csv", "status"],
            "expected_count": 8,
        },
    ]

    passed = 0
    failed = 0
    results = []

    for i, tool in enumerate(tools, 1):
        tool_name = tool["name"]
        args = tool["args"]
        expected_count = tool.get("expected_count")

        print(f"\nTool {i}: {tool_name}")
        print("-" * 80)

        success, message = test_mcp_tool(tool_name, args, expected_count)

        if success:
            print(f"  ✓ PASS: {message}")
            passed += 1
            results.append((tool_name, True, message))
        else:
            print(f"  ✗ FAIL: {message}")
            failed += 1
            results.append((tool_name, False, message))

    return passed, failed, results


def print_summary(passed, failed, results):
    """Print test summary."""
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)

    total = passed + failed

    for tool_name, success, message in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"{status}: {tool_name:<35} {message}")

    print("-" * 80)
    print(f"Total: {passed}/{total} tests passed")

    if failed == 0:
        print("\n" + "=" * 80)
        print("✓ ALL 6 MCP TOOLS VERIFIED VIA SUBPROCESS")
        print("=" * 80)
        print("\nSystem is ready for agent deployment!")
        print("Run: export ANTHROPIC_API_KEY='sk-...'")
        print("     python mcp-build/agent_v2.py data/orders.csv")
        return True
    else:
        print("\n" + "=" * 80)
        print(f"✗ {failed} TOOL(S) FAILED")
        print("=" * 80)
        return False


def main():
    """Run all tests."""
    print("\n" + "=" * 80)
    print("MCP INTEGRATION TEST SUITE")
    print("=" * 80)

    # Step 1: Test imports
    if not test_imports():
        print("\n✗ Import tests failed")
        return 1

    # Step 2: Test MCP tools
    passed, failed, results = test_mcp_tools()

    # Step 3: Print summary
    success = print_summary(passed, failed, results)

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
