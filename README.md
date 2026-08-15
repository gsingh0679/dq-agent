# Data Quality Agent - Comprehensive Documentation

## Table of Contents
1. [Project Overview](#project-overview)
2. [Architecture](#architecture)
3. [Setup Instructions](#setup-instructions)
4. [Component Documentation](#component-documentation)
5. [How to Run End-to-End](#how-to-run-end-to-end)
6. [Results Interpretation](#results-interpretation)
7. [Lessons Learned](#lessons-learned)
8. [Next Steps - Week 2](#next-steps---week-2)

---

## Project Overview

### What It Does

The **Data Quality Agent** is an autonomous system that analyzes CSV datasets to detect and report data quality issues. Built with Claude's tool-use capabilities, the agent:

- Examines data schemas and sample values
- Runs systematic quality checks without manual intervention
- Detects 5 types of data quality issues:
  - **Nulls** - Missing values in critical columns
  - **Type Drift** - Values that fail to parse as expected types
  - **Outliers** - Statistical anomalies in numeric columns
  - **Invalid Values** - Data outside allowed value sets
  - **Duplicates** - Exact row duplications in the dataset
- Generates structured JSON reports with precise row indices
- Evaluates its own performance against ground truth

### Why It Matters

Data quality is foundational to analytics, ML, and business intelligence. This project demonstrates:

- **Agentic AI in Practice** - Claude autonomously decides which checks to run and in what order
- **Tool-Use Architecture** - Shows how to build reliable LLM-powered automation with deterministic tools
- **Systematic Evaluation** - Measures precision, recall, and F1 scores to assess agent performance
- **Production Pattern** - Implements a replicable pattern for data-centric agent tasks

### Key Features

✓ **Autonomous Decision-Making** - Agent chooses relevant checks based on data schema  
✓ **Deterministic Tools** - Python tools provide ground truth for evaluation  
✓ **Structured Output** - JSON reports enable automated downstream processing  
✓ **Evaluation Framework** - Built-in precision/recall/F1 scoring  
✓ **Extensible Design** - Easy to add new check types and data issues  

---

## Architecture

### System Overview

```
┌─────────────────────────────────────────────────────────────┐
│                     DATA QUALITY AGENT                       │
└─────────────────────────────────────────────────────────────┘
                              │
                    ┌─────────┴─────────┐
                    │                   │
          ┌─────────▼──────────┐  ┌────▼─────────────┐
          │   Claude Agent     │  │  Tool Registry   │
          │   (Tool-Use Loop)  │  │  (5 DQ Checks)   │
          └─────────┬──────────┘  └────┬─────────────┘
                    │                   │
        ┌───────────┴───────────┐       │
        │                       │       │
    ┌───▼──────┐    ┌──────────▼────┐  │
    │ Schema   │    │ CSV Dataset    │  │
    │ Preview  │    │ (orders.csv)   │  │
    └──────────┘    └────────────────┘  │
                                        │
                    ┌───────────────────┘
                    │
        ┌───────────▼────────────┐
        │  Tool Execution Layer  │
        ├────────────────────────┤
        │ • check_nulls          │
        │ • check_type_drift     │
        │ • check_outliers       │
        │ • check_invalid_values │
        │ • check_duplicates     │
        └───────────┬────────────┘
                    │
        ┌───────────▼────────────┐
        │  Results & Reporting   │
        ├────────────────────────┤
        │ • agent_run_log.json   │
        │ • Final JSON Report    │
        │ • Tool Execution Log   │
        └────────────────────────┘
```

### Agent Loop Flow

```
1. INITIALIZATION
   ├─ Read CSV file
   ├─ Generate schema preview
   ├─ Pass to Claude with system prompt

2. TOOL-USE LOOP (Max 12 turns)
   ├─ Claude analyzes data & schema
   ├─ Claude decides which checks are relevant
   ├─ Claude calls one or more tools
   ├─ Tools execute and return results
   ├─ Claude receives results
   ├─ Claude decides next action
   └─ Repeat until Claude stops (no more tool use)

3. FINAL REPORT
   ├─ Claude generates JSON report with:
   │  ├─ issues_found (array of detected issues)
   │  ├─ row_indices (exact affected rows)
   │  └─ evidence (brief description)
   └─ Save to agent_run_log.json

4. EVALUATION
   ├─ Compare agent results vs ground truth
   ├─ Calculate TP, FP, FN per issue type
   ├─ Compute precision, recall, F1
   └─ Generate eval_results.json
```

### Tool Schemas

Each tool is a Python function with:
- **Input schema** - Defined for Claude's tool-use API
- **Logic** - Pandas-based data analysis
- **Output** - Structured dict with results

**Example: check_invalid_values**
```python
Input:
  {
    "csv_path": "data/orders.csv",
    "column": "status",
    "allowed_values": ["pending", "shipped", "delivered", "cancelled"]
  }

Output:
  {
    "check": "invalid_values",
    "column": "status",
    "allowed_values": ["pending", "shipped", "delivered", "cancelled"],
    "count": 4,
    "row_indices": [150, 151, 152, 153]
  }
```

### Evaluation Framework

```
Ground Truth (gold standard)
         │
         ▼
   ┌─────────────┐
   │ 5 Issues    │
   │ 22 Total    │────┐
   │ Problem     │    │
   │ Rows        │    │
   └─────────────┘    │
                      │
                      ▼
              ┌──────────────────┐
              │  Comparison      │
              │                  │
Agent Results │  TP = Intersection
22 Rows    ───┼─ FP = Agent Only
              │  FN = GT Only
              │
              └──────────────────┐
                                 │
              ┌──────────────────┘
              │
              ▼
        ┌──────────────────┐
        │ Metrics          │
        ├──────────────────┤
        │ Precision = TP/(TP+FP)
        │ Recall = TP/(TP+FN)
        │ F1 = 2·(P·R)/(P+R)
        └──────────────────┘
```

---

## Setup Instructions

### Prerequisites

- **Python 3.8+**
- **pip** (Python package manager)
- **ANTHROPIC_API_KEY** (get from https://console.anthropic.com)

### Installation

#### 1. Clone Repository
```bash
cd /home/guru/projects/dq-agent
```

#### 2. Install Dependencies
```bash
pip install pandas numpy anthropic
```

**Packages:**
- `pandas` - Data manipulation and CSV handling
- `numpy` - Numerical operations for statistics
- `anthropic` - Claude API client

#### 3. Set API Key
```bash
export ANTHROPIC_API_KEY=sk-your-api-key-here
```

**Alternative:** Create `.env` file and load it:
```bash
echo "ANTHROPIC_API_KEY=sk-your-api-key-here" > .env
export $(cat .env | xargs)
```

### Directory Structure

```
dq-agent/
├── README.md                        # This file
├── agent.py                         # Main agent loop
├── evaluate.py                      # Evaluation framework
├── data/
│   ├── generate_test_data.py       # Test data generator
│   ├── orders.csv                  # Test dataset (204 rows)
│   └── ground_truth.json           # Ground truth issues
├── tools/
│   ├── __init__.py
│   └── dq_tools.py                 # 5 data quality check functions
├── agent_run_log.json              # Agent execution log (generated)
└── eval_results.json               # Evaluation results (generated)
```

### Configuration

The agent uses these default settings:

**agent.py**
```python
MODEL = os.getenv("DQ_AGENT_MODEL", "claude-haiku-4-5-20251001")
MAX_TURNS = 12  # Maximum agent loop iterations
```

To override model:
```bash
export DQ_AGENT_MODEL=claude-opus-5
python agent.py
```

---

## Component Documentation

### 1. generate_test_data.py

**Purpose:** Creates a realistic CSV dataset with known data quality issues for testing and evaluation.

**What It Does:**
- Generates 200 base rows of realistic order data
- Injects 5 known issues at specific row indices
- Creates ground_truth.json for evaluation
- Uses numpy.random.seed(42) for reproducibility

**Key Functions:**

```python
def generate_test_data():
    """Generates orders.csv and ground_truth.json"""
    
    # Creates dataset with columns:
    # - order_id: Sequential IDs 1-200
    # - customer_id: Random integers 1000-2000
    # - order_date: Random dates in 2024
    # - amount: Random floats 10-1000
    # - status: Random choice of valid values
    # - email: Format customer{i}@example.com
```

**Issues Injected:**

| Issue Type | Rows | Details |
|-----------|------|---------|
| **Nulls** | 10-15 | 6 rows with NaN in customer_id |
| **Type Drift** | 50-54 | 5 rows with 'pending_review' string in amount |
| **Outliers** | 100-102 | 3 rows with amount = 999999.99 |
| **Invalid Values** | 150-153 | 4 rows with status ∉ allowed_set |
| **Duplicates** | 200-203 | 4 rows exact copies of rows 30,75,120,180 |

**Inputs:**
- None (hardcoded parameters)

**Outputs:**
- `data/orders.csv` - 204 rows × 6 columns
- `data/ground_truth.json` - 5 issues with exact row indices

**Running:**
```bash
python data/generate_test_data.py
```

**Output:**
```
Generated dataset with 204 rows
Ground truth issues tracked:
  - nulls: 6 rows affected
  - type_drift: 5 rows affected
  - outliers: 3 rows affected
  - invalid_values: 4 rows affected
  - duplicates: 4 rows affected
```

---

### 2. dq_tools.py

**Purpose:** Implements 5 deterministic data quality checking functions that the agent calls via the tool-use API.

**Tool Schemas:** Defined as JSON schema for Claude's Messages API tool-use feature.

#### check_nulls()

**Purpose:** Find rows with missing values in a specified column.

```python
def check_nulls(csv_path: str, column: str) -> Dict[str, Any]:
    """Find rows with null/missing values in a specified column."""
```

**Logic:**
- Load CSV
- Check column exists
- Use `df[column].isna()` to find missing values
- Return sorted row indices

**Example:**
```python
result = check_nulls("data/orders.csv", "customer_id")
# Output: 
# {
#   "check": "nulls",
#   "column": "customer_id",
#   "count": 6,
#   "row_indices": [10, 11, 12, 13, 14, 15]
# }
```

---

#### check_type_drift()

**Purpose:** Detect rows where values fail to parse as the expected type. Ignores actual nulls.

```python
def check_type_drift(csv_path: str, column: str, expected_type: str) -> Dict[str, Any]:
    """
    Detect type conversion errors.
    
    Args:
        expected_type: 'numeric', 'integer', or 'date'
    """
```

**Logic:**
- Skip actual null values
- Try to convert each value to expected type
- Catch ValueError/TypeError
- Collect row indices of failed conversions

**Supported Types:**
- `numeric` - float() conversion
- `integer` - int() conversion
- `date` - pd.to_datetime() conversion

**Example:**
```python
result = check_type_drift("data/orders.csv", "amount", "numeric")
# Detects: 5 rows with 'pending_review' string in numeric amount column
```

---

#### check_outliers()

**Purpose:** Detect statistical outliers using IQR or z-score methods.

```python
def check_outliers(csv_path: str, column: str, method: str = "iqr", 
                   threshold: float = 1.5) -> Dict[str, Any]:
    """
    Detect statistical outliers.
    
    Args:
        method: 'iqr' or 'zscore'
        threshold: IQR multiplier (1.5) or z-score cutoff (3.0)
    """
```

**IQR Method:**
```
Q1, Q3 = 25th, 75th percentiles
IQR = Q3 - Q1
Lower Bound = Q1 - 1.5 * IQR
Upper Bound = Q3 + 1.5 * IQR
Outliers = values < Lower or > Upper
```

**Z-Score Method:**
```
Z = |value - mean| / std_dev
Outliers = |Z| > threshold
```

**Example:**
```python
result = check_outliers("data/orders.csv", "amount", method="iqr", threshold=1.5)
# Output: 3 rows with amount = 999999.99
```

---

#### check_invalid_values()

**Purpose:** Find rows with values outside the allowed set. Ignores actual nulls.

```python
def check_invalid_values(csv_path: str, column: str, 
                         allowed_values: List[str]) -> Dict[str, Any]:
    """Find rows with values outside the allowed set."""
```

**Logic:**
- Skip actual null values
- Convert all values to strings
- Check membership in allowed_set
- Collect row indices of invalid values

**Important:** This tool depends on the **agent providing correct allowed_values**. The system prompt now explicitly guides the agent:

```
IMPORTANT SCHEMA CONSTRAINTS:
- status column: Valid values are 'pending', 'shipped', 'delivered', 'cancelled'
```

**Example:**
```python
result = check_invalid_values(
    "data/orders.csv",
    "status",
    ["pending", "shipped", "delivered", "cancelled"]
)
# Output: 4 rows with status values outside allowed set
```

---

#### check_duplicates()

**Purpose:** Find exact duplicate rows. Flags only duplicates after the first occurrence.

```python
def check_duplicates(csv_path: str, subset_columns: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Find duplicate rows. Flags only rows after the first occurrence.
    
    Args:
        subset_columns: If provided, check only these columns for duplicates
    """
```

**Logic:**
- Use pandas `df.duplicated(keep='first')`
- `keep='first'` marks all occurrences after the first
- Returns sorted row indices

**Why keep='first':**
- **Assumption:** First occurrence is "original"
- **Result:** Only flags the "copies" or "appended duplicates"
- **Match:** Aligns with ground truth expectations

**Example:**
```python
result = check_duplicates("data/orders.csv")
# Rows 200-203 are exact copies of rows 30, 75, 120, 180
# Output: only [200, 201, 202, 203] flagged
```

---

#### Tool Registration

All tools are registered in a schema list for Claude's API:

```python
TOOL_SCHEMAS = [
    {
        "name": "check_nulls",
        "description": "Find rows with null/missing values in a specified column.",
        "input_schema": {
            "type": "object",
            "properties": {
                "csv_path": {"type": "string", ...},
                "column": {"type": "string", ...}
            },
            "required": ["csv_path", "column"]
        }
    },
    # ... other tools
]

TOOL_FUNCTIONS = {
    "check_nulls": check_nulls,
    "check_duplicates": check_duplicates,
    # ... other functions
}

def run_tool(name: str, tool_input: Dict) -> Dict:
    """Dispatch tool by name with error handling."""
```

**Running Tests:**
```bash
python tools/dq_tools.py
# Runs 5 checks on test data and verifies against known issues
```

---

### 3. agent.py

**Purpose:** Implements the autonomous agent loop that calls Claude's API and manages tool-use interactions.

**Key Components:**

#### System Prompt

The system prompt is the agent's instructions. It includes:

```python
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
```

**Key Points:**
- ✓ Tells agent which tools are available
- ✓ Provides data schema preview
- ✓ Gives decision-making guidance
- ✓ **Explicitly specifies valid status values** (prevents agent from guessing)
- ✓ Defines expected JSON output format

#### extract_json_from_text()

Helper function to extract JSON from Claude's responses (handles markdown code blocks):

```python
def extract_json_from_text(text: str) -> dict | None:
    """Extract JSON from text, handling markdown code blocks."""
    # Try markdown code blocks first (```json ... ```)
    # Fall back to direct JSON parsing ({...})
    # Return None if parsing fails
```

**Why Needed:** Claude sometimes wraps JSON in markdown syntax.

#### run_agent_loop()

Main agent execution loop:

```python
def run_agent_loop(csv_path: str, max_turns: int = 12) -> dict:
    """
    Run the agent tool-use loop.
    
    Returns:
        final_report: Dict with issues_found and checks_not_needed
    """
```

**Flow:**

```python
# 1. Initialize
messages = []
schema_preview = get_data_schema_preview(csv_path)
client = anthropic.Anthropic(api_key=api_key)

# 2. Send initial message
messages.append({
    "role": "user",
    "content": "Please analyze the data quality of this CSV file..."
})

# 3. Loop (up to 12 turns)
while turn < max_turns:
    # 3a. Call Claude
    response = client.messages.create(
        model=MODEL,
        max_tokens=4096,
        system=system_prompt,
        tools=TOOL_SCHEMAS,
        messages=messages
    )
    
    # 3b. Process response
    for block in response.content:
        if block.type == "text":
            # Check if this is the final JSON report
            extracted = extract_json_from_text(block.text)
            if extracted:
                final_report = extracted
        
        elif block.type == "tool_use":
            # Execute tool
            tool_result = run_tool(block.name, block.input)
    
    # 3c. Add results back to conversation
    if has_tool_use:
        messages.append({"role": "assistant", "content": response.content})
        messages.append({"role": "user", "content": tool_results})
    else:
        # No tool use = agent is done
        break

# 4. Save results
with open("agent_run_log.json", "w") as f:
    json.dump(transcript_data, f, indent=2)

return final_report
```

**Inputs:**
- `csv_path` - Path to CSV file to analyze
- `max_turns` - Maximum loop iterations (default: 12)

**Outputs:**
- `agent_run_log.json` - Full transcript with all turns
- Returns `final_report` dict

**Running:**
```bash
export ANTHROPIC_API_KEY=sk-your-key
python agent.py
```

**Output:**
```
======================================================================
Starting Data Quality Analysis Agent
Model: claude-haiku-4-5-20251001
CSV: data/orders.csv
======================================================================

USER: Please analyze the data quality of this CSV file...

--- Turn 1 ---
AGENT: I'll analyze the data quality...
TOOL CALL: check_nulls
  Input: {"csv_path": "data/orders.csv", "column": "customer_id"}
  Result: {"check": "nulls", "count": 6, "row_indices": [10, 11, 12, 13, 14, 15]}

[... more turns ...]

FINAL REPORT:
{
  "issues_found": [
    {"issue_type": "nulls", "column": "customer_id", ...},
    ...
  ],
  "checks_not_needed": []
}

Transcript saved to: agent_run_log.json
```

---

### 4. evaluate.py

**Purpose:** Compares agent results against ground truth and calculates precision, recall, and F1 scores.

**Key Components:**

#### extract_agent_issues()

Extracts detected issues from agent_run_log.json:

```python
def extract_agent_issues(agent_log_path: str) -> Dict[str, Set[int]]:
    """Extract issues from agent_run_log.json keyed by issue_type."""
    
    agent_data = load_json(agent_log_path)
    final_report = agent_data.get("final_report", {})
    issues_found = final_report.get("issues_found", [])
    
    agent_issues = defaultdict(set)
    for issue in issues_found:
        issue_type = issue.get("issue_type")
        row_indices = issue.get("row_indices", [])
        if issue_type:
            agent_issues[issue_type].update(row_indices)
    
    # Fallback: Extract from transcript if final report is empty
    if not agent_issues:
        transcript = agent_data.get("transcript", [])
        agent_issues = extract_issues_from_transcript(transcript)
    
    return agent_issues
```

**Features:**
- Reads agent_run_log.json
- Extracts issues_found array
- Converts to dict keyed by issue_type
- Has fallback to extract from transcript if needed

#### extract_ground_truth_issues()

Extracts expected issues from ground_truth.json:

```python
def extract_ground_truth_issues(ground_truth_path: str) -> Dict[str, Set[int]]:
    """Extract issues from ground_truth.json keyed by issue_type."""
    
    ground_truth = load_json(ground_truth_path)
    
    gt_issues = defaultdict(set)
    for item in ground_truth:
        issue_type = item.get("issue_type")
        rows = item.get("rows", [])
        if issue_type:
            gt_issues[issue_type].update(rows)
    
    return gt_issues
```

#### calculate_metrics()

Computes precision, recall, and F1 for a single issue type:

```python
def calculate_metrics(predicted: Set[int], ground_truth: Set[int]) -> Tuple[float, float, float]:
    """Calculate precision, recall, and F1 score."""
    
    tp = len(predicted & ground_truth)      # True Positives
    fp = len(predicted - ground_truth)      # False Positives
    fn = len(ground_truth - predicted)      # False Negatives
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return precision, recall, f1
```

**Formulas:**
```
Precision = TP / (TP + FP)     "Of what I found, how much was correct?"
Recall = TP / (TP + FN)        "Of what existed, how much did I find?"
F1 = 2·(P·R) / (P+R)           "Harmonic mean of precision and recall"
```

#### evaluate()

Main evaluation function:

```python
def evaluate():
    """Run evaluation and output results."""
    
    # Load data
    agent_issues = extract_agent_issues("agent_run_log.json")
    gt_issues = extract_ground_truth_issues("data/ground_truth.json")
    
    # Calculate per-issue metrics
    results = []
    for issue_type in sorted(all_issue_types):
        predicted = agent_issues.get(issue_type, set())
        ground_truth = gt_issues.get(issue_type, set())
        
        precision, recall, f1 = calculate_metrics(predicted, ground_truth)
        
        results.append({
            "issue_type": issue_type,
            "predicted_rows": len(predicted),
            "ground_truth_rows": len(ground_truth),
            "true_positives": len(predicted & ground_truth),
            "false_positives": len(predicted - ground_truth),
            "false_negatives": len(ground_truth - predicted),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4)
        })
    
    # Calculate overall metrics
    all_predicted = set()
    all_gt = set()
    for issue_type in all_issue_types:
        all_predicted.update(agent_issues.get(issue_type, set()))
        all_gt.update(gt_issues.get(issue_type, set()))
    
    overall_precision, overall_recall, overall_f1 = calculate_metrics(all_predicted, all_gt)
    
    # Save and print results
    eval_results = {
        "per_issue_type": results,
        "overall": {...}
    }
    
    with open("eval_results.json", "w") as f:
        json.dump(eval_results, f, indent=2)
    
    print_summary_table(results, overall)
```

**Inputs:**
- Reads `agent_run_log.json` (agent output)
- Reads `data/ground_truth.json` (expected output)

**Outputs:**
- `eval_results.json` - Detailed metrics
- Prints formatted summary table to console

**Running:**
```bash
python evaluate.py
```

**Output:**
```
====================================================================================================
DATA QUALITY EVALUATION RESULTS
====================================================================================================

Issue Type           Pred     GT       TP     FP     FN     Precision    Recall       F1
----------------------------------------------------------------------------------------------------
duplicates           4        4        4      0      0      1.0          1.0          1.0
invalid_values       4        4        4      0      0      1.0          1.0          1.0
nulls                6        6        6      0      0      1.0          1.0          1.0
outliers             3        3        3      0      0      1.0          1.0          1.0
type_drift           5        5        5      0      0      1.0          1.0          1.0
----------------------------------------------------------------------------------------------------
OVERALL              22       22       22     0      0      1.0          1.0          1.0
====================================================================================================

Results saved to: eval_results.json
```

---

## How to Run End-to-End

### Quick Start (5 minutes)

**Assuming API key is already set:**

```bash
# 1. Regenerate test data (optional - comes pre-generated)
python data/generate_test_data.py

# 2. Run agent (analyzes the CSV)
python agent.py

# 3. Evaluate results (compares to ground truth)
python evaluate.py
```

### Detailed Steps

#### Step 1: Setup (One-time)

```bash
# Install dependencies
pip install pandas numpy anthropic

# Set API key
export ANTHROPIC_API_KEY=sk-your-api-key-here
```

#### Step 2: Generate Test Data

```bash
python data/generate_test_data.py
```

**Output:**
```
Generated dataset with 204 rows
Ground truth issues tracked:
  - nulls: 6 rows affected
  - type_drift: 5 rows affected
  - outliers: 3 rows affected
  - invalid_values: 4 rows affected
  - duplicates: 4 rows affected
```

**Produces:**
- `data/orders.csv` - 204-row CSV with 5 known issues
- `data/ground_truth.json` - Ground truth definitions

#### Step 3: Run Agent

```bash
python agent.py
```

**What Happens:**
1. Reads `data/orders.csv`
2. Generates schema preview
3. Sends to Claude with system prompt
4. Claude runs tool-use loop (up to 12 turns)
5. Claude calls data quality check tools
6. Collects results into final JSON report
7. Saves transcript to `agent_run_log.json`

**Console Output:**
```
======================================================================
Starting Data Quality Analysis Agent
Model: claude-haiku-4-5-20251001
CSV: data/orders.csv
======================================================================

USER: Please analyze the data quality of this CSV file...

--- Turn 1 ---
AGENT: I'll analyze the data quality systematically...

TOOL CALL: check_nulls
  Input: {"csv_path": "data/orders.csv", "column": "customer_id"}
  Result: {"check": "nulls", "count": 6, "row_indices": [10, 11, 12, 13, 14, 15]}

[... turns 2-3 with more tools ...]

FINAL REPORT:
{
  "issues_found": [
    {
      "issue_type": "nulls",
      "column": "customer_id",
      "row_count": 6,
      "row_indices": [10, 11, 12, 13, 14, 15],
      "evidence": "Missing customer_id values..."
    },
    {
      "issue_type": "type_drift",
      "column": "amount",
      "row_count": 5,
      "row_indices": [50, 51, 52, 53, 54],
      "evidence": "Non-numeric values in amount column..."
    },
    ...
  ]
}

Analysis Complete
Transcript saved to: agent_run_log.json
```

**Produces:**
- `agent_run_log.json` - Full execution transcript + final report

#### Step 4: Evaluate Results

```bash
python evaluate.py
```

**What Happens:**
1. Loads agent results from `agent_run_log.json`
2. Loads ground truth from `data/ground_truth.json`
3. Compares detected rows vs. expected rows for each issue type
4. Calculates precision, recall, F1 per issue type
5. Calculates overall metrics
6. Saves detailed results to `eval_results.json`
7. Prints summary table

**Console Output:**
```
====================================================================================================
DATA QUALITY EVALUATION RESULTS
====================================================================================================

Issue Type           Pred     GT       TP     FP     FN     Precision    Recall       F1
----------------------------------------------------------------------------------------------------
duplicates           4        4        4      0      0      1.0          1.0          1.0
invalid_values       4        4        4      0      0      1.0          1.0          1.0
nulls                6        6        6      0      0      1.0          1.0          1.0
outliers             3        3        3      0      0      1.0          1.0          1.0
type_drift           5        5        5      0      0      1.0          1.0          1.0
----------------------------------------------------------------------------------------------------
OVERALL              22       22       22     0      0      1.0          1.0          1.0
====================================================================================================

Results saved to: eval_results.json
```

**Produces:**
- `eval_results.json` - Detailed metrics in JSON format

#### Step 5: Inspect Results

View detailed evaluation:
```bash
cat eval_results.json | python -m json.tool
```

View agent execution log:
```bash
cat agent_run_log.json | python -m json.tool | head -100
```

---

## Results Interpretation

### Metrics Explained

#### True Positives (TP)
**Rows that agent found AND should have found**

Example:
- Ground truth: nulls at rows [10, 11, 12, 13, 14, 15]
- Agent found: [10, 11, 12, 13, 14, 15]
- TP = 6 ✓

#### False Positives (FP)
**Rows that agent found but shouldn't have (false alarms)**

Example:
- Ground truth: duplicates at [200, 201, 202, 203]
- Agent found: [200, 201, 202, 203, 204]
- FP = 1 (row 204 is a false alarm)

#### False Negatives (FN)
**Rows that agent missed (incomplete detection)**

Example:
- Ground truth: invalid_values at [150, 151, 152, 153]
- Agent found: [150, 151, 152]
- FN = 1 (missed row 153)

#### Precision
**"Of what I found, how much was correct?"**

```
Precision = TP / (TP + FP)
Range: 0.0 to 1.0 (1.0 = no false alarms)

Example:
- Agent found 5 nulls
- 4 were correct, 1 was wrong
- Precision = 4 / (4 + 1) = 0.8
```

**Interpretation:**
- High precision: Few false alarms
- Low precision: Many false alarms
- Use when: False positives are costly (e.g., flagging good data as bad)

#### Recall
**"Of what existed, how much did I find?"**

```
Recall = TP / (TP + FN)
Range: 0.0 to 1.0 (1.0 = caught everything)

Example:
- 6 nulls existed in the data
- Agent found 5
- Recall = 5 / (5 + 1) = 0.833
```

**Interpretation:**
- High recall: Caught most issues
- Low recall: Missed many issues
- Use when: False negatives are costly (e.g., missing data quality problems)

#### F1 Score
**Harmonic mean of precision and recall**

```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
Range: 0.0 to 1.0 (1.0 = perfect)

Example:
- Precision = 0.8, Recall = 0.833
- F1 = 2 × (0.8 × 0.833) / (0.8 + 0.833) = 0.816
```

**Interpretation:**
- Balances precision and recall
- Use when: You care about both false positives AND false negatives
- Useful summary metric

### Example Results & Interpretation

**Scenario 1: Perfect Detection**
```
duplicates:
  Pred=4, GT=4, TP=4, FP=0, FN=0
  Precision=1.0, Recall=1.0, F1=1.0 ✓
  
Interpretation: Agent found all 4 duplicates with zero false alarms.
```

**Scenario 2: Over-Detection (False Positives)**
```
invalid_values:
  Pred=56, GT=4, TP=4, FP=52, FN=0
  Precision=0.071, Recall=1.0, F1=0.133
  
Interpretation: Agent found all 4 correct issues but also flagged 52 false 
alarms. High recall (found everything) but very low precision (mostly wrong).
Likely cause: Wrong allowed_values passed to tool.
```

**Scenario 3: Under-Detection (False Negatives)**
```
nulls:
  Pred=4, GT=6, TP=4, FP=0, FN=2
  Precision=1.0, Recall=0.667, F1=0.8
  
Interpretation: Agent correctly flagged 4 nulls but missed 2. Zero false 
alarms (high precision) but incomplete detection (lower recall).
Likely cause: Tool didn't check the right column or agent didn't call the tool.
```

### eval_results.json Structure

```json
{
  "per_issue_type": [
    {
      "issue_type": "nulls",
      "predicted_rows": 6,
      "ground_truth_rows": 6,
      "true_positives": 6,
      "false_positives": 0,
      "false_negatives": 0,
      "precision": 1.0,
      "recall": 1.0,
      "f1": 1.0
    },
    // ... other issue types
  ],
  "overall": {
    "total_predicted_rows": 22,
    "total_ground_truth_rows": 22,
    "true_positives": 22,
    "false_positives": 0,
    "false_negatives": 0,
    "precision": 1.0,
    "recall": 1.0,
    "f1": 1.0
  }
}
```

---

## Lessons Learned

### What Worked ✓

#### 1. Tool-Use Architecture
**Why it worked:**
- Clear separation between agent reasoning and deterministic tools
- Tools are stateless and reproducible
- Easy to test tools independently
- Agent doesn't hallucinate results—tools return ground truth

**Takeaway:**
- Build agents with deterministic tools for reliability
- Tools should be simple functions with clear input/output contracts

#### 2. Explicit System Prompt Guidance
**Problem:** Agent initially guessed wrong allowed_values for status column
```
Agent used: ["pending", "cancelled", "completed"]  ← Wrong
Ground truth: ["pending", "shipped", "delivered", "cancelled"]  ← Right
Result: Found 111 invalid values instead of 4 (7% precision)
```

**Solution:** Made system prompt explicit:
```
IMPORTANT SCHEMA CONSTRAINTS:
- status column: Valid values are 'pending', 'shipped', 'delivered', 'cancelled'
When checking for invalid_values on the status column, use EXACTLY these allowed values.
```

**Result:** Agent now uses correct values, finds exactly 4 issues (100% precision)

**Takeaway:**
- Don't rely on agents to infer schema constraints
- Make parameter choices explicit in the system prompt
- The more specific your guidance, the better the results

#### 3. Structured Output & JSON Extraction
**Challenge:** Claude sometimes wraps JSON in markdown code blocks
```
Agent output:
```json
{
  "issues_found": [...]
}
```

**Solution:** Built `extract_json_from_text()` to handle:
- Markdown code blocks (```json ... ```)
- Raw JSON ({...})
- Graceful fallback to null if parsing fails

**Result:** Reliable JSON extraction regardless of Claude's formatting

**Takeaway:**
- Expect LLM output formatting variations
- Build robust parsing for structured outputs
- Provide fallback mechanisms

#### 4. Evaluation Framework
**Why it matters:**
- Objective metrics (precision/recall/F1) measure agent performance
- Ground truth enables automated testing
- Comparison reveals exactly where agent succeeds/fails

**Example finding:**
- Agent nailed nulls, type_drift, outliers (100% F1)
- Agent struggled with invalid_values (7% precision before fix)
- Root cause: Wrong parameter, not tool or agent reasoning

**Takeaway:**
- Build evaluation into your system from day 1
- Use ground truth to identify specific failure modes
- Metrics guide debugging

---

### What Didn't Work ✗ (and Fixes)

#### 1. keep=False in check_duplicates
**Problem:**
```python
# Original code
duplicate_mask = df.duplicated(keep=False)
# Marked ALL rows in duplicate groups: [30, 75, 120, 180, 200, 201, 202, 203]
```

**Why it failed:**
- Ground truth expected only [200, 201, 202, 203] (the copies)
- Tool was flagging originals too (arguably more complete but didn't match expectations)

**Fix:**
```python
# Updated code
duplicate_mask = df.duplicated(keep='first')
# Only marks rows after first: [200, 201, 202, 203]
```

**Takeaway:**
- pandas.duplicated() has subtle behavior differences
- `keep='first'` → Flag subsequent duplicates (matches "appended copies" use case)
- `keep=False` → Flag all duplicates (matches "find all problematic rows" use case)
- Choose based on your domain assumptions

#### 2. Agent Guessing Parameters
**Problem:**
```python
# Agent called:
check_invalid_values(
    "data/orders.csv",
    "status",
    ["pending", "cancelled", "completed"]  # ← Wrong guess
)
```

**Why it happened:**
- No explicit guidance in system prompt
- Agent inferred from seeing "cancelled" and "pending" in sample data
- Invented "completed" as logical fourth value

**Fix:**
- Made system prompt explicit (see "Explicit System Prompt Guidance" above)

**Takeaway:**
- LLMs are good at reasoning but bad at guessing specific schemas
- Provide enumerations explicitly
- If something must be exactly right, specify it

#### 3. Initial Tool Test Mismatch
**Problem:** check_invalid_values was marked as "correct" but agent still found 111 rows

**Root cause:** Tool was correct, but agent was passing wrong parameters

**Lesson:** Tool correctness ≠ agent correctness
- Tools can be perfect but agent behavior still wrong
- Need end-to-end testing with ground truth

---

### Fixes Applied

| Issue | Root Cause | Fix | Result |
|-------|-----------|-----|--------|
| invalid_values precision 7% → 100% | Agent guessed wrong allowed_values | Made system prompt explicit | Agent now uses correct values |
| duplicates precision 50% → 100% | Tool used keep=False | Changed to keep='first' | Tool now matches expectations |
| JSON parsing failures | Claude wrapped JSON in markdown | Built robust extraction function | Handles all output formats |
| Silent parameter errors | No visibility into why agent made choices | Added detailed transcript logging | Can see exact tool inputs/outputs |

---

## Next Steps - Week 2

### Objective
Move from basic tool-use agent to production-ready system with MCP server and Agent SDK.

### Planned Architecture (Week 2)

```
                    Week 1                          Week 2
                    
    Standalone Python                   MCP Server + Agent SDK
    
    ┌──────────────────┐              ┌──────────────────────┐
    │ agent.py         │              │ dq_agent_server.py   │
    │ (Direct Claude   │              │ (MCP Implementation) │
    │  calls)          │              └──────────────────────┘
    └──────────────────┘                      │
                                              ▼
    ┌──────────────────┐              ┌──────────────────────┐
    │ dq_tools.py      │              │ Agent SDK            │
    │ (5 tools)        │              │ (claude-python-sdk)  │
    └──────────────────┘              └──────────────────────┘
                                              │
                                              ▼
                                      ┌──────────────────────┐
                                      │ MCP Protocol Handler │
                                      │ (Standardized I/O)   │
                                      └──────────────────────┘
```

### Phase 1: MCP Server Implementation

**What is MCP?** Model Context Protocol
- Standardized way for AI models to call tools
- Benefits: Works with any Claude-compatible client
- Standard input/output formats
- Better error handling and validation

**Deliverables:**

1. **dq_agent_server.py** - MCP server that wraps dq_tools.py
   ```python
   from mcp.server import Server
   from mcp.types import Tool
   
   server = Server("dq-agent")
   
   @server.call_tool()
   def handle_check_nulls(csv_path: str, column: str):
       """MCP wrapper for check_nulls tool"""
       return check_nulls(csv_path, column)
   
   # ... other tools
   
   if __name__ == "__main__":
       server.run()
   ```

2. **MCP Tool Schemas** - Properly formatted tool definitions
   ```python
   tools = [
       {
           "name": "check_nulls",
           "description": "Find rows with missing values",
           "inputSchema": {
               "type": "object",
               "properties": {...},
               "required": [...]
           }
       },
       # ... other tools
   ]
   ```

3. **Error Handling** - MCP-standard error responses
   ```python
   try:
       result = check_nulls(csv_path, column)
       return {"success": True, "data": result}
   except Exception as e:
       return {"success": False, "error": str(e)}
   ```

### Phase 2: Agent SDK Integration

**What is Agent SDK?**
- Official Anthropic library for building agents
- Higher-level abstractions than raw Messages API
- Built-in tool iteration, error handling, logging
- Easier to build complex agent workflows

**Deliverables:**

1. **sdk_agent.py** - Reimplement agent using SDK
   ```python
   from anthropic.agent import Agent
   from tools.dq_tools import TOOL_SCHEMAS
   
   agent = Agent(
       model="claude-opus-5",
       tools=TOOL_SCHEMAS,
       instructions=system_prompt
   )
   
   result = agent.run(
       "Analyze data/orders.csv for quality issues"
   )
   ```

2. **Structured Response Handling**
   ```python
   # SDK provides structured access to:
   # - Tool calls with validation
   # - Streaming responses
   # - Error recovery
   # - Token counting
   ```

3. **Enhanced Logging**
   ```python
   # SDK enables:
   # - Automatic transcript generation
   # - Tool execution tracing
   # - Performance metrics
   # - Cost tracking
   ```

### Phase 3: Multi-Agent Patterns

**Goal:** Extend to handle more complex scenarios

**Potential Patterns:**

1. **Specialized Agents**
   ```
   ┌─────────────────┐
   │ Orchestrator    │ ← Makes decisions
   └────────┬────────┘
            │
     ┌──────┼──────┐
     │      │      │
   ┌─▼─┐  ┌─▼─┐  ┌─▼─┐
   │NQ1│  │NQ2│  │Ov │
   │Ans│  │Ans│  │er │
   └───┘  └───┘  └───┘
   ```
   - Quality Agent: Runs checks
   - Summary Agent: Synthesizes findings
   - Report Agent: Formats output

2. **Chain-of-Thought Checks**
   ```
   Agent 1: "What type of data is this?"
   ↓ (tells Agent 2)
   Agent 2: "Which checks are most relevant?"
   ↓ (tells Agent 3)
   Agent 3: "Run the relevant checks"
   ↓ (tells Agent 4)
   Agent 4: "Synthesize findings into report"
   ```

3. **Error Recovery**
   ```python
   try:
       result = quality_agent.analyze(csv)
   except ToolError:
       # Route to error_recovery_agent
       result = recovery_agent.handle_error(...)
   ```

### Phase 4: Evaluation & Benchmarking

**Build evaluation suite:**

1. **Multi-Dataset Testing**
   - Test on 10+ datasets of varying quality
   - Track performance across dataset types
   - Identify which issue types are hardest

2. **Performance Metrics**
   - Precision/recall/F1 per issue type
   - Latency per dataset size
   - Token usage and cost
   - Tool call patterns

3. **Regression Testing**
   - Automated test suite with CI/CD
   - Ensure fixes don't break other checks
   - Version tracking for agent performance

### Week 2 Milestones

```
Monday:    MCP Server Implementation
           ├─ dq_agent_server.py (MCP wrapper)
           ├─ Tool schema standardization
           └─ Test with MCP client

Wednesday: Agent SDK Migration
           ├─ sdk_agent.py (SDK version)
           ├─ Verify outputs match current agent
           └─ Compare performance

Friday:    Documentation & Planning
           ├─ MCP server docs
           ├─ SDK integration guide
           └─ Plan multi-agent patterns for Week 3
```

### Technical Decisions for Week 2

**Question 1: MCP or SDK First?**
- **Recommendation:** SDK first
- **Why:** Fewer moving parts, uses existing tools, easier testing
- **Then:** Wrap SDK agent in MCP server for external clients

**Question 2: Backward Compatibility?**
- **Recommendation:** Keep current agent.py as "v1"
- **Why:** Easy comparison between versions
- **Action:** New SDK agent is "v2" alongside current

**Question 3: Shared Tool Functions?**
- **Recommendation:** Yes
- **Why:** Tools (check_nulls, check_duplicates, etc.) are already good
- **Action:** Import dq_tools.py in both v1 and v2

### Success Criteria for Week 2

✓ MCP server launches without errors
✓ SDK agent produces identical results to current agent
✓ End-to-end evaluation still passes
✓ Documentation covers both v1 and v2
✓ Performance metrics show no regressions

---

## Summary

This Data Quality Agent demonstrates:

1. **Practical Claude Tool-Use** - Real autonomous agent making decisions
2. **Evaluation Framework** - Objective measurement of agent performance
3. **Iterative Improvement** - Fixed specific issues (invalid_values, duplicates) based on data
4. **Production Patterns** - Structured logging, error handling, reproducible results

**Current Status:**
- ✓ Core agent working
- ✓ 5 data quality tools implemented
- ✓ Evaluation framework measuring precision/recall/F1
- ✓ System prompt optimized with explicit constraints
- ✓ Test data and ground truth ready

**Ready for:**
- Week 2 MCP server and Agent SDK integration
- Multi-agent patterns and complex workflows
- Benchmarking across diverse datasets
- Production deployment with monitoring

---

## References & Resources

### Anthropic Documentation
- [Claude API Reference](https://docs.anthropic.com/claude/reference)
- [Tool Use Guide](https://docs.anthropic.com/en/docs/build-a-bot)
- [Messages API Docs](https://docs.anthropic.com/en/api/messages)

### Pandas Documentation
- [Pandas duplicated()](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.duplicated.html)
- [Pandas quantile()](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.quantile.html)
- [Pandas to_numeric()](https://pandas.pydata.org/docs/reference/api/pandas.to_numeric.html)

### Data Quality Concepts
- **Precision/Recall:** See "Results Interpretation" section above
- **IQR Method:** https://en.wikipedia.org/wiki/Interquartile_range
- **Z-Score Method:** https://en.wikipedia.org/wiki/Standard_score

### Project Files
- `agent.py` - Main agent loop (276 lines)
- `dq_tools.py` - 5 data quality functions (364 lines)
- `evaluate.py` - Evaluation framework (168 lines)
- `data/generate_test_data.py` - Test data generator (101 lines)

**Total Project Code:** ~910 lines of Python
