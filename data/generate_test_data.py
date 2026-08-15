import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta

# Set seed for reproducibility
np.random.seed(42)

# Generate base dataset with 200 rows
num_rows = 200

# Create base dataframe
data = {
    'order_id': range(1, num_rows + 1),
    'customer_id': np.random.randint(1000, 2000, num_rows),
    'order_date': [datetime(2024, 1, 1) + timedelta(days=int(x)) for x in np.random.uniform(0, 365, num_rows)],
    'amount': np.random.uniform(10, 1000, num_rows).round(2),
    'status': np.random.choice(['pending', 'shipped', 'delivered', 'cancelled'], num_rows),
    'email': [f'customer{i}@example.com' for i in range(num_rows)]
}

df = pd.DataFrame(data)

# Track all issues
ground_truth = []

# Issue 1: Nulls - customer_id missing on rows 10-15 (6 rows)
null_rows = list(range(10, 16))
for row in null_rows:
    df.loc[row, 'customer_id'] = np.nan

ground_truth.append({
    'issue_type': 'nulls',
    'column': 'customer_id',
    'rows': null_rows,
    'description': 'Missing customer_id values'
})

# Issue 2: Type drift - amount has non-numeric string on rows 50-54 (5 rows)
drift_rows = list(range(50, 55))
for row in drift_rows:
    df.loc[row, 'amount'] = 'pending_review'

ground_truth.append({
    'issue_type': 'type_drift',
    'column': 'amount',
    'rows': drift_rows,
    'description': 'Non-numeric values in amount column'
})

# Issue 3: Outliers - absurdly large amount on rows 100-102 (3 rows)
outlier_rows = list(range(100, 103))
for row in outlier_rows:
    df.loc[row, 'amount'] = 999999.99

ground_truth.append({
    'issue_type': 'outliers',
    'column': 'amount',
    'rows': outlier_rows,
    'description': 'Absurdly large amount values'
})

# Issue 4: Invalid values - status outside allowed set on rows 150-153 (4 rows)
invalid_status_rows = list(range(150, 154))
invalid_statuses = ['unknown', 'processing', 'on_hold', 'returned']
for i, row in enumerate(invalid_status_rows):
    df.loc[row, 'status'] = invalid_statuses[i]

ground_truth.append({
    'issue_type': 'invalid_values',
    'column': 'status',
    'rows': invalid_status_rows,
    'description': 'Status values outside allowed set'
})

# Issue 5: Duplicates - exact duplicate rows appended to the end (4 rows)
duplicate_indices = [30, 75, 120, 180]
duplicate_rows = df.iloc[duplicate_indices].copy()
df = pd.concat([df, duplicate_rows], ignore_index=True)

# New row indices for duplicates (appended at the end)
new_row_indices = list(range(num_rows, num_rows + 4))
ground_truth.append({
    'issue_type': 'duplicates',
    'column': 'all',
    'rows': new_row_indices,
    'description': 'Exact duplicate rows'
})

# Save CSV
df.to_csv('data/orders.csv', index=False)

# Save ground truth
with open('data/ground_truth.json', 'w') as f:
    json.dump(ground_truth, f, indent=2)

print(f"Generated dataset with {len(df)} rows")
print("Ground truth issues tracked:")
for issue in ground_truth:
    print(f"  - {issue['issue_type']}: {len(issue['rows'])} rows affected")
