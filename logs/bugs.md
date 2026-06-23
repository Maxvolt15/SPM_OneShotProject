# Bugs Log

This file tracks the bugs, compiler errors, and runtime issues encountered during the project, along with their root causes and resolutions.

---

## B-001: `verify.py` KeyError 'date' during first benchmark log run
- **Symptom**: The benchmarking and verification script crashed with a `KeyError: 'date'` at the end of the execution when generating the LaTeX table.
- **Root Cause**: The script was writing `timestamp` to the CSV file, but the table generation function was trying to read a field named `date`.
- **Resolution**: Changed the table generation code to extract the date portion from the `timestamp` field (`date = r['timestamp'].split()[0]`).
- **Status**: **RESOLVED**
