"""Fetch the student performance dataset.

The CSV is already committed to this repository, so this script is only needed
if you want a fresh copy.

    python download_data.py
"""

import os

KAGGLE_PAGE = "https://www.kaggle.com/datasets/lainguyn123/student-performance-factors"
HERE = os.path.dirname(os.path.abspath(__file__))

target = os.path.join(HERE, "StudentPerformanceFactors.csv")
if os.path.exists(target):
    print(f"StudentPerformanceFactors.csv is already here: {target}")
else:
    print("StudentPerformanceFactors.csv is not here yet.")
    print(f"  1. Open {KAGGLE_PAGE}")
    print("  2. Download the CSV (Kaggle login required).")
    print("  3. Save it next to this script as StudentPerformanceFactors.csv")
