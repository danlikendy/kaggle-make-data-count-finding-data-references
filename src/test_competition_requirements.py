import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import re
from pathlib import Path
from data_loader import DataLoader
from simple_pipeline import SimpleMDCPipeline

def test_submission_format():

    print("Testing submission format requirements...")

    if not Path("submission.csv").exists():
        print("ERROR: submission.csv not found!")
        return False

    try:
        df = pd.read_csv("submission.csv")
        print(f"submission.csv loaded successfully ({len(df)} rows)")
    except Exception as e:
        print(f"ERROR: Cannot read submission.csv: {e}")
        return False

    required_cols = ['row_id', 'article_id', 'dataset_id', 'type']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        print(f"ERROR: Missing required columns: {missing_cols}")
        return False
    print("All required columns present")

    if not df['row_id'].dtype in ['int64', 'int32']:
        print("ERROR: row_id must be integer")
        return False
    print("row_id is integer")

    duplicates = df.duplicated(subset=['article_id', 'dataset_id', 'type']).sum()
    if duplicates > 0:
        print(f"ERROR: Found {duplicates} duplicate triples")
        return False
    print("No duplicate triples found")

    doi_rows = df[df['dataset_id'].str.startswith('https://doi.org/')]
    if len(doi_rows) > 0:
        doi_pattern = r'^https://doi\.org/10\.\d{4,9}/.+'
        invalid_dois = doi_rows[~doi_rows['dataset_id'].str.match(doi_pattern)]
        if len(invalid_dois) > 0:
            print(f"ERROR: Found {len(invalid_dois)} invalid DOI formats")
            return False
        print(f"All {len(doi_rows)} DOIs have correct format")

    valid_types = ['Primary', 'Secondary']
    invalid_types = df[~df['type'].isin(valid_types)]
    if len(invalid_types) > 0:
        print(f"ERROR: Found invalid types: {invalid_types['type'].unique()}")
        return False
    print("All types are valid (Primary/Secondary)")

    expected_row_ids = list(range(len(df)))
    actual_row_ids = df['row_id'].tolist()
    if expected_row_ids != actual_row_ids:
        print("ERROR: row_id sequence is not 0, 1, 2, ...")
        return False
    print("row_id sequence is correct")

    print("\nAll submission format requirements PASSED!")
    return True

def test_pipeline_output():

    print("\nTesting pipeline output quality...")

    loader = DataLoader()
    train_df = loader.load_training_data(max_files=10)

    if len(train_df) == 0:
        print("ERROR: Cannot load training data")
        return False

    pipeline = SimpleMDCPipeline()
    results = pipeline.run_pipeline(train_df)

    if len(results) == 0:
        print("WARNING: No dataset mentions found in sample")
        return False

    print(f"✓ Found {len(results)} dataset mentions in {len(train_df)} articles")

    type_dist = results['type'].value_counts()
    print(f"Type distribution: {dict(type_dist)}")

    if 'Primary' in type_dist and 'Secondary' in type_dist:
        ratio = type_dist['Primary'] / type_dist['Secondary']
        if 0.2 <= ratio <= 5.0:
            print("Primary/Secondary ratio is reasonable")
        else:
            print(f"WARNING: Primary/Secondary ratio is {ratio:.2f}")

    return True

def test_performance():

    print("\nTesting pipeline performance...")

    loader = DataLoader()
    train_df = loader.load_training_data(max_files=50)

    if len(train_df) == 0:
        print("ERROR: Cannot load training data")
        return False

    import time
    start_time = time.time()

    pipeline = SimpleMDCPipeline()
    results = pipeline.run_pipeline(train_df)

    end_time = time.time()
    processing_time = end_time - start_time

    print(f"Processed {len(train_df)} articles in {processing_time:.2f} seconds")
    print(f"Processing rate: {len(train_df)/processing_time:.1f} articles/second")

    if processing_time < 32400:
        print("Processing time well within 9-hour limit")
    else:
        print("ERROR: Processing time exceeds 9-hour limit!")
        return False

    return True

def main():

    print("=" * 60)
    print("COMPETITION REQUIREMENTS COMPLIANCE TEST")
    print("=" * 60)

    tests = [
        ("Submission Format", test_submission_format),
        ("Pipeline Output", test_pipeline_output),
        ("Performance", test_performance)
    ]

    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"ERROR in {test_name}: {e}")
            results.append((test_name, False))

    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)

    passed = 0
    total = len(results)

    for test_name, result in results:
        status = "PASS" if result else "FAIL"
        print(f"{test_name}: {status}")
        if result:
            passed += 1

    print(f"\nOverall: {passed}/{total} tests passed")

    if passed == total:
        print("ALL TESTS PASSED! Pipeline is competition-ready!")
    else:
        print("Some tests failed. Review issues above")

    return passed == total

if __name__ == "__main__":
    main()