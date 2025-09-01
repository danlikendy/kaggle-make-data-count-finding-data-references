# Complete pipeline runner for Make Data Count competition.
# Loads data and runs the complete analysis pipeline.

import pandas as pd
from pathlib import Path
from data_loader import DataLoader
from simple_pipeline import SimpleMDCPipeline
import time

def run_full_pipeline():

    print("Starting Make Data Count Pipeline")
    print("=" * 50)

    print("Initializing data loader...")
    loader = DataLoader()

    print("Initializing pipeline...")
    pipeline = SimpleMDCPipeline()

    print("\nData Statistics:")
    stats = loader.get_data_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")

    print("\nProcessing Training Data...")
    print("-" * 30)

    start_time = time.time()
    train_df = loader.load_training_data(max_files=50)

    if len(train_df) > 0:
        print(f"Loaded {len(train_df)} training articles")
        print(f"Total text length: {train_df['text'].str.len().sum():,} characters")

        print("\nRunning pipeline on training data...")
        train_results = pipeline.run_pipeline(train_df)

        print(f"Pipeline completed on training data!")
        print(f"Found {len(train_results)} dataset mentions")

        if len(train_results) > 0:
            print("\nSample Results:")
            print(train_results.head(10))

            train_results.to_csv('training_results.csv', index=False)
            print(f"Training results saved to 'training_results.csv'")

        training_time = time.time() - start_time
        print(f"Training data processing time: {training_time:.2f} seconds")

    print("\nProcessing Test Data...")
    print("-" * 30)

    start_time = time.time()
    test_df = loader.load_test_data(max_files=None)  # Process all test files

    if len(test_df) > 0:
        print(f"Loaded {len(test_df)} test articles")
        print(f"Total text length: {test_df['text'].str.len().sum():,} characters")

        print("\nRunning pipeline on test data...")
        test_results = pipeline.run_pipeline(test_df)

        print(f"Pipeline completed on test data!")
        print(f"Found {len(test_results)} dataset mentions")

        if len(test_results) > 0:
            print("\nSample Results:")
            print(test_results.head(10))
            test_results.to_csv('submission.csv', index=False)
            print(f"Submission file saved to 'submission.csv'")
        else:
            empty = pd.DataFrame(columns=['row_id', 'article_id', 'dataset_id', 'type'])
            empty.to_csv('submission.csv', index=False)
            print("No mentions found. Wrote empty 'submission.csv' with header only")

        test_time = time.time() - start_time
        print(f"Test data processing time: {test_time:.2f} seconds")

    print("\nPipeline Summary")
    print("=" * 50)
    print(f"Training articles processed: {len(train_df) if 'train_df' in locals() else 0}")
    print(f"Test articles processed: {len(test_df) if 'test_df' in locals() else 0}")
    print(f"Total dataset mentions found: {(len(train_results) if 'train_results' in locals() else 0) + (len(test_results) if 'test_results' in locals() else 0)}")

    if 'train_results' in locals() and len(train_results) > 0:
        print(f"\nTraining Results Distribution:")
        print(train_results['type'].value_counts())

    if 'test_results' in locals() and len(test_results) > 0:
        print(f"\nTest Results Distribution:")
        print(test_results['type'].value_counts())

    print("\nPipeline completed successfully!")

def run_test_pipeline():

    print("Running Test Pipeline (Small Sample)")
    print("=" * 40)

    loader = DataLoader()
    pipeline = SimpleMDCPipeline()

    print("Loading small sample of training data...")
    train_df = loader.load_training_data(max_files=5)

    if len(train_df) > 0:
        print(f"Loaded {len(train_df)} articles")

        print("Running pipeline...")
        results = pipeline.run_pipeline(train_df)

        print(f"Pipeline completed!")
        print(f"Found {len(results)} dataset mentions")

        if len(results) > 0:
            print("\nResults:")
            print(results)

            results.to_csv('test_results.csv', index=False)
            print(f"Test results saved to 'test_results.csv'")
        else:
            print("No dataset mentions found in test sample")

    print("\nTest pipeline completed!")

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "test":
        run_test_pipeline()
    else:
        run_full_pipeline()