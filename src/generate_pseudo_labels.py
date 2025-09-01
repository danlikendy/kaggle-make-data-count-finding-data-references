Generate pseudo labels using the current rule-based pipeline on the TRAIN split.
Outputs: data/train_labels_pseudo.csv with columns: article_id,dataset_id,type

import pandas as pd
from pathlib import Path
from data_loader import DataLoader
from simple_pipeline import SimpleMDCPipeline


def main():
    out_path = Path('data/train_labels_pseudo.csv')
    loader = DataLoader()
    pipeline = SimpleMDCPipeline()

    train_df = loader.load_training_data(max_files=None)
    if len(train_df) == 0:
        print('No training XML files found.')
        return

    print(f'Running rule-based pipeline on {len(train_df)} train articles...')
    results = pipeline.run_pipeline(train_df)
    print(f'Found {len(results)} mentions (unique triples).')

    if len(results) == 0:
        print('No mentions found; writing empty labels file with header.')
        pd.DataFrame(columns=['article_id', 'dataset_id', 'type']).to_csv(out_path, index=False)
        return

    labels = results[['article_id', 'dataset_id', 'type']].drop_duplicates()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels.to_csv(out_path, index=False)
    print(f'Wrote pseudo labels to {out_path}')

if __name__ == '__main__':
    main()