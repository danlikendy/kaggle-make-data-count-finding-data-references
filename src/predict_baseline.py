Predict Primary/Secondary for mentions using a trained baseline model.
Falls back to rule-based classification if model file is missing.

import argparse
import os
import joblib
import pandas as pd
from pathlib import Path

from data_loader import DataLoader
from feature_extractor import build_mentions_df
from simple_pipeline import SimpleMDCPipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='assets/baseline_model.joblib', help='Path to trained model file')
    ap.add_argument('--max_test_files', type=int, default=1000)
    ap.add_argument('--out', default='submission.csv')
    args = ap.parse_args()

    loader = DataLoader()
    articles = loader.load_test_data(max_files=args.max_test_files)

    if len(articles) == 0:
        pd.DataFrame(columns=['row_id', 'article_id', 'dataset_id', 'type']).to_csv(args.out, index=False)
        print(f"No test articles. Wrote empty {args.out}")
        return

    if os.path.exists(args.model):
        print(f"Loading model: {args.model}")
        bundle = joblib.load(args.model)
        clf = bundle['clf']
        tfidf_ctx = bundle['tfidf_ctx']
        tfidf_meta = bundle['tfidf_meta']

        mentions = build_mentions_df(articles)
        if len(mentions) == 0:
            pd.DataFrame(columns=['row_id', 'article_id', 'dataset_id', 'type']).to_csv(args.out, index=False)
            print(f"No mentions found. Wrote empty {args.out}")
            return

        mentions['meta'] = mentions['section'].fillna('') + ' ' + mentions['mention_kind'].fillna('') \
            + ' ' + mentions['has_primary_trig'].astype(str) + ' ' + mentions['has_secondary_trig'].astype(str)

        X_ctx = tfidf_ctx.transform(mentions['context'].fillna(''))
        X_meta = tfidf_meta.transform(mentions['meta'].fillna(''))
        from scipy.sparse import hstack
        X = hstack([X_ctx, X_meta])

        y_pred = clf.predict(X)
        pred_df = pd.DataFrame({
            'article_id': mentions['article_id'],
            'dataset_id': mentions['dataset_id'],
            'type': y_pred.astype(str)
        })
        pred_df = pred_df.drop_duplicates(subset=['article_id', 'dataset_id', 'type'])
        pred_df = pred_df.sort_values(['article_id', 'dataset_id', 'type'])
        pred_df['row_id'] = range(len(pred_df))
        pred_df = pred_df[['row_id', 'article_id', 'dataset_id', 'type']]
        pred_df.to_csv(args.out, index=False)
        print(f"Saved predictions to {args.out}")
        return

    print("Model not found. Falling back to rule-based pipeline.")
    pipeline = SimpleMDCPipeline()
    submission = pipeline.run_pipeline(articles)
    submission.to_csv(args.out, index=False)
    print(f"Saved predictions to {args.out}")

if __name__ == '__main__':
    main()