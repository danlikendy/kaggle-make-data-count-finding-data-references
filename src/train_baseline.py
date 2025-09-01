import argparse
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
import joblib

from data_loader import DataLoader
from feature_extractor import build_mentions_df


def load_labels(labels_csv: str) -> pd.DataFrame:
    df = pd.read_csv(labels_csv)
    cols = {c.lower(): c for c in df.columns}
    if 'type' not in cols and 'label' in cols:
        df = df.rename(columns={cols['label']: 'type'})
    return df[['article_id', 'dataset_id', 'type']]


def join_labels(mentions: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    m = mentions.merge(labels, on=['article_id', 'dataset_id'], how='left', suffixes=('', '_gt'))
    m = m.rename(columns={'type': 'label'})
    m = m[~m['label'].isna()].copy()
    return m


def build_vectorizers():
    tfidf_ctx = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        lowercase=True,
        min_df=2
    )
    tfidf_meta = TfidfVectorizer(
        analyzer='word',
        lowercase=True,
        token_pattern=r'[^\s]+'
    )
    return tfidf_ctx, tfidf_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels', required=True, help='Path to labels CSV (article_id,dataset_id,type)')
    ap.add_argument('--max_train_files', type=int, default=200, help='Max train XML files to load')
    ap.add_argument('--model_out', default='assets/baseline_model.joblib', help='Path to save the trained model')
    args = ap.parse_args()

    loader = DataLoader()
    articles = loader.load_training_data(max_files=args.max_train_files)
    mentions = build_mentions_df(articles)

    labels = load_labels(args.labels)
    data = join_labels(mentions, labels)

    if len(data) == 0:
        print('No labeled mentions found after join. Check labels coverage.')
        return

    data['meta'] = data['section'].fillna('') + ' ' + data['mention_kind'].fillna('') \
        + ' ' + data['has_primary_trig'].astype(str) + ' ' + data['has_secondary_trig'].astype(str)

    X_text = data['context'].fillna('')
    X_meta = data['meta'].fillna('')
    y = data['label'].astype(str)

    X_train_txt, X_val_txt, X_train_meta, X_val_meta, y_train, y_val = train_test_split(
        X_text, X_meta, y, test_size=0.2, random_state=42, stratify=y
    )

    tfidf_ctx, tfidf_meta = build_vectorizers()
    X_train_ctx = tfidf_ctx.fit_transform(X_train_txt)
    X_val_ctx = tfidf_ctx.transform(X_val_txt)

    X_train_m = tfidf_meta.fit_transform(X_train_meta)
    X_val_m = tfidf_meta.transform(X_val_meta)

    from scipy.sparse import hstack
    X_train = hstack([X_train_ctx, X_train_m])
    X_val = hstack([X_val_ctx, X_val_m])

    clf = LogisticRegression(max_iter=200, class_weight='balanced', n_jobs=1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_val)
    print('\nValidation report:')
    print(classification_report(y_val, y_pred, digits=4))

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({'clf': clf, 'tfidf_ctx': tfidf_ctx, 'tfidf_meta': tfidf_meta}, args.model_out)
    print(f"Saved model to {args.model_out}")

if __name__ == '__main__':
    main()