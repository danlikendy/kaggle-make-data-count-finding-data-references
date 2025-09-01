import re
import pandas as pd
from typing import List, Tuple, Dict

DOI_REGEX = re.compile(r"\b10\.\d{4,9}/[^\s\"<>]+", re.IGNORECASE)
PRIMARY_TRIG = re.compile(r"\b(we|our|this study)\s+(generated|collected|produced|created|sequenced|deposited|released)|deposited\s+(our|the)\s+data|data\s+are\s+available\s+at\b", re.I)
SECOND_TRIG = re.compile(r"\b(obtained|downloaded|sourced|retrieved)\s+from|previously\s+published|from\s+the\s+(database|repository)\b", re.I)

ACCESSION_PATTERNS = {
    'CHEMBL': re.compile(r"\bCHEMBL\d+\b", re.I),
    'GEO': re.compile(r"\bGSE\d+\b", re.I),
    'SRA_ENA': re.compile(r"\bSRR\d+\b|\bSRX\d+\b|\bSRP\d+\b|\bERR\d+\b|\bERP\d+\b|\bERX\d+\b", re.I),
    'BioProject': re.compile(r"\bPRJ[ABDEN][A-Z0-9]+\b", re.I),
    'dbGaP': re.compile(r"\bphs\d+(?:\.\d+)?\b", re.I),
    'ClinicalTrials': re.compile(r"\bNCT\d+\b", re.I),
    'ArrayExpress': re.compile(r"\bE\-[A-Za-z]{2,}\-\d+\b", re.I),
    'PDB': re.compile(r"\bPDB[:\s]?[A-Za-z0-9]{4}\b", re.I),
    'UniProt': re.compile(r"\b[OPQ][0-9][A-Z0-9]{3}[0-9]\b", re.I),
}

DOI_CANONICAL_PREFIX = "https://doi.org/"


def normalize_doi(raw: str) -> str:
    if not isinstance(raw, str):
        return raw
    x = raw.strip()
    x = re.sub(r'^(https?://(dx\.)?doi\.org/|doi:\s*)', '', x, flags=re.I)
    x = re.sub(r'[.,;:\)\]\}]+$', '', x)
    x = x.replace('\u00ad', '').replace(' ', '')
    if re.match(r'^10\.\d{4,9}/', x):
        return f"{DOI_CANONICAL_PREFIX}{x}"
    return raw


def split_sentences(text: str) -> List[str]:
    t = re.sub(r'\s+', ' ', text)
    t = t.replace('\u00ad', '').replace('-\n', '').replace('\n', ' ')
    return [s.strip() for s in re.split(r'(?<=[\.!\?])\s+(?=[A-Z\(])', t) if s.strip()]


def detect_section(line: str) -> str:
    h = line.lower()
    if re.search(r'\bdata availability|availability of data\b', h):
        return 'DATAAVAIL'
    if re.search(r'\bmaterials? and methods\b|\bmethods\b', h):
        return 'METHODS'
    if re.search(r'\breferences\b', h):
        return 'REFS'
    if re.search(r'\bresults\b', h):
        return 'RESULTS'
    if re.search(r'\bdiscussion\b', h):
        return 'DISCUSSION'
    if re.search(r'\bsupplement|appendix\b', h):
        return 'SUPP'
    return 'OTHER'


def extract_mentions_from_text(article_id: str, text: str) -> List[Dict]:
    rows: List[Dict] = []
    sents = split_sentences(text)
    for i, sent in enumerate(sents):
        prev_s = sents[i-1] if i > 0 else ''
        next_s = sents[i+1] if i+1 < len(sents) else ''
        ctx = f"{prev_s} {sent} {next_s}".strip()
        section = detect_section(sent)

        for m in DOI_REGEX.finditer(ctx):
            doi = normalize_doi(m.group(0))
            rows.append({
                'article_id': article_id,
                'dataset_id': doi,
                'mention_kind': 'DOI',
                'section': section,
                'context': ctx,
                'has_primary_trig': bool(PRIMARY_TRIG.search(ctx)),
                'has_secondary_trig': bool(SECOND_TRIG.search(ctx)),
            })
        for acc_type, pat in ACCESSION_PATTERNS.items():
            for m in pat.finditer(ctx):
                acc = m.group(0)
                if acc_type == 'PDB' and not re.search(r'\bPDB\b', ctx, re.I):
                    continue
                if acc_type == 'UniProt' and not re.search(r'\bUniProt\b', ctx, re.I):
                    continue
                rows.append({
                    'article_id': article_id,
                    'dataset_id': acc,
                    'mention_kind': 'ACC',
                    'section': section,
                    'context': ctx,
                    'has_primary_trig': bool(PRIMARY_TRIG.search(ctx)),
                    'has_secondary_trig': bool(SECOND_TRIG.search(ctx)),
                })
    return rows


def build_mentions_df(articles_df: pd.DataFrame) -> pd.DataFrame:
    all_rows: List[Dict] = []
    for _, r in articles_df.iterrows():
        aid, text = r['article_id'], r['text']
        all_rows.extend(extract_mentions_from_text(aid, text))
    if not all_rows:
        return pd.DataFrame(columns=['article_id', 'dataset_id', 'mention_kind', 'section', 'context', 'has_primary_trig', 'has_secondary_trig'])
    df = pd.DataFrame(all_rows)
    df = df.drop_duplicates(subset=['article_id', 'dataset_id', 'context'])
    return df