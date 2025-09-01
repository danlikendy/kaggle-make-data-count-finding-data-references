import os
import re
import json
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional
import warnings
warnings.filterwarnings('ignore')

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from scipy.sparse import hstack
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False

try:
    import PyPDF2
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

class RegexPatterns:

    def __init__(self):
        self.doi_pattern = r'\b10\.\d{4,9}/[^\s"<>]+'
        self.doi_compiled = re.compile(self.doi_pattern, re.IGNORECASE)

        self.accession_patterns = {
            'CHEMBL': r'\bCHEMBL\d+\b',
            'GEO': r'\bGSE\d+\b|\bGDS\d+\b|\bGPL\d+\b|\bGSM\d+\b',
            'SRA_ENA': r'\bSRR\d+\b|\bSRX\d+\b|\bSRP\d+\b|\bSRA\d+\b|\bERR\d+\b|\bERP\d+\b|\bERX\d+\b|\bENA\d+\b',
            'BioProject': r'\bPRJ[ABDEN][A-Z0-9]+\b|\bBioProject[:\s]?[A-Z0-9]+\b',
            'dbGaP': r'\bphs\d+(?:\.\d+)?\b|\bdbGaP[:\s]?[A-Za-z0-9]+\b',
            'ClinicalTrials': r'\bNCT\d+\b|\bClinicalTrials\.gov[:\s]?NCT\d+\b',
            'ArrayExpress': r'\bE\-[A-Za-z]{2,}\-\d+\b|\bArrayExpress[:\s]?E\-[A-Za-z0-9\-]+\b',
            'PDB': r'\bPDB[:\s]?[A-Za-z0-9]{4}\b|\b[0-9][A-Za-z0-9]{3}\b(?=.*protein|.*structure|.*crystal)',
            'UniProt': r'\b[OPQ][0-9][A-Z0-9]{3}[0-9]\b|\bUniProt[:\s]?[A-Z0-9]+\b',
            'GenBank': r'\b[A-Z]{1,2}_?\d{5,}\b|\bGenBank[:\s]?[A-Z0-9]+\b',
            'RefSeq': r'\b[NXYW]P_\d+\b|\b[NXYW]M_\d+\b|\b[NXYW]R_\d+\b|\bRefSeq[:\s]?[A-Z0-9_]+\b',
            'Ensembl': r'\bENS[A-Z]*[GT]\d{11}\b|\bEnsembl[:\s]?[A-Z0-9]+\b',
            'TCGA': r'\bTCGA\-[A-Z0-9\-]+\b',
            'GTEx': r'\bGTEx[:\s]?[A-Za-z0-9\-]+\b',
            'ENCODE': r'\bENCODE[:\s]?[A-Za-z0-9]+\b|\bENC[A-Z]{2}\d+[A-Z]{3}\b',
            'Figshare': r'\bfigshare\b.*?\b\d+\b|\bdoi.*?figshare.*?\d+\b',
            'Zenodo': r'\bzenodo\b.*?\b\d+\b|\bdoi.*?zenodo.*?\d+\b',
            'Dryad': r'\bdryad\b.*?\b[A-Za-z0-9\-]+\b|\bdoi.*?dryad.*?[A-Za-z0-9\-]+\b'
        }

        self.accession_compiled = {}
        for name, pattern in self.accession_patterns.items():
            self.accession_compiled[name] = re.compile(pattern, re.IGNORECASE)

        self.primary_triggers = [
            r'\b(we|our|this study|the authors?)\s+(generated|collected|produced|created|sequenced|deposited|released|acquired|obtained)\b',
            r'\bdeposited\s+(our|the|these)\s+(data|datasets?)\b',
            r'\bdata\s+(are|is)\s+(available|deposited)\s+(at|in|under)\b',
            r'\b(new|novel)\s+(dataset|data)\b',
            r'\b(we|authors?)\s+(provide|share|make\s+available)\s+(the\s+)?(data|datasets?)\b',
            r'\b(data|datasets?)\s+(will\s+be|are|is)\s+(made\s+)?available\b',
            r'\boriginal\s+(data|dataset)\b',
            r'\b(collected|gathered|generated)\s+(data|samples)\b',
            r'\bsupplementary\s+(data|datasets?|materials?)\b'
        ]

        self.secondary_triggers = [
            r'\b(obtained|downloaded|sourced|retrieved|accessed|derived)\s+from\b',
            r'\bpreviously\s+(published|reported|described)\b',
            r'\bfrom\s+the\s+(database|repository|study|dataset|publication)\b',
            r'\b(publicly|freely)\s+available\s+(data|dataset)\b',
            r'\b(using|based\s+on|from)\s+(public|existing|published)\s+(data|datasets?)\b',
            r'\breanalysis\s+of\b',
            r'\bmeta-analysis\b',
            r'\b(reference|control)\s+(data|dataset)\b',
            r'\bcompared\s+(to|with|against)\s+(published|existing)\b'
        ]

        self.primary_compiled = [re.compile(pattern, re.IGNORECASE) for pattern in self.primary_triggers]
        self.secondary_compiled = [re.compile(pattern, re.IGNORECASE) for pattern in self.secondary_triggers]

def normalize_doi(doi: str) -> str:
    doi = doi.strip()
    if not doi.startswith('https://doi.org/'):
        if doi.startswith('doi:'):
            doi = doi[4:]
        elif doi.startswith('DOI:'):
            doi = doi[4:]
        doi = f"https://doi.org/{doi}"
    return doi

def split_sentences(text: str) -> List[str]:
    sentences = re.split(r'[.!?]+', text)
    return [s.strip() for s in sentences if s.strip()]

def detect_section(text: str, sentence: str) -> str:
    text_lower = text.lower()
    sentence_lower = sentence.lower()

    if any(word in text_lower for word in ['methods', 'methodology', 'experimental']):
        return 'methods'
    elif any(word in text_lower for word in ['data availability', 'data and materials', 'supplementary']):
        return 'data_availability'
    elif any(word in text_lower for word in ['results', 'findings']):
        return 'results'
    elif any(word in text_lower for word in ['discussion', 'conclusion']):
        return 'discussion'
    elif any(word in text_lower for word in ['introduction', 'background']):
        return 'introduction'
    else:
        return 'other'

def decide_label(text: str, sentence: str, section: str) -> str:
    sentence_lower = sentence.lower()

    for pattern in RegexPatterns().primary_compiled:
        if pattern.search(sentence):
            return 'Primary'

    for pattern in RegexPatterns().secondary_compiled:
        if pattern.search(sentence):
            return 'Secondary'

    if section == 'data_availability':
        return 'Primary'
    elif section == 'methods':
        if any(word in sentence_lower for word in ['generated', 'collected', 'produced', 'created']):
            return 'Primary'
        elif any(word in sentence_lower for word in ['obtained', 'downloaded', 'from']):
            return 'Secondary'

    return 'Primary'

def extract_mentions(text: str, article_id: str) -> List[Dict[str, Any]]:
    patterns = RegexPatterns()
    mentions = []

    sentences = split_sentences(text)

    processed = set()

    for i, sentence in enumerate(sentences):
        doi_matches = patterns.doi_compiled.findall(sentence)
        for doi in doi_matches:
            normalized_doi = normalize_doi(doi)
            mention_key = f"{article_id}_{normalized_doi}"

            if mention_key not in processed:
                context_start = max(0, i-1)
                context_end = min(len(sentences), i+2)
                context = " ".join(sentences[context_start:context_end])

                section = detect_section(text, sentence)
                label = decide_label(text, sentence, section)

                mentions.append({
                    'article_id': article_id,
                    'dataset_id': normalized_doi,
                    'type': label,
                    'context': context,
                    'section': section,
                    'source': 'doi'
                })
                processed.add(mention_key)

    for i, sentence in enumerate(sentences):
        for acc_type, pattern in patterns.accession_compiled.items():
            acc_matches = pattern.findall(sentence)
            for acc in acc_matches:
                mention_key = f"{article_id}_{acc}"

                if mention_key not in processed:
                    context_start = max(0, i-1)
                    context_end = min(len(sentences), i+2)
                    context = " ".join(sentences[context_start:context_end])

                    section = detect_section(text, sentence)
                    label = decide_label(text, sentence, section)

                    mentions.append({
                        'article_id': article_id,
                        'dataset_id': acc,
                        'type': label,
                        'context': context,
                        'section': section,
                        'source': acc_type
                    })
                    processed.add(mention_key)

    return mentions

def pipeline_predict(train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
    print("Starting data reference extraction pipeline...")

    all_mentions = []

    for _, row in test_df.iterrows():
        mentions = extract_mentions(row['text'], row['article_id'])
        all_mentions.extend(mentions)

    print(f"Found {len(all_mentions)} total mentions")

    if all_mentions:
        mentions_df = pd.DataFrame(all_mentions)

        mentions_df = mentions_df.drop_duplicates(subset=['article_id', 'dataset_id', 'type'])

        submission_df = mentions_df[['article_id', 'dataset_id', 'type']].copy()
        submission_df['row_id'] = range(len(submission_df))
        submission_df = submission_df[['row_id', 'article_id', 'dataset_id', 'type']]

        print(f"Final submission: {len(submission_df)} unique triples")
        return submission_df
    else:
        print("No mentions found")
        return pd.DataFrame(columns=['row_id', 'article_id', 'dataset_id', 'type'])

class DataLoader:

    def __init__(self, data_path: str = "data"):
        self.data_path = Path(data_path)
        self.train_xml_path = self.data_path / "train" / "XML"
        self.train_pdf_path = self.data_path / "train" / "PDF"
        self.test_xml_path = self.data_path / "test" / "XML"
        self.test_pdf_path = self.data_path / "test" / "PDF"

    def get_xml_files(self, split: str = "train") -> List[Path]:
        if split == "train":
            xml_path = self.train_xml_path
        else:
            xml_path = self.test_xml_path

        if not xml_path.exists():
            return []

        return list(xml_path.glob("*.xml"))

    def get_pdf_files(self, split: str = "train") -> List[Path]:
        if split == "train":
            pdf_path = self.train_pdf_path
        else:
            pdf_path = self.test_pdf_path

        if not pdf_path.exists():
            return []

        return list(pdf_path.glob("*.pdf"))

    def parse_xml_file(self, xml_path: Path) -> Dict[str, Any]:
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()

            article_id = xml_path.stem

            text_parts = []

            abstract_elements = root.findall(".//abstract//p")
            for elem in abstract_elements:
                if elem.text:
                    text_parts.append(elem.text)

            body_elements = root.findall(".//body//p")
            for elem in body_elements:
                if elem.text:
                    text_parts.append(elem.text)

            ref_elements = root.findall(".//ref-list//p")
            for elem in ref_elements:
                if elem.text:
                    text_parts.append(elem.text)

            full_text = " ".join(text_parts)

            return {
                'article_id': article_id,
                'text': full_text,
                'file_path': str(xml_path)
            }

        except Exception as e:
            print(f"Error parsing {xml_path}: {e}")
            return {
                'article_id': xml_path.stem,
                'text': "",
                'file_path': str(xml_path),
                'error': str(e)
            }

    def parse_pdf_file(self, pdf_path: Path) -> Dict[str, Any]:
        if not PDF_AVAILABLE:
            return {
                'article_id': pdf_path.stem,
                'text': "",
                'file_path': str(pdf_path),
                'error': "PyPDF2 not available"
            }

        try:
            with open(pdf_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                text_parts = []

                for page in reader.pages:
                    text = page.extract_text()
                    if text:
                        text_parts.append(text)

                full_text = " ".join(text_parts)

                return {
                    'article_id': pdf_path.stem,
                    'text': full_text,
                    'file_path': str(pdf_path)
                }

        except Exception as e:
            print(f"Error parsing {pdf_path}: {e}")
            return {
                'article_id': pdf_path.stem,
                'text': "",
                'file_path': str(pdf_path),
                'error': str(e)
            }

    def load_training_data(self, max_files: Optional[int] = None, include_pdf: bool = True) -> pd.DataFrame:
        xml_files = self.get_xml_files("train")
        pdf_files = self.get_pdf_files("train") if include_pdf else []

        all_files = xml_files + pdf_files

        if max_files:
            all_files = all_files[:max_files]

        print(f"Loading {len(xml_files)} XML + {len(pdf_files)} PDF training files (total: {len(all_files)})...")

        data = []
        for file_path in all_files:
            if file_path.suffix.lower() == '.xml':
                article_data = self.parse_xml_file(file_path)
            elif file_path.suffix.lower() == '.pdf':
                article_data = self.parse_pdf_file(file_path)
            else:
                continue

            if article_data['text']:
                data.append(article_data)

        df = pd.DataFrame(data)
        print(f"Successfully loaded {len(df)} articles")

        return df

    def load_test_data(self, max_files: Optional[int] = None, include_pdf: bool = True) -> pd.DataFrame:
        xml_files = self.get_xml_files("test")
        pdf_files = self.get_pdf_files("test") if include_pdf else []

        all_files = xml_files + pdf_files

        if max_files:
            all_files = all_files[:max_files]

        print(f"Loading {len(xml_files)} XML + {len(pdf_files)} PDF test files (total: {len(all_files)})...")

        data = []
        for file_path in all_files:
            if file_path.suffix.lower() == '.xml':
                article_data = self.parse_xml_file(file_path)
            elif file_path.suffix.lower() == '.pdf':
                article_data = self.parse_pdf_file(file_path)
            else:
                continue

            if article_data['text']:
                data.append(article_data)

        df = pd.DataFrame(data)
        print(f"Successfully loaded {len(df)} articles")

        return df

def main():
    print("=" * 60)
    print("Make Data Count: Finding Data References")
    print("Final Kaggle Notebook")
    print("=" * 60)

    loader = DataLoader()

    print("\nLoading training data...")
    train_df = loader.load_training_data(include_pdf=True)

    print("\nLoading test data...")
    test_df = loader.load_test_data(include_pdf=True)

    if len(test_df) == 0:
        print("No test data found!")
        return

    print("\nRunning prediction pipeline...")
    submission_df = pipeline_predict(train_df, test_df)

    if len(submission_df) > 0:
        submission_df.to_csv('submission.csv', index=False)
        print(f"\nSubmission saved to 'submission.csv' with {len(submission_df)} predictions")

        type_counts = submission_df['type'].value_counts()
        print(f"\nPrediction statistics:")
        print(f"Primary: {type_counts.get('Primary', 0)}")
        print(f"Secondary: {type_counts.get('Secondary', 0)}")

    else:
        empty_df = pd.DataFrame(columns=['row_id', 'article_id', 'dataset_id', 'type'])
        empty_df.to_csv('submission.csv', index=False)
        print("\nNo predictions found. Created empty submission.csv")

    print("\nPipeline completed successfully!")

if __name__ == "__main__":
    main()