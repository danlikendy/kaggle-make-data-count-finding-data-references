import re
import pandas as pd
from typing import List, Tuple, Dict, Any


class SimpleMDCPipeline:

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

    def normalize_doi(self, raw_doi: str) -> str:
        if not raw_doi:
            return None

        x = raw_doi.strip()
        x = re.sub(r'^(https?://(dx\.)?doi\.org/|doi:\s*)', '', x, flags=re.I)
        
        x = x.replace("\u00ad", "").rstrip(".,;:")
        pairs = {")": "(", "]": "[", "}": "{"}
        while x and x[-1] in pairs and x.count(x[-1]) > x.count(pairs[x[-1]]):
            x = x[:-1].rstrip(".,;:")
        candidate = f"https://doi.org/{x}"
        return candidate if self.is_valid_doi(candidate) else None

    def is_valid_doi(self, doi: str) -> bool:
        """Check syntax only. Registration requires a resolver lookup."""
        return bool(doi and re.fullmatch(r'https://doi\.org/10\.\d{4,9}/[^\s"<>]+', doi))

    def extract_mentions(self, text: str) -> List[Tuple[str, str, str]]:
        # Keep cues local. A period inside an identifier does not end a sentence.
        segments = re.split(r"(?<=[.!?])\s+|[\r\n]+", text)
        return [hit for segment in segments for hit in self._segment_mentions(segment)]

    def _segment_mentions(self, text: str) -> List[Tuple[str, str, str]]:
        mentions = []
        doi_spans = []

        for match in self.doi_compiled.finditer(text):
            doi_text = match.group(0)
            normalized_doi = self.normalize_doi(doi_text)
            if normalized_doi and self.is_valid_doi(normalized_doi):
                doi_spans.append(match.span())
                mentions.append(("DOI", normalized_doi, text))

        for acc_type, pattern in self.accession_compiled.items():
            for match in pattern.finditer(text):
                if any(start < match.end() and match.start() < end for start, end in doi_spans):
                    continue
                acc_text = match.group(0)
                if acc_type == "PDB" and not re.search(r'\bPDB\b', text, re.IGNORECASE):
                    continue
                if acc_type == "UniProt" and not re.search(r'\bUniProt\b', text, re.IGNORECASE):
                    continue
                mentions.append(("ACC", acc_text, text))

        return mentions

    def detect_section(self, text: str) -> str:
        text_lower = text.lower()

        if re.search(r'\bdata availability|availability of data\b', text_lower):
            return "DATAAVAIL"
        if re.search(r'\bmaterials? and methods\b|\bmethods\b', text_lower):
            return "METHODS"
        if re.search(r'\breferences\b', text_lower):
            return "REFS"
        if re.search(r'\bresults\b', text_lower):
            return "RESULTS"
        if re.search(r'\bdiscussion\b', text_lower):
            return "DISCUSSION"
        if re.search(r'\bsupplement|appendix\b', text_lower):
            return "SUPP"

        return "OTHER"

    def classify_mention(self, text: str, section: str) -> Tuple[str, float]:
        for pattern in self.primary_compiled:
            if pattern.search(text):
                return "Primary", 0.9

        for pattern in self.secondary_compiled:
            if pattern.search(text):
                return "Secondary", 0.9

        if section in ("METHODS", "DATAAVAIL", "SUPP"):
            return "Primary", 0.6
        elif section == "REFS":
            return "Secondary", 0.6
        elif section in ("RESULTS", "DISCUSSION"):
            return "Primary", 0.5

        return None, 0.0

    def process_article(self, article_id: str, text: str) -> List[Dict[str, Any]]:
        results = []

        # File stems encode the first slash as an underscore. Preserve suffixes.
        article_doi = self.normalize_doi(re.sub(r"^(10\.\d{4,9})_", r"\1/", article_id))
        mentions = self.extract_mentions(text)

        for mention_type, dataset_id, context in mentions:
            if mention_type == "DOI" and article_doi and dataset_id.casefold() == article_doi.casefold():
                continue
            section = self.detect_section(context)

            label, confidence = self.classify_mention(context, section)

            if label:
                results.append({
                    'article_id': article_id,
                    'dataset_id': dataset_id,
                    'type': label,
                    'confidence': confidence,
                    'section': section
                })

        return results

    def run_pipeline(self, articles_df: pd.DataFrame) -> pd.DataFrame:
        all_results = []

        print(f"Processing {len(articles_df)} articles...")

        for idx, row in articles_df.iterrows():
            if idx % 100 == 0:
                print(f"Processed {idx}/{len(articles_df)} articles...")

            article_id = row['article_id']
            text = row['text']

            results = self.process_article(article_id, text)
            all_results.extend(results)

        if not all_results:
            return pd.DataFrame(columns=['row_id', 'article_id', 'dataset_id', 'type'])

        results_df = pd.DataFrame(all_results)

        # Compare DOI variants without changing the emitted identifier.
        results_df["key"] = results_df["dataset_id"].map(
            lambda value: value.casefold() if value.startswith("https://doi.org/") else value
        )
        # Confidence wins first. At equal confidence prefer Primary, then lexical spelling.
        results_df = results_df.sort_values(
            ["confidence", "type", "dataset_id"], ascending=[False, True, True]
        ).drop_duplicates(["article_id", "key"])
        results_df = results_df.sort_values(["article_id", "dataset_id", "type"])
        results_df['row_id'] = range(len(results_df))
        results_df = results_df[['row_id', 'article_id', 'dataset_id', 'type']]

        return results_df

def main():
    pipeline = SimpleMDCPipeline()

    print("Testing pipeline with sample data...")

    sample_data = pd.DataFrame({
        'article_id': ['test_article_1', 'test_article_2'],
        'text': [
            'We deposited our data at Figshare (doi:10.6084/m9.figshare.1234567). The data are available for download.',
            'We used data from CHEMBL1097 and obtained additional information from GSE12345.'
        ]
    })

    results = pipeline.run_pipeline(sample_data)
    print(f"\nResults shape: {results.shape}")
    print("\nResults:")
    print(results)

    print("\nPipeline test completed successfully!")

if __name__ == "__main__":
    main()