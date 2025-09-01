import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Dict, Any, Optional
import pandas as pd
try:
    import PyPDF2
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False

class DataLoader:
    
    def __init__(self, data_path: str = "data"):
        self.data_path = Path(data_path)
        self.train_xml_path = self.data_path / "train" / "XML"
        self.test_xml_path = self.data_path / "test" / "XML"
        self.train_pdf_path = self.data_path / "train" / "PDF"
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
    
    def get_data_stats(self) -> Dict[str, Any]:
        stats = {}
        
        train_xml = self.get_xml_files("train")
        test_xml = self.get_xml_files("test")
        train_pdf = self.get_pdf_files("train")
        test_pdf = self.get_pdf_files("test")
        
        stats = {
            'train_xml_files': len(train_xml),
            'test_xml_files': len(test_xml),
            'train_pdf_files': len(train_pdf),
            'test_pdf_files': len(test_pdf),
            'total_files': len(train_xml) + len(test_xml) + len(train_pdf) + len(test_pdf)
        }
        
        return stats
    
    def load_data(self, split: str = "train", max_files: Optional[int] = None) -> pd.DataFrame:
        if split == "train":
            return self.load_training_data(max_files)
        else:
            return self.load_test_data(max_files)