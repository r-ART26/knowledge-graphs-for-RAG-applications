from src.ingestion.text_ingestor import TextIngestor

if __name__ == "__main__":
    ingestor = TextIngestor(chunk_size=300, chunk_overlap=30)
    chunks = ingestor.ingest("data/raw/company_info.txt")
