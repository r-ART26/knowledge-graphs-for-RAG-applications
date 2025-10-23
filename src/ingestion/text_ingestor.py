import os
import json
from datetime import datetime
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter


class TextIngestor:
    """
    Clase encargada de la ingesta y preprocesamiento de documentos
    para el pipeline RAG basado en grafos.
    """

    def __init__(self, chunk_size=200, chunk_overlap=20, output_dir="data/processed"):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def load_document(self, file_path: str) -> list[Document]:
        """
        Carga un documento desde archivo (TXT o PDF) y devuelve una lista de objetos Document.
        """
        ext = Path(file_path).suffix.lower()
        if ext == ".txt":
            loader = TextLoader(file_path, encoding="utf-8")
        elif ext == ".pdf":
            loader = PyPDFLoader(file_path)
        else:
            raise ValueError(f"Tipo de archivo no soportado: {ext}")

        documents = loader.load()
        for doc in documents:
            doc.metadata.update({
                "source": Path(file_path).name,
                "ingestion_date": datetime.now().isoformat(),
            })
        return documents

    def split_text(self, documents: list[Document]) -> list[Document]:
        """
        Divide los documentos en chunks manejables con solapamiento configurable.
        """
        splitter = CharacterTextSplitter(
            chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap
        )
        return splitter.split_documents(documents)

    def save_documents(self, documents: list[Document], file_name="processed_docs.json"):
        """
        Guarda los documentos procesados en formato JSON dentro de data/processed.
        """
        output_path = self.output_dir / file_name
        data = [
            {"content": doc.page_content, "metadata": doc.metadata}
            for doc in documents
        ]
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"[✅] Documentos guardados en: {output_path}")

    def ingest(self, file_path: str):
        """
        Proceso completo: carga, divide y guarda los documentos.
        """
        print(f"[📥] Iniciando ingesta de: {file_path}")
        docs = self.load_document(file_path)
        chunks = self.split_text(docs)
        self.save_documents(chunks)
        print(f"[📚] Total de chunks generados: {len(chunks)}")
        return chunks
