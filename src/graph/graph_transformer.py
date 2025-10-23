import json
from pathlib import Path
from typing import List
from langchain_core.documents import Document
from langchain_community.chat_models import ChatOpenAI
from langchain_experimental.graph_transformers import LLMGraphTransformer


class GraphExtractor:
    """
    Extrae entidades y relaciones a partir de chunks de texto
    y genera tripletas para poblar el grafo de conocimiento.
    """

    def __init__(self, model_name="gpt-4o-mini", temperature=0, output_dir="data/graphs"):
        self.llm = ChatOpenAI(model=model_name, temperature=temperature)
        self.transformer = LLMGraphTransformer(llm=self.llm)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def extract_from_documents(self, documents: List[Document]):
        """
        Convierte los documentos en tripletas usando el LLMGraphTransformer.
        """
        print("[🧠] Extrayendo entidades y relaciones...")
        graph_docs = self.transformer.convert_to_graph_documents(documents)
        print(f"[✅] Total de tripletas generadas: {len(graph_docs)}")
        return graph_docs

    def save_triplets(self, graph_documents, file_name="graph_triplets.json"):
        """
        Guarda las tripletas extraídas en formato JSON.
        """
        output_path = self.output_dir / file_name
        data = [gd.to_json() for gd in graph_documents]

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"[💾] Tripletas guardadas en: {output_path}")

    def extract_and_save(self, documents: List[Document]):
        """
        Flujo completo: extracción + guardado.
        """
        graph_docs = self.extract_from_documents(documents)
        self.save_triplets(graph_docs)
        return graph_docs
