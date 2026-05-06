import os
import shutil
from pathlib import Path
from tantivy import SchemaBuilder, Index, Document

class TantivyIndexer:
    def __init__(self, workspace_id: str, base_index_path: Path):
        self.workspace_id = workspace_id
        self.index_path = base_index_path / workspace_id
        self.index_path.mkdir(parents=True, exist_ok=True)
        
        schema_builder = SchemaBuilder()
        self.path_field = schema_builder.add_text_field("path", stored=True)
        self.content_field = schema_builder.add_text_field("content", stored=True)
        self.schema = schema_builder.build()
        
        # Open or create index
        if Index.exists(str(self.index_path)):
            self.index = Index.open(str(self.index_path))
        else:
            self.index = Index(self.schema, path=str(self.index_path))
            
        self.writer = self.index.writer()

    def update_file(self, file_path: str, content: str):
        """Delete old version and add new version of a file."""
        # Note: delete_documents_by_term is safe and idempotent
        self.writer.delete_documents_by_term("path", file_path)
        doc = Document.from_dict({
            "path": file_path,
            "content": content
        })
        self.writer.add_document(doc)

    def delete_file(self, file_path: str):
        """Remove a file from the index."""
        self.writer.delete_documents_by_term("path", file_path)

    def commit(self):
        """Commit changes to the index."""
        self.writer.commit()

    def close(self):
        """Release the index writer lock."""
        if hasattr(self, 'writer') and self.writer:
            try:
                self.writer.commit()
            except Exception:
                pass
            self.writer = None

    def search(self, query_text: str, limit: int = 5):
        """Perform full text search."""
        self.index.reload()
        searcher = self.index.searcher()
        query = self.index.parse_query(query_text, [self.content_field])
        results = searcher.search(query, limit)
        
        output = []
        for score, doc_address in results.hits:
            doc = searcher.doc(doc_address)
            output.append({
                "path": doc["path"][0],
                "content_snippet": doc["content"][0][:200] + "...",
                "score": score
            })
        return output

    def index_workspace(self, workspace_dir: Path):
        """Walk workspace and index all files."""
        for root, _, files in os.walk(workspace_dir):
            if ".agent" in root: continue
            for file in files:
                full_path = Path(root) / file
                rel_path = str(full_path.relative_to(workspace_dir))
                try:
                    with open(full_path, "r", encoding="utf-8") as f:
                        content = f.read()
                    self.update_file(rel_path, content)
                except Exception:
                    pass
        self.commit()
