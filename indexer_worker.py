import sys
import os
from pathlib import Path
from indexer import TantivyIndexer

def main():
    if len(sys.argv) < 3:
        print("Usage: python indexer_worker.py <project_name> <workspace_dir>")
        sys.exit(1)
        
    project_name = sys.argv[1]
    workspace_dir = Path(sys.argv[2])
    index_dir = Path("file_index")
    
    print(f"Indexing workspace: {workspace_dir} for project: {project_name}")
    try:
        indexer = TantivyIndexer(project_name, index_dir)
        indexer.index_workspace(workspace_dir)
        print("Indexing complete.")
    except Exception as e:
        print(f"Error during indexing: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
