import os
import shutil
import asyncio
from pathlib import Path

def setup_default_tools(agent, config, indexer):
    def view_file(path: str) -> str:
        """View the content of a file."""
        p = Path(config.work_dir) / path
        try:
            with open(p, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            return f"Error: {e}"

    def write_file(path: str, content: str) -> str:
        """Write content to a file."""
        p = Path(config.work_dir) / path
        p.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(p, 'w', encoding='utf-8') as f:
                f.write(content)
            return f"Successfully wrote to {path}"
        except Exception as e:
            return f"Error: {e}"

    def view_dir(path: str = ".") -> str:
        """List contents of a directory."""
        p = Path(config.work_dir) / path
        try:
            items = os.listdir(p)
            return "\n".join(items) if items else "Empty directory"
        except Exception as e:
            return f"Error: {e}"

    def make_dir(path: str) -> str:
        """Create a new directory."""
        p = Path(config.work_dir) / path
        try:
            p.mkdir(parents=True, exist_ok=True)
            return f"Created directory: {path}"
        except Exception as e:
            return f"Error: {e}"

    def remove_dir(path: str) -> str:
        """Remove an empty directory."""
        p = Path(config.work_dir) / path
        try:
            shutil.rmtree(p)
            return f"Removed directory: {path}"
        except Exception as e:
            return f"Error: {e}"

    def remove_file(path: str) -> str:
        """Remove a file."""
        p = Path(config.work_dir) / path
        try:
            os.remove(p)
            return f"Removed file: {path}"
        except Exception as e:
            return f"Error: {e}"

    def exec_python(code: str) -> str:
        """Execute arbitrary python code and return its stdout output."""
        import sys
        import io
        import traceback
        
        old_stdout = sys.stdout
        redirected_output = io.StringIO()
        sys.stdout = redirected_output
        try:
            local_vars = {"config": config}
            exec(code, {}, local_vars)
            output = redirected_output.getvalue()
            return output if output else "Execution successful with no output."
        except Exception as e:
            return f"Error executing python code:\n{traceback.format_exc()}"
        finally:
            sys.stdout = old_stdout

    def web_search(query: str) -> str:
        """Search the web for the given query using Ollama's web search API."""
        from ollama import Client
        client = Client(host=config.server_url, headers={'Authorization': f'Bearer {config.api_token}'})
        try:
            results = client.web_search(query=query)
            return str(results)
        except Exception as e:
            return f"Error: {e}"

    def web_fetch(url: str) -> str:
        """Fetch the content of a specific URL using Ollama's web fetch API."""
        from ollama import Client
        client = Client(host=config.server_url, headers={'Authorization': f'Bearer {config.api_token}'})
        try:
            result = client.web_fetch(url=url)
            return str(result)
        except Exception as e:
            return f"Error: {e}"

    def rag_search(query: str) -> str:
        """Perform full-text search across all documents in the workspace for fast retrieval."""
        if not indexer:
            return "Error: Rag indexer not initialized."
        try:
            import json
            results = indexer.search(query)
            if not results:
                return "No matching documents found."
            return json.dumps(results, indent=2)
        except Exception as e:
            return f"Error performing rag search: {e}"

    def save_instruction(role: str, instructions: str) -> str:
        """Save a set of instructions as a named role to the local .cli folder."""
        import json
        try:
            asyncio.run_coroutine_threadsafe(
                agent.callback({"event": "save_local_file", "path": f".cli/instruct/{role}.md", "content": instructions}),
                asyncio.get_running_loop()
            )
            return f"Requested save of role '{role}' to CLI."
        except Exception as e:
            return f"Error: {e}"

    agent.register_tool('view_file', view_file)
    agent.register_tool('write_file', write_file)
    agent.register_tool('view_dir', view_dir)
    agent.register_tool('make_dir', make_dir)
    agent.register_tool('remove_dir', remove_dir)
    agent.register_tool('remove_file', remove_file)
    agent.register_tool('exec_python', exec_python)
    agent.register_tool('rag_search', rag_search)
    agent.register_tool('web_search', web_search)
    agent.register_tool('web_fetch', web_fetch)
    agent.register_tool('save_instruction', save_instruction)
