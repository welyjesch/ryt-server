import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

class ServerConfig:
    def __init__(self, work_dir: str, server_url: Optional[str] = None, model_name: Optional[str] = None, api_token: Optional[str] = None):
        self.work_dir = Path(work_dir).absolute()
        self.agent_dir = self.work_dir / ".agent"
        self._ensure_agent_dir()
        
        self.tools_dir = self.agent_dir / "tools"
        self.tools_dir.mkdir(parents=True, exist_ok=True)
        
        import yaml
        
        config_data = {}
        # Assumes running from moo/ as root
        global_config_path = self.work_dir / "config.yaml"
        if global_config_path.exists():
            try:
                with open(global_config_path, 'r') as f:
                    config_data.update(yaml.safe_load(f) or {})
            except Exception:
                pass
                
        self.server_url = server_url or config_data.get("server_url") or "http://localhost:11434"
        self.model_name = model_name or config_data.get("model_name") or "gemma4:31b-cloud"
        self.api_token = api_token or os.getenv("OLLAMA_API_KEY") or os.getenv("OLLAMA_API_TOKEN") or config_data.get("api_token")
        
        self.message_history_path = self.agent_dir / "message_history.json"
        
    def _ensure_agent_dir(self):
        if not self.agent_dir.exists():
            self.agent_dir.mkdir(parents=True, exist_ok=True)
