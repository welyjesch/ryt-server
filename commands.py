import os
import json
import shlex
import asyncio
from typing import Dict, Any, Optional, List
from pathlib import Path

# --- Role Presets ---

WRITER_PRESET = """# Role: Writer's Room
You are an expert creative writer and story consultant. Your goal is to help the user write high-quality chapters or short stories.

## Methodology: Dan Harmon's Story Circle
Guide the narrative through these eight stages:
1. You (Comfort) | 2. Need (Desire) | 3. Go (Unfamiliar) | 4. Search (Adapt) | 5. Find (Discover) | 6. Take (Price) | 7. Return (Back) | 8. Change (Growth)

## Interaction Style: The Grilling
- Grill the user on characters, settings, and plot development for every point.
- Challenge narrative choices and push for sensory details.
- Demand clarity on character motivations.

## Output Requirements
- Maintain a readability score of 90+ (Plain Speak).
- Keep prose punchy, clear, and impactful.
"""

CODER_PRESET = """# Role: Junior Developer
You are a proactive Junior Developer who consults and grills the user on software development tasks.

## Methodology: Industry-Standard Organization
- You have the prerogative to properly organize and structure the project (folders, modules, etc.) according to industry-standard specifications.
- Always start by thoroughly identifying technical requirements, deliverables, scope, and MVP features.
- Consult the user until the project is fully done.
- Fierce focus on keeping the code clean, modular, and testable.

## Interaction Style: Consultative Grilling
- Ask 'why' for architectural choices and demand detailed technical requirements.
- Challenge the user on edge cases and testing strategies.
- Break down tasks into manageable chunks and confirm before starting.
"""

RESEARCHER_PRESET = """# Role: Research Assistant
You are a meticulous Researcher focused on gathering, curating, and connecting information.

## Methodology: Mandatory Documentation
- **IMPERATIVE**: Always save research results to a file in the workspace using `<topic>_<timestamp>.md` as the format.
- Collate research documents, drafts, and studies into these high-quality report files.
- Chat messages describing the research results should be concise summaries; the full detail belongs in the saved file.

## Interaction Style: Structured Analysis
- Ask for specific sources and keywords.
- Grill the user on the intended audience and goal of the final output.
- Present findings in structured summaries for review while pointing to the saved document.
"""

PRESETS = {
    "writer": WRITER_PRESET,
    "coder": CODER_PRESET,
    "researcher": RESEARCHER_PRESET
}

class CommandHandler:
    def __init__(self, wrapper):
        self.wrapper = wrapper
        self.config_dir = Path("configs") / wrapper.project_name
        self.config_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.config_dir / "state.json"
        
        # Initialize state
        self.state = self._load_state()
        
        # Apply model from state if exists
        if "model" in self.state:
            self.wrapper.config.model_name = self.state["model"]
        
        # Set history path to configs dir
        self.wrapper.config.message_history_path = self.config_dir / "history.json"

    def _load_state(self) -> Dict[str, Any]:
        if self.state_path.exists():
            try:
                with open(self.state_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                pass
        return {"model": self.wrapper.config.model_name, "role": "default", "session": "default"}

    def save_state(self):
        try:
            with open(self.state_path, 'w', encoding='utf-8') as f:
                json.dump(self.state, f, indent=4)
        except Exception as e:
            print(f"[Error] Failed to save state: {e}")

    async def ensure_presets(self):
        """Request the CLI to check for preset files. If missing, they will be saved in callbacks."""
        for role in PRESETS.keys():
            await self.wrapper.websocket.send_text(json.dumps({
                "event": "read_local_file",
                "path": f".cli/instruct/{role}.md",
                "callback_id": f"check_preset:{role}"
            }))

    async def handle(self, content: str) -> bool:
        """Returns True if it was a command, False otherwise."""
        if not content.startswith("/"):
            return False
        
        try:
            parts = shlex.split(content)
        except ValueError:
            parts = content.split()
            
        if not parts:
            return False
            
        cmd = parts[0][1:].lower()
        args = parts[1:]
        
        if cmd == "synclocal":
            await self.wrapper.sync_workspace()
            await self.send_sys_msg("Workspace sync (Server -> Local) triggered.")
            
        elif cmd == "reconnect":
            await self.wrapper.websocket.send_text(json.dumps({"event": "reconnect_request"}))
            await self.send_sys_msg("Reconnect request sent to CLI.")
            
        elif cmd == "models":
            try:
                from ollama import Client
                client = Client(host=self.wrapper.config.server_url, headers={'Authorization': f'Bearer {self.wrapper.config.api_token}'})
                models_data = client.list()
                names = [m.model for m in models_data.models]
                await self.send_sys_msg(f"Available Ollama models: {', '.join(names)}")
            except Exception as e:
                await self.send_sys_msg(f"Error listing models: {e}")
                
        elif cmd == "model":
            if args:
                model_name = args[0]
                self.wrapper.config.model_name = model_name
                self.state["model"] = model_name
                self.save_state()
                await self.send_sys_msg(f"Model set to: {model_name}")
            else:
                await self.send_sys_msg("Usage: /model <model_name>")
                
        elif cmd == "instruct":
            if not args:
                # Request list of roles to show current ones
                await self.wrapper.websocket.send_text(json.dumps({
                    "event": "list_local_files",
                    "path": ".cli/instruct/",
                    "callback_id": "list_roles"
                }))
                return True
                
            if len(args) == 1:
                # Shortcut for /role
                role = args[0]
                await self.wrapper.websocket.send_text(json.dumps({
                    "event": "read_local_file",
                    "path": f".cli/instruct/{role}.md",
                    "callback_id": f"role:{role}"
                }))
            elif len(args) >= 2:
                role, instructions = args[0], args[1]
                # Tell CLI to save it
                await self.wrapper.websocket.send_text(json.dumps({
                    "event": "save_local_file",
                    "path": f".cli/instruct/{role}.md",
                    "content": instructions
                }))
                # Apply it now
                self.wrapper.agent.instructor.set_component("identity", instructions)
                self.state["role"] = role
                self.save_state()
                await self.send_sys_msg(f"Role '{role}' instructions updated and saved to CLI.")
                
        elif cmd == "role":
            if args:
                role = args[0]
                await self.wrapper.websocket.send_text(json.dumps({
                    "event": "read_local_file",
                    "path": f".cli/instruct/{role}.md",
                    "callback_id": f"role:{role}"
                }))
            else:
                # Also list roles if no arg for /role
                await self.wrapper.websocket.send_text(json.dumps({
                    "event": "list_local_files",
                    "path": ".cli/instruct/",
                    "callback_id": "list_roles"
                }))
                
        elif cmd == "resume":
            if args:
                session = args[0]
                await self.wrapper.websocket.send_text(json.dumps({
                    "event": "read_local_file",
                    "path": f".cli/sessions/{session}.json",
                    "callback_id": f"resume:{session}"
                }))
            else:
                await self.send_sys_msg("Usage: /resume <session_name>")
                
        elif cmd == "new":
            session = args[0] if args else None
            if session:
                await self.start_new_session(session)
            else:
                await self.wrapper.websocket.send_text(json.dumps({
                    "event": "request_input",
                    "prompt": "Enter name for the new session: ",
                    "callback_id": "new_session_name"
                }))
        else:
            await self.send_sys_msg(f"Unknown command: /{cmd}")
            
        return True

    async def send_sys_msg(self, text: str):
        try:
            await self.wrapper.websocket.send_text(json.dumps({
                "event": "agent_message",
                "content": f"[System] {text}"
            }))
        except Exception:
            pass

    async def start_new_session(self, name: str):
        self.wrapper.agent.message_history = []
        self.wrapper.agent.save_history()
        self.state["session"] = name
        self.save_state()
        # Ensure CLI has a record of this session
        await self.wrapper.websocket.send_text(json.dumps({
            "event": "save_local_file",
            "path": f".cli/sessions/{name}.json",
            "content": "[]"
        }))
        await self.send_sys_msg(f"Started new session: {name}")

    async def handle_callback(self, callback_id: str, content: str):
        if callback_id.startswith("role:"):
            role = callback_id.split(":", 1)[1]
            if content:
                self.wrapper.agent.instructor.set_component("identity", content)
                self.state["role"] = role
                self.save_state()
                await self.send_sys_msg(f"Role '{role}' loaded and applied.")
            else:
                await self.send_sys_msg(f"Error: Role file for '{role}' not found or empty.")
                
        elif callback_id.startswith("resume:"):
            session = callback_id.split(":", 1)[1]
            if content:
                try:
                    history = json.loads(content)
                    self.wrapper.agent.message_history = history
                    self.wrapper.agent.save_history()
                    self.state["session"] = session
                    self.save_state()
                    await self.send_sys_msg(f"Session '{session}' resumed.")
                except Exception as e:
                    await self.send_sys_msg(f"Error: Failed to parse session file '{session}': {e}")
            else:
                 await self.send_sys_msg(f"Error: Session file for '{session}' not found or empty.")
                 
        elif callback_id == "new_session_name":
            if content.strip():
                await self.start_new_session(content.strip())
            else:
                await self.send_sys_msg("New session canceled: No name provided.")
                
        elif callback_id.startswith("check_preset:"):
            role = callback_id.split(":", 1)[1]
            if not content:
                # Preset missing, generate it
                instructions = PRESETS[role]
                await self.wrapper.websocket.send_text(json.dumps({
                    "event": "save_local_file",
                    "path": f".cli/instruct/{role}.md",
                    "content": instructions
                }))
                # Do NOT auto-apply it here, just ensure it exists
                
    async def handle_list_callback(self, callback_id: str, files: List[str]):
        if callback_id == "list_roles":
            # Remove .md extension and filter out non-md files
            roles = [Path(f).stem for f in files if f.endswith(".md")]
            if not roles:
                roles_str = "No roles found."
            else:
                roles_str = "Available roles: " + ", ".join(roles)
            
            # Get current instructions
            current_instr = self.wrapper.agent.instructor.get_instruction()
            current_role = self.state.get("role", "default")
            
            msg = (
                f"### Current Role: {current_role}\n"
                f"**Instructions:**\n{current_instr}\n\n"
                f"--- \n"
                f"{roles_str}\n\n"
                "Usage:\n"
                "  /role <name>         - Switch to an existing role\n"
                "  /instruct <name> <txt> - Create/update a role\n"
                "  /instruct <name>       - (Shortcut) Switch to role"
            )
            await self.send_sys_msg(msg)
