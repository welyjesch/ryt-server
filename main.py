import os
import json
import asyncio
import sys
from typing import Dict, List, Tuple
from pathlib import Path
from fastapi import FastAPI, WebSocket, WebSocketDisconnect

if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())
from config import ServerConfig
from agent import Agent
from indexer import TantivyIndexer
from commands import CommandHandler

app = FastAPI()


class AgentWrapper:
    def __init__(self, workspace: str, user_id: str, websocket: WebSocket):
        self.workspace = workspace
        self.user_id = user_id
        self.workspace_id = f"{workspace}_{user_id}"
        self.project_name = self.workspace_id  # Keep for backward compatibility in internal logs/indexing
        self.websocket = websocket
        self.workspace_dir = Path("workspaces") / self.workspace_id
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup config
        self.config = ServerConfig(
            work_dir=str(self.workspace_dir.absolute()),
            server_url=os.environ.get("SERVER_URL", "http://localhost:11434"),
            model_name=os.environ.get("MODEL_NAME", "gemma4:31b-cloud")
        )
        
        self.indexer = None
        self.agent = None
        self.last_state = {}
        self.is_ready = asyncio.Event()
        self.indexing_in_progress = False
        self.pending_updates: List[Tuple[str, str]] = []
        self.file_index_dir = Path("file_index")
        
        self.command_handler = CommandHandler(self)

    def stop(self):
        if self.indexer:
            self.indexer.close()

    async def sync_workspace(self):
        current_files = {}
        files_to_sync = []
        
        # Count files first for progress
        for root, _, files in os.walk(self.workspace_dir):
            for file in files:
                full_path = Path(root) / file
                rel = os.path.relpath(full_path, self.workspace_dir)
                if rel.startswith(".agent") or "\\.agent" in rel or "/.agent" in rel \
                    or rel.startswith("configs") or "\\configs" in rel or "/configs" in rel \
                    or rel.startswith(".cli") or "\\.cli" in rel or "/.cli" in rel:
                    continue
                
                try:
                    mtime = full_path.stat().st_mtime
                    current_files[rel] = mtime
                    if rel not in self.last_state or mtime > self.last_state[rel]:
                        files_to_sync.append(rel)
                except Exception: pass

        if files_to_sync:
            await self.websocket.send_text(json.dumps({
                "event": "sync_status",
                "direction": "Server -> Local",
                "total": len(files_to_sync)
            }))
            
            for i, rel in enumerate(files_to_sync):
                full_path = self.workspace_dir / rel
                try:
                    with open(full_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    await self.websocket.send_text(json.dumps({
                        "event": "project_update",
                        "file_path": str(rel),
                        "content": content,
                        "action": "modified",
                        "index": i + 1
                    }))
                    if self.indexer:
                        self.indexer.update_file(str(rel), content)
                except Exception as e:
                    print(f"[Sync Error] Failed to sync {rel}: {e}")
        
        # Check for deletions
        files_to_delete = [rel for rel in self.last_state if rel not in current_files]
        if files_to_delete:
            for rel in files_to_delete:
                try:
                    await self.websocket.send_text(json.dumps({
                        "event": "delete_file",
                        "file_path": str(rel)
                    }))
                    if self.indexer:
                        self.indexer.delete_file(str(rel))
                except Exception: pass
                
        self.last_state = current_files
        if self.indexer:
            self.indexer.commit()

    async def process_command(self, content: str):
        if not self.is_ready.is_set():
            await self.websocket.send_text(json.dumps({
                "event": "agent_message",
                "content": "[System] Please wait, the workspace is still being indexed..."
            }))
            await self.is_ready.wait()
            
        self.agent.message_history.append({"role": "user", "content": content})
        self.agent.save_history()
        
        if await self.command_handler.handle(content):
            return

        loop = asyncio.get_running_loop()
        
        def ws_callback(payload):
            if isinstance(payload, str):
                payload = {"event": "agent_message", "content": payload}
            try:
                asyncio.run_coroutine_threadsafe(
                    self.websocket.send_text(json.dumps(payload)),
                    loop
                )
            except Exception:
                pass

        self.agent.callback = ws_callback
        
        # Run agent's synchronous turn in a thread
        def turn_loop():
            continue_turn = True
            while continue_turn:
                try:
                    continue_turn = self.agent.chat_turn()
                except Exception as e:
                    ws_callback(f"Internal Error: {e}")
                    break

        await loop.run_in_executor(None, turn_loop)
        await self.sync_workspace()

    async def on_initial_sync_complete(self):
        if self.indexing_in_progress or self.is_ready.is_set():
            return
        
        self.indexing_in_progress = True
        print(f"[Indexer] Starting initial index for {self.project_name}...")
        
        try:
            # Start subprocess using thread to avoid asyncio loop issues on Windows
            import subprocess
            
            def run_worker():
                return subprocess.run(
                    [sys.executable, "indexer_worker.py", self.project_name, str(self.workspace_dir)],
                    capture_output=True,
                    text=True
                )
                
            result = await asyncio.to_thread(run_worker)
            
            if result.returncode != 0:
                print(f"[Indexer Error] {self.project_name}: {result.stderr}")
            else:
                print(f"[Indexer] {self.project_name} indexing complete.")
                
            # Initialize Indexer and Agent
            self.indexer = TantivyIndexer(self.project_name, self.file_index_dir)
            
            # Apply pending updates
            for rel_path, content in self.pending_updates:
                self.indexer.update_file(rel_path, content)
            if self.pending_updates:
                self.indexer.commit()
            self.pending_updates = []
            
            self.agent = Agent(self.config, indexer=self.indexer)
            self.agent.load_history()
            
            # Capture last_state AND sync server files to local
            await self.sync_workspace()
            
            print(f"[Indexer] {self.project_name} is ready.")
            self.is_ready.set()
            
            # Ensure preset roles exist on the client
            await self.command_handler.ensure_presets()
        finally:
            self.indexing_in_progress = False


class ConnectionManager:
    def __init__(self):
        self.active_connections: Dict[str, WebSocket] = {}
        self.agent_wrappers: Dict[str, AgentWrapper] = {}
        self.request_queue = asyncio.Queue()

    async def connect(self, workspace_name: str, user_id: str, websocket: WebSocket):
        await websocket.accept()
        workspace_id = f"{workspace_name}_{user_id}"
        self.active_connections[workspace_id] = websocket
        self.agent_wrappers[workspace_id] = AgentWrapper(workspace_name, user_id, websocket)
        return workspace_id

    def disconnect(self, connection_id: str):
        if connection_id in self.agent_wrappers:
            self.agent_wrappers[connection_id].stop()
            del self.agent_wrappers[connection_id]
        if connection_id in self.active_connections:
            del self.active_connections[connection_id]

manager = ConnectionManager()

async def process_queue():
    while True:
        req = await manager.request_queue.get()
        conn_id = req.get("connection_id")
        req_id = req.get("request_id")
        prompt = req.get("prompt")
        
        ws = manager.active_connections.get(conn_id)
        wrapper = manager.agent_wrappers.get(conn_id)
        if ws is not None and wrapper is not None:
            try:
                await wrapper.process_command(prompt)
            except Exception as e:
                try:
                    await ws.send_text(json.dumps({
                        "event": "agent_message",
                        "content": f"Server Error: {e}"
                    }))
                except: pass
            finally:
                try:
                    await ws.send_text(json.dumps({"event": "request_completed", "request_id": req_id}))
                except Exception:
                    pass
                
        manager.request_queue.task_done()

@app.on_event("startup")
async def startup_event():
    asyncio.create_task(process_queue())

@app.websocket("/ws/{connection_id}")
async def websocket_endpoint(websocket: WebSocket, connection_id: str, user_id: str = "default"):
    # connection_id here is actually the workspace name from the CLI
    workspace_id = await manager.connect(connection_id, user_id, websocket)
    try:
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)
            event = payload.get("event")
            
            if event == "command_execution":
                await manager.request_queue.put({
                    "connection_id": payload.get("from_connection_id", workspace_id),
                    "request_id": payload.get("request_id"),
                    "prompt": payload.get("content")
                })
            elif event == "project_update":
                try:
                    file_path = Path("workspaces") / workspace_id / payload.get("file_path")
                    file_path.parent.mkdir(parents=True, exist_ok=True)
                    content = payload.get("content", "")
                    with open(file_path, "w", encoding="utf-8") as f:
                        f.write(content)
                    
                    wrapper = manager.agent_wrappers.get(workspace_id)
                    if wrapper:
                        if wrapper.indexer:
                            wrapper.indexer.update_file(payload.get("file_path"), content)
                            wrapper.indexer.commit()
                        elif wrapper.indexing_in_progress:
                            wrapper.pending_updates.append((payload.get("file_path"), content))
                except Exception:
                    pass
            elif event == "delete_file":
                try:
                    file_path = Path("workspaces") / workspace_id / payload.get("file_path")
                    if file_path.exists():
                        import os
                        os.remove(file_path)
                        wrapper = manager.agent_wrappers.get(workspace_id)
                        if wrapper and wrapper.indexer:
                            wrapper.indexer.delete_file(payload.get("file_path"))
                            wrapper.indexer.commit()
                except Exception:
                    pass
            elif event == "initial_sync_complete":
                wrapper = manager.agent_wrappers.get(workspace_id)
                if wrapper:
                    asyncio.create_task(wrapper.on_initial_sync_complete())
            elif event in ("local_file_content", "request_input_response"):
                wrapper = manager.agent_wrappers.get(workspace_id)
                if wrapper:
                    await wrapper.command_handler.handle_callback(
                        payload.get("callback_id"), 
                        payload.get("content")
                    )
            elif event == "local_files_list":
                wrapper = manager.agent_wrappers.get(workspace_id)
                if wrapper:
                    await wrapper.command_handler.handle_list_callback(
                        payload.get("callback_id"),
                        payload.get("files", [])
                    )
    except WebSocketDisconnect:
        manager.disconnect(workspace_id)

