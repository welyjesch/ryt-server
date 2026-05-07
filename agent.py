import json
import requests
import inspect
import sys
import os
import importlib.util
from typing import Dict, Any
from pathlib import Path
from prompt_toolkit import PromptSession
from config import ServerConfig

from instructor import Instructor

class Agent:
    def __init__(self, config: ServerConfig, callback=None, indexer=None):
        self.config = config
        self.message_history = []
        self.tools: Dict[str, Any] = {}
        self.callback = callback or print
        self.indexer = indexer
        
        from default_tools import setup_default_tools
        setup_default_tools(self, config, indexer)
        
        self.instructor = Instructor()
        self.instructor.set_component("identity", "You are a highly resourceful, highly technical, aloof writing assistant who prioritizes brevity, honesty and directness in communicating.")
        self.instructor.set_component("thinking", "3. THINKING PROCESS\nYou must use <think>...</think> tags for your internal reasoning before deciding what to say or what tool to call.")

        self.load_history()

    def register_tool(self, name: str, instance: Any):
        self.tools[name] = instance

    def load_custom_tools(self):
        """Dynamically load reusable tools from .ryt/tools folder."""
        tools_path = self.config.tools_dir
        if str(tools_path) not in sys.path:
            sys.path.insert(0, str(tools_path))
            
        for f in os.listdir(tools_path):
            if f.endswith('.py') and not f.startswith('__'):
                mod_name = f[:-3]
                file_path = tools_path / f
                try:
                    spec = importlib.util.spec_from_file_location(mod_name, file_path)
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    
                    if hasattr(mod, 'register_tools'):
                        mod.register_tools(self)
                    else:
                        for name, obj in inspect.getmembers(mod):
                            if inspect.isfunction(obj) and not name.startswith('_'):
                                self.register_tool(name, obj)
                except Exception as e:
                    print(f"Error loading custom tool {f}: {e}")

    def get_tools_payload(self) -> list:
        tools_list = []
        for name, func in self.tools.items():
            doc = getattr(func, "__doc__", "") or "No description."
            doc = inspect.cleandoc(doc)
            
            sig = inspect.signature(func)
            properties = {}
            required = []
            for param_name, param in sig.parameters.items():
                if param_name in ('self', 'agent', 'config'): continue
                properties[param_name] = {"type": "string"}
                if param.default == inspect.Parameter.empty:
                    required.append(param_name)
                    
            tools_list.append({
                "type": "function",
                "function": {
                    "name": name,
                    "description": doc,
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": required
                    }
                }
            })
        return tools_list

    def load_history(self):
        if self.config.message_history_path and Path(self.config.message_history_path).exists():
            try:
                with open(self.config.message_history_path, 'r', encoding='utf-8') as f:
                    self.message_history = json.load(f)
            except Exception:
                self.message_history = []
        else:
            self.message_history = []

    def save_history(self):
        with open(self.config.message_history_path, 'w', encoding='utf-8') as f:
            json.dump(self.message_history, f, indent=4)

    def chat_turn(self):
        self.load_custom_tools()
        system_msg = {"role": "system", "content": self.instructor.get_instruction()}
        
        messages = [system_msg] + self.message_history
        try:
            from ollama import Client
            client = Client(host=self.config.server_url, headers={'Authorization': f'Bearer {self.config.api_token}'})
            
            response_stream = client.chat(
                model=self.config.model_name,
                messages=messages,
                tools=self.get_tools_payload(),
                stream=True
            )
            
            full_content = ""
            tool_calls = []
            is_thinking = False
            buf = ""  # Buffer for cross-chunk tag detection
            
            THINK_OPEN = "<think>"
            THINK_CLOSE = "</think>"
            
            def flush_buf():
                """Flush buffered content, detecting think tags."""
                nonlocal buf, is_thinking
                while buf:
                    if not is_thinking:
                        # Look for <think> in buffer
                        idx = buf.find(THINK_OPEN)
                        if idx != -1:
                            # Flush everything before the tag
                            before = buf[:idx]
                            if before:
                                self.callback({"event": "agent_message_chunk", "content": before})
                            buf = buf[idx + len(THINK_OPEN):]
                            is_thinking = True
                            self.callback({"event": "agent_thought_start"})
                            continue
                        # Check if buffer ends with a partial "<think>" prefix
                        partial = False
                        for i in range(1, len(THINK_OPEN)):
                            if buf.endswith(THINK_OPEN[:i]):
                                # Hold back the partial match
                                safe = buf[:-i]
                                if safe:
                                    self.callback({"event": "agent_message_chunk", "content": safe})
                                buf = buf[-i:]
                                partial = True
                                break
                        if not partial:
                            self.callback({"event": "agent_message_chunk", "content": buf})
                            buf = ""
                        break
                    else:
                        # In thinking mode, look for </think>
                        idx = buf.find(THINK_CLOSE)
                        if idx != -1:
                            before = buf[:idx]
                            if before:
                                self.callback({"event": "agent_thought_chunk", "content": before})
                            self.callback({"event": "agent_thought_end"})
                            buf = buf[idx + len(THINK_CLOSE):]
                            is_thinking = False
                            continue
                        # Check for partial "</think>" prefix
                        partial = False
                        for i in range(1, len(THINK_CLOSE)):
                            if buf.endswith(THINK_CLOSE[:i]):
                                safe = buf[:-i]
                                if safe:
                                    self.callback({"event": "agent_thought_chunk", "content": safe})
                                buf = buf[-i:]
                                partial = True
                                break
                        if not partial:
                            self.callback({"event": "agent_thought_chunk", "content": buf})
                            buf = ""
                        break
            
            for chunk in response_stream:
                # ollama lib returns typed objects, not dicts — use getattr
                msg = getattr(chunk, 'message', None)
                if msg is None:
                    msg = chunk.get("message", {}) if isinstance(chunk, dict) else {}
                
                content = getattr(msg, 'content', None)
                if content is None and isinstance(msg, dict):
                    content = msg.get("content", "")
                content = content or ""
                
                if content:
                    full_content += content
                    buf += content
                    flush_buf()
                
                # Tool calls — typically only in the final chunk
                tc_list = getattr(msg, 'tool_calls', None)
                if tc_list is None and isinstance(msg, dict):
                    tc_list = msg.get("tool_calls")
                if tc_list:
                    for tc in tc_list:
                        if hasattr(tc, 'function'):
                            tool_calls.append({
                                'function': {
                                    'name': tc.function.name,
                                    'arguments': tc.function.arguments
                                }
                            })
                        else:
                            tool_calls.append(tc)
            
            # Flush any remaining buffer
            if buf:
                if is_thinking:
                    self.callback({"event": "agent_thought_chunk", "content": buf})
                    self.callback({"event": "agent_thought_end"})
                else:
                    self.callback({"event": "agent_message_chunk", "content": buf})
                buf = ""

            
            # Reconstruct message for history
            message = {
                'role': 'assistant',
                'content': full_content,
                'tool_calls': tool_calls
            }
        except Exception as e:
            print(f"API Error: {e}")
            self.callback(f"API Error: {e}")
            return False
            
        if not message:
            return False

        # Clean up the history content (remove <think> tags for cleaner history if desired, 
        # but usually it's better to keep them if the model expects them)
        # For now, we append exactly what the model returned.
        self.message_history.append(message)
        self.save_history()

        if tool_calls:
            for tc in tool_calls:
                func_info = tc.get("function", {})
                t_name = func_info.get("name")
                args = func_info.get("arguments", {})
                
                self.callback({"event": "agent_tool_call", "tool": t_name, "args": args})
                
                if t_name in self.tools:
                    tool_func = self.tools[t_name]
                    try:
                        result = str(tool_func(**args))
                    except Exception as e:
                        result = f"Error: {e}"
                    
                    self.callback({"event": "agent_tool_result", "tool": t_name, "result": result})
                    
                    self.message_history.append({
                        "role": "tool",
                        "content": result
                    })
                else:
                    print(f"[Attempted to call unknown tool: {t_name}]")
                    self.message_history.append({
                        "role": "tool",
                        "content": f"System Error: Tool {t_name} not found."
                    })
            self.save_history()
            return True

        return False

    def loop(self):
        session = PromptSession()
        print("Agent is online. Type 'exit' to quit.")
        while True:
            try:
                user_in = session.prompt("agent> ").strip()
                if user_in.lower() in ("exit", "quit"):
                    break
                if not user_in:
                    continue
                
                self.message_history.append({"role": "user", "content": user_in})
                self.save_history()
                
                continue_turn = True
                while continue_turn:
                    continue_turn = self.chat_turn()
            except (KeyboardInterrupt, EOFError):
                break
