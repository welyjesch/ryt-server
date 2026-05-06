# Ryt Server

> [!WARNING]
> **EXPERIMENTAL**: This project is in an early stage of development. Use at your own risk.

Ryt Server is a WebSocket-based middleware server designed to bridge the gap between local project workspaces and the [Ollama](https://ollama.com/) server. It enables agentic coding capabilities by providing a stateful environment where an AI agent can interact with your files, execute tools, and maintain context over time.

## Key Features

- **Ollama Middleware**: Acts as a gateway to Ollama, providing a structured streaming protocol for agent interactions.
- **WebSocket Communication**: High-performance, full-duplex communication with CLI clients.
- **Stateful Workspaces**: Manages isolated project directories on the server, tracking file changes and history.
- **Integrated Search (RAG)**: Built-in indexing and full-text search powered by Tantivy for efficient context retrieval.
- **Streaming Protocol**: Supports real-time streaming of internal "thoughts" and final agent messages.
- **Tool Execution Framework**: A robust system for the agent to execute file operations, searches, and other technical tasks.

## Architecture

Ryt Server sits between your CLI and an Ollama instance:
`CLI <-> Ryt Server (WebSocket) <-> Ollama (HTTP API)`

It transforms the raw Ollama responses into a rich event stream while maintaining a local mirror of your project files for the agent to work on.

## Installation & Usage

1. Ensure [Ollama](https://ollama.com/) is installed and running.
2. Configure the server environment:
   - `SERVER_URL`: URL of your Ollama server (default: `http://localhost:11434`)
   - `MODEL_NAME`: The Ollama model to use (default: `gemma4:31b-cloud`)
3. Run the server using `uv`:

```bash
uv run run_server.py
```

The server will listen on port `8000` by default.

## Synchronization

The server implements a bidirectional synchronization protocol. Upon connection, it ensures that the server workspace matches the client's local state. After every agent operation, any changes made by the agent are automatically pushed back to the client.

## Security Disclaimer

This server provides the agent with the ability to read and modify files within the specified workspace. Ensure that you only run the server in trusted environments and on projects where you are comfortable with automated file modifications.
