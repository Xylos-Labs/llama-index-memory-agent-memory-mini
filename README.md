# LlamaIndex Memory Integration: agent-memory-mini

Created by **Umesh Tharuka Malaviarachchi** at **Xylos Labs**.

Local-first long-term memory for LlamaIndex agents, backed by
[agent-memory-mini](https://github.com/Xylos-Labs/agent-memory-mini).
Notes live in a plain JSONL file on your machine. No server, no API
key, no embeddings service required - recall is BM25 by default, with
optional offline semantic and graph expansion.

## Installation

```bash
pip install llama-index-memory-agent-memory-mini
```

## Memory block (long-term memory)

```python
from llama_index.core.memory import Memory
from llama_index.memory.agent_memory_mini import AgentMemoryBlock

memory = Memory.from_defaults(
    session_id="my-agent",
    memory_blocks=[AgentMemoryBlock(store="memory.jsonl", session_id="my-agent")],
)
```

Flushed messages are stored as notes; relevant notes are recalled
into context on the next turn. The same store is readable with the
`agent-memory` CLI.

## Chat memory

```python
from llama_index.memory.agent_memory_mini import AgentMemory

memory = AgentMemory.from_defaults(store="memory.jsonl", session_id="chat-1")
```

`reset()` deletes this session's `llamaindex-chat` notes only; other
notes in the store stay. Or start a
new `session_id` for a fresh history.

## Retriever

```python
from llama_index.memory.agent_memory_mini import AgentMemoryRetriever

retriever = AgentMemoryRetriever(store="memory.jsonl", limit=5)
nodes = retriever.retrieve("login policy")
```

## License

MIT, Xylos Labs.
