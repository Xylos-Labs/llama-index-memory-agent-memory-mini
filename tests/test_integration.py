import asyncio

from llama_index.core.llms import ChatMessage
from llama_index.memory.agent_memory_mini import (
    AgentMemory,
    AgentMemoryBlock,
    AgentMemoryRetriever,
)


def test_chat_memory_roundtrip(tmp_path):
    store = str(tmp_path / "memory.jsonl")
    memory = AgentMemory.from_defaults(store=store, session_id="s1")
    memory.put(ChatMessage(role="user", content="hello"))
    memory.put(ChatMessage(role="assistant", content="hi there"))
    messages = memory.get_all()
    assert [m.content for m in messages] == ["hello", "hi there"]
    other = AgentMemory.from_defaults(store=store, session_id="s2")
    assert other.get_all() == []


def test_memory_block_put_and_get(tmp_path):
    store = str(tmp_path / "memory.jsonl")
    block = AgentMemoryBlock(store=store, session_id="s1")
    asyncio.run(
        block.aput([ChatMessage(role="user", content="the login limit is 3 attempts")])
    )
    context = asyncio.run(
        block.aget([ChatMessage(role="user", content="login limit")])
    )
    assert "3 attempts" in context


def test_retriever(tmp_path):
    store = str(tmp_path / "memory.jsonl")
    memory = AgentMemory.from_defaults(store=store, session_id="s1")
    from agent_memory import Memory

    Memory(store).remember("deploy on friday is banned", tags=["policy"])
    nodes = AgentMemoryRetriever(store=store).retrieve("deploy friday")
    assert nodes
    assert "friday" in nodes[0].node.get_content()
    assert nodes[0].node.metadata["tags"] == ["policy"]
