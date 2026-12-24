"""LlamaIndex memory and retriever backed by agent-memory-mini.

Created by Umesh Tharuka Malaviarachchi at Xylos Labs.
Local-first: notes live in a plain JSONL file, no server, no API key.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional

from agent_memory import Memory as AgentMemoryStore
from llama_index.core.llms import ChatMessage
from llama_index.core.memory import BaseMemoryBlock
from llama_index.core.memory.types import BaseMemory
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
from pydantic import Field

_TAG = "llamaindex-chat"


def _store(store: str | Path | None, session: str) -> AgentMemoryStore:
    return AgentMemoryStore(Path(store) if store else None, session=session)


def _recall(memory: AgentMemoryStore, query: str, *, limit: int, semantic: bool, graph: bool) -> list:
    try:
        return memory.recall(query, limit=limit, semantic=semantic, graph=graph)
    except TypeError:
        # agent-memory-mini before graph support (<=0.8.0)
        return memory.recall(query, limit=limit, semantic=semantic)


class AgentMemoryBlock(BaseMemoryBlock[str]):
    """Long-term memory block for llama_index.core.memory.Memory.

    Flushed messages are stored as notes in an agent-memory-mini store.
    On get, relevant notes are recalled (BM25, optional semantic/graph)
    and returned as a context string.
    """

    name: str = Field(default="agent_memory_mini")
    description: str = Field(
        default="Long-term memory backed by agent-memory-mini, local-first."
    )
    store: Optional[str] = Field(default=None, description="Path to the agent-memory-mini store file.")
    session_id: str = Field(default="default")
    limit: int = Field(default=5)
    semantic: bool = Field(default=False)
    graph: bool = Field(default=False)

    async def _aput(self, messages: List[ChatMessage]) -> None:
        memory = _store(self.store, self.session_id)
        for message in messages:
            content = message.content or ""
            if content.strip():
                memory.remember(
                    f"{message.role.value}: {content}",
                    tags=["llamaindex-memory"],
                    session=self.session_id,
                )

    async def _aget(
        self, messages: Optional[List[ChatMessage]] = None, **block_kwargs: Any
    ) -> str:
        query = block_kwargs.get("input") or ""
        if not query and messages:
            for message in reversed(messages):
                if message.content:
                    query = message.content
                    break
        if not query:
            return ""
        memory = _store(self.store, self.session_id)
        notes = _recall(
            memory, query, limit=self.limit, semantic=self.semantic, graph=self.graph
        )
        return "\n".join(note.get("text", "") for note in notes)


class AgentMemory(BaseMemory):
    """Chat memory (BaseMemory) stored in an agent-memory-mini store.

    Each message is one note tagged ``llamaindex-chat`` in the given
    session, so the same store stays readable with the
    ``agent-memory`` CLI.
    """

    store: Optional[str] = Field(default=None)
    session_id: str = Field(default="default")

    @classmethod
    def class_name(cls) -> str:
        return "AgentMemory"

    @classmethod
    def from_defaults(cls, **kwargs: Any) -> "AgentMemory":
        return cls(**kwargs)

    def get(self, input: Optional[str] = None, **kwargs: Any) -> List[ChatMessage]:
        return self.get_all()

    def get_all(self) -> List[ChatMessage]:
        memory = _store(self.store, self.session_id)
        messages = []
        for record in memory.list(session=self.session_id, tag=_TAG):
            try:
                data = json.loads(record["text"])
                messages.append(ChatMessage(role=data["role"], content=data["content"]))
            except (ValueError, KeyError, TypeError):
                continue
        return messages

    def put(self, message: ChatMessage) -> None:
        memory = _store(self.store, self.session_id)
        memory.remember(
            json.dumps({"role": message.role.value, "content": message.content or ""}),
            tags=[_TAG],
            session=self.session_id,
        )

    def set(self, messages: List[ChatMessage]) -> None:
        # Replace this session's chat history with the given messages.
        self.reset()
        for message in messages:
            self.put(message)

    def reset(self) -> None:
        # Delete only this session's llamaindex-chat notes; other
        # notes in the shared store stay untouched.
        memory = _store(self.store, self.session_id)
        for record in memory.list(session=self.session_id, tag=_TAG):
            memory.delete(record["id"])


class AgentMemoryRetriever(BaseRetriever):
    """Retrieve notes by BM25 or semantic recall, fully offline."""

    def __init__(
        self,
        store: str | Path | None = None,
        limit: int = 5,
        semantic: bool = False,
        graph: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._store = store
        self._limit = limit
        self._semantic = semantic
        self._graph = graph

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        memory = _store(self._store, "default")
        notes = _recall(
            memory,
            query_bundle.query_str,
            limit=self._limit,
            semantic=self._semantic,
            graph=self._graph,
        )
        return [
            NodeWithScore(
                node=TextNode(
                    text=note.get("text", ""),
                    metadata={
                        "id": note.get("id"),
                        "session": note.get("session"),
                        "tags": note.get("tags", []),
                    },
                ),
                score=float(note.get("score", 1.0) or 1.0),
            )
            for note in notes
        ]
