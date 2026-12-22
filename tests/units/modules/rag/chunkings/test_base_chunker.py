import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import get_args, get_origin, get_type_hints
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from llama_index.core.schema import NodeRelationship, RelatedNodeInfo, TextNode
from PIL import Image

import modules.rag.chunkings.base as base_mod
from modules.rag.chunkings.base import BaseChunker, ImageTask
from modules.rag.chunkings.schema import DocumentChunk, DocumentMetadata


class ConcreteChunker(BaseChunker):
    """Minimal concrete implementation for testing BaseChunker."""

    def chunk(
        self,
        document_id: UUID,
        path: Path | str | None = None,
        source: str | None = None,
        content_hash: str | None = None,
    ) -> list[DocumentChunk]:
        resolved_source = source or self.source or ""
        return [
            DocumentChunk(
                id=uuid4(),
                document_id=document_id,
                type="text",
                content="sample",
                embed_text="sample",
                metadata=DocumentMetadata(
                    source=resolved_source[:500],
                    content_hash=content_hash,
                ),
            )
        ]


# ---------------------------------------------------------------------------
# Abstract Contract (Sad Paths)
# ---------------------------------------------------------------------------


def test_base_chunker_cannot_be_instantiated_directly():
    with pytest.raises(TypeError):
        BaseChunker()  # type: ignore[abstract]


def test_subclass_missing_chunk_cannot_be_instantiated():
    class MissingChunk(BaseChunker):
        pass

    with pytest.raises(TypeError):
        MissingChunk()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# Initialization (Happy Path & Edge Cases)
# ---------------------------------------------------------------------------


def test_init_defaults_to_none():
    c = ConcreteChunker()
    assert c.path is None
    assert c.source is None


def test_init_does_not_check_path_existence(monkeypatch):
    def fail_exists(self):
        raise AssertionError("Path.exists() must not be called")

    monkeypatch.setattr(Path, "exists", fail_exists)

    c = ConcreteChunker("nonexistent/folder/doc.pdf")
    assert isinstance(c.path, Path)
    assert c.path == Path("nonexistent/folder/doc.pdf")
    assert c.source == str(Path("nonexistent/folder/doc.pdf"))


def test_init_with_path_object():
    p = Path("docs/file.md")
    c = ConcreteChunker(path=p)
    assert isinstance(c.path, Path)
    assert c.path == p
    assert c.source == str(p)


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/files/doc.pdf",
        "http://example.com/files/readme.md",
    ],
)
def test_init_preserves_http_urls_as_str(url):
    c = ConcreteChunker(path=url)
    assert isinstance(c.path, str)
    assert c.path == url
    assert c.source == url


def test_init_explicit_source_overrides_path():
    c = ConcreteChunker(
        path=Path("/tmp/abc123.pdf"),
        source="https://bucket.example.com/original.pdf",
    )
    assert c.path == Path("/tmp/abc123.pdf")
    assert c.source == "https://bucket.example.com/original.pdf"


def test_init_explicit_empty_source_is_preserved():
    c = ConcreteChunker(path=Path("docs/a.md"), source="")
    assert c.source == ""


def test_init_source_without_path():
    c = ConcreteChunker(path=None, source="https://example.com/only-source.pdf")
    assert c.path is None
    assert c.source == "https://example.com/only-source.pdf"


# ---------------------------------------------------------------------------
# Return Type Annotations
# ---------------------------------------------------------------------------


def test_base_chunk_return_type_annotation_matches_concrete_output():
    hints = get_type_hints(BaseChunker.chunk)
    assert hints["document_id"] is UUID
    ret_hint = hints["return"]
    assert get_origin(ret_hint) is list
    assert get_args(ret_hint) == (DocumentChunk,)

    doc_id = uuid4()
    c = ConcreteChunker("docs/sample.md")
    result = c.chunk(document_id=doc_id)

    assert isinstance(result, list)
    assert len(result) == 1
    assert all(isinstance(item, DocumentChunk) for item in result)
    assert result[0].document_id == doc_id


def test_extract_content_hash_priority_and_return_type():
    assert get_type_hints(BaseChunker.extract_content_hash)["return"] is str

    c = ConcreteChunker("docs/sample.md")
    node_with_source = TextNode(
        id_=str(uuid4()),
        text="hello",
        relationships={
            NodeRelationship.SOURCE: RelatedNodeInfo(
                node_id=str(uuid4()), hash="doc-hash-from-llama"
            )
        },
    )

    # 1. Explicit file-level content_hash takes highest precedence
    assert (
        c.extract_content_hash(
            node_with_source,
            {"origin": {"binary_hash": 777}},
            "hello",
            content_hash="file-sha256-hash",
        )
        == "file-sha256-hash"
    )
    # 2. origin.binary_hash
    assert (
        c.extract_content_hash(
            node_with_source, {"origin": {"binary_hash": 777}}, "hello"
        )
        == "777"
    )
    # 3. source_node.hash
    assert (
        c.extract_content_hash(node_with_source, {}, "hello")
        == "doc-hash-from-llama"
    )
    # 4. sha256(content) fallback
    plain_node = TextNode(id_=str(uuid4()), text="hello")
    assert (
        c.extract_content_hash(plain_node, {}, "hello")
        == hashlib.sha256(b"hello").hexdigest()
    )


@pytest.mark.anyio
async def test_describe_image_chunks_uses_create_vlm_client_and_closes_owned_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[SimpleNamespace] = []

    def _fake_create_vlm_client() -> SimpleNamespace:
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=AsyncMock(
                        return_value=SimpleNamespace(
                            choices=[
                                SimpleNamespace(
                                    message=SimpleNamespace(
                                        content="Bar chart showing quarterly revenue growth."
                                    )
                                )
                            ]
                        )
                    )
                )
            ),
            close=AsyncMock(return_value=None),
        )
        created.append(client)
        return client

    monkeypatch.setattr(base_mod, "create_llm_client", _fake_create_vlm_client)

    chunk = DocumentChunk(
        id=uuid4(),
        document_id=uuid4(),
        type="image",
        content="",
        embed_text="",
        metadata=DocumentMetadata(source="report.pdf", path="Revenue"),
    )
    img = Image.new("RGB", (200, 150), color=(40, 100, 200))
    task = ImageTask(chunk=chunk, image=img)

    chunker = ConcreteChunker()
    results = await chunker.describe_image_chunks([task])

    assert len(created) == 1
    assert len(results) == 1
    assert results[0][0].content == "Bar chart showing quarterly revenue growth."
    created[0].close.assert_awaited_once()


@pytest.mark.anyio
async def test_describe_image_chunks_does_not_close_injected_vlm_client() -> None:
    injected = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=AsyncMock(
                    return_value=SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                message=SimpleNamespace(content="Injected VLM description.")
                            )
                        ]
                    )
                )
            )
        ),
        close=AsyncMock(return_value=None),
    )

    chunk = DocumentChunk(
        id=uuid4(),
        document_id=uuid4(),
        type="image",
        content="",
        embed_text="",
        metadata=DocumentMetadata(source="report.pdf"),
    )
    img = Image.new("RGB", (200, 150), color=(40, 100, 200))
    chunker = ConcreteChunker()

    results = await chunker.describe_image_chunks([ImageTask(chunk=chunk, image=img)], vlm_client=injected)

    assert len(results) == 1
    assert results[0][0].content == "Injected VLM description."
    injected.close.assert_not_awaited()
