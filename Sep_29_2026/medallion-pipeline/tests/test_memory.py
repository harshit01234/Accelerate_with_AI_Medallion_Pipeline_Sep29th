"""Memory contract checks and persistence across separate Python processes."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from core import memory


class MemoryTests(unittest.TestCase):
    def test_client_path_and_disabled_embedding_function(self):
        with patch.object(memory.chromadb, "PersistentClient") as client:
            self.assertIs(memory.get_chroma_client(), client.return_value)
            client.assert_called_once_with(path=str(memory.CHROMA_DIR))
        with patch.object(memory, "get_chroma_client") as client:
            memory.get_collection()
            client.return_value.get_or_create_collection.assert_called_once_with(
                name="idamp_memory", embedding_function=None
            )
            memory.get_collection("custom_memory")
            client.return_value.get_or_create_collection.assert_called_with(
                name="custom_memory", embedding_function=None
            )

    def test_upsert_with_and_without_metadata(self):
        with patch.object(memory, "get_collection") as collection:
            memory.store_document("doc-1", "Remember this", {"agent": "bronze"})
            collection.return_value.upsert.assert_called_once_with(
                ids=["doc-1"], documents=["Remember this"],
                embeddings=[[0.0]], metadatas=[{"agent": "bronze"}],
            )
            for metadata in (None, {}):
                memory.store_document("doc-2", "No metadata", metadata)
                collection.return_value.upsert.assert_called_with(
                    ids=["doc-2"], documents=["No metadata"], embeddings=[[0.0]],
                )

    def test_query_uses_get_and_normalizes_metadata(self):
        with patch.object(memory, "get_collection") as collection:
            collection.return_value.get.return_value = {
                "ids": ["doc-1", "doc-2"], "documents": ["First", "Second"],
                "metadatas": [{"agent": "bronze"}, None],
            }
            self.assertEqual(memory.query_memory("unused", 2), [
                {"id": "doc-1", "document": "First", "metadata": {"agent": "bronze"}},
                {"id": "doc-2", "document": "Second", "metadata": {}},
            ])
            collection.return_value.get.assert_called_once_with(
                limit=2, include=["documents", "metadatas"]
            )
            collection.return_value.query.assert_not_called()
            memory.query_memory("different text")
            collection.return_value.get.assert_called_with(
                limit=5, include=["documents", "metadatas"]
            )

    def test_empty_collection_and_nonpositive_limit(self):
        with patch.object(memory, "get_collection") as collection:
            collection.return_value.get.return_value = {
                "ids": [], "documents": [], "metadatas": [],
            }
            self.assertEqual(memory.query_memory("anything"), [])
            collection.reset_mock()
            for limit in (0, -1):
                self.assertEqual(memory.query_memory("anything", limit), [])
            collection.assert_not_called()

    def test_storage_and_retrieval_errors_are_suppressed(self):
        with patch.object(memory, "get_collection", side_effect=RuntimeError("Unavailable")):
            self.assertIsNone(memory.store_document("doc", "text"))
            self.assertEqual(memory.query_memory("text"), [])
        with patch.object(memory, "get_collection") as collection:
            collection.return_value.upsert.side_effect = RuntimeError("Write failed")
            collection.return_value.get.side_effect = RuntimeError("Read failed")
            self.assertIsNone(memory.store_document("doc", "text"))
            self.assertEqual(memory.query_memory("text"), [])

    def test_persistence_and_upsert_across_processes(self):
        setup = (
            "import json, sys; from pathlib import Path; from core import memory; "
            "memory.CHROMA_DIR = Path(sys.argv[1]); "
        )
        write = setup + (
            "memory.store_document('doc-1', 'Original', {'agent': 'bronze'}); "
            "memory.store_document('doc-1', 'Updated', {'agent': 'silver'}); "
            "memory.store_document('doc-2', 'No metadata'); "
            "assert memory.get_collection().count() == 2"
        )
        read = setup + "print(json.dumps(memory.query_memory('ignored')))"
        with TemporaryDirectory() as directory:
            for script in (write, read):
                result = subprocess.run(
                    [sys.executable, "-c", script, directory],
                    cwd=Path(__file__).resolve().parents[1],
                    capture_output=True, text=True, timeout=90, check=True,
                )
            entries = {entry["id"]: entry for entry in json.loads(result.stdout)}
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries["doc-1"]["document"], "Updated")
        self.assertEqual(entries["doc-1"]["metadata"], {"agent": "silver"})
        self.assertEqual(entries["doc-2"]["metadata"], {})