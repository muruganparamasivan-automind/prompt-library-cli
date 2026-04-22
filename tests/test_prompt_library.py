"""Tests for Prompt Library CLI"""
import pytest, json, os, tempfile, uuid
from src.storage.store import PromptStore, Prompt


@pytest.fixture
def tmp_store():
    """Fresh store for each test."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    os.environ["PROMPT_LIB_DB"] = path
    store = PromptStore(db_path=path)
    yield store
    os.unlink(path)


class TestPromptStore:
    def test_save_and_get(self, tmp_store):
        p = Prompt(name="Test Prompt", content="Hello {{name}}, how are you?",
                   description="A test prompt", tags=["test"], category="general")
        saved = tmp_store.save(p)
        retrieved = tmp_store.get(saved.slug)
        assert retrieved is not None
        assert retrieved.name == "Test Prompt"
        assert retrieved.content == "Hello {{name}}, how are you?"

    def test_variable_extraction(self, tmp_store):
        p = Prompt(name="Variables Test", content="Hello {{name}}! Today is {{day}}. {{greeting}}!")
        assert set(p.variables) == {"name", "day", "greeting"}

    def test_render_with_variables(self, tmp_store):
        p = Prompt(name="Render Test", content="Hello {{name}}! You are {{age}} years old.")
        content, system = p.render({"name": "Alice", "age": "30"})
        assert content == "Hello Alice! You are 30 years old."
        assert "{{name}}" not in content

    def test_version_history(self, tmp_store):
        p = Prompt(name="Versioned", slug="versioned-prompt", content="Version 1")
        tmp_store.save(p, "Initial version")
        p.content = "Version 2"
        p.version = "1.0.1"
        tmp_store.save(p, "Updated content")
        versions = tmp_store.get_versions("versioned-prompt")
        assert len(versions) >= 1

    def test_soft_delete(self, tmp_store):
        p = Prompt(name="To Delete", content="Content to delete")
        tmp_store.save(p)
        tmp_store.delete(p.slug, hard=False)
        result = tmp_store.get(p.slug)
        assert result is not None
        assert result.is_active is False

    def test_hard_delete(self, tmp_store):
        p = Prompt(name="To Hard Delete", slug="hard-delete-test", content="Content")
        tmp_store.save(p)
        tmp_store.delete("hard-delete-test", hard=True)
        result = tmp_store.get("hard-delete-test")
        assert result is None

    def test_list_by_category(self, tmp_store):
        for cat in ["coding", "writing", "coding"]:
            tmp_store.save(Prompt(name=f"Prompt {cat} {uuid.uuid4().hex[:4]}",
                                  content="content", category=cat))
        coding = tmp_store.list(category="coding")
        writing = tmp_store.list(category="writing")
        assert len(coding) == 2
        assert len(writing) == 1

    def test_search(self, tmp_store):
        tmp_store.save(Prompt(name="Python Helper", content="Help with Python code", description="Python coding assistant"))
        tmp_store.save(Prompt(name="SQL Writer", content="Write SQL queries"))
        results = tmp_store.list(search="Python")
        assert len(results) >= 1
        assert any("Python" in r.name or "Python" in r.content for r in results)

    def test_record_run(self, tmp_store):
        p = Prompt(name="Tracked", content="Track me")
        saved = tmp_store.save(p)
        run_id = tmp_store.record_run(
            saved.id, "claude-opus-4-5", {}, "Track me",
            "Response here", 1200, 50, 100, 0.001, score=8.5
        )
        assert run_id
        runs = tmp_store.get_runs(saved.id)
        assert len(runs) == 1
        assert runs[0]["model"] == "claude-opus-4-5"
        assert runs[0]["score"] == 8.5

    def test_export_import(self, tmp_store):
        for i in range(3):
            tmp_store.save(Prompt(name=f"Exported {i}", content=f"Content {i}"))

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
            export_path = f.name

        count = tmp_store.export_all(export_path)
        assert count == 3

        new_store = PromptStore(db_path=tmp_store.db_path + ".import.db")
        imported = new_store.import_file(export_path)
        assert imported == 3
        os.unlink(export_path)

    def test_version_bump(self):
        p = Prompt(name="Test", content="content", version="1.2.3")
        assert p.bump_version("patch") == "1.2.4"
        assert p.bump_version("minor") == "1.3.0"
        assert p.bump_version("major") == "2.0.0"

    def test_content_hash_generated(self):
        p = Prompt(name="Hash Test", content="This content gets hashed")
        assert p.content_hash != ""
        assert len(p.content_hash) == 16

    def test_slug_auto_generated(self):
        p = Prompt(name="My Cool Prompt 123!")
        assert p.slug == "my-cool-prompt-123-"

    def test_stats(self, tmp_store):
        p = Prompt(name="Stats Test", content="content")
        saved = tmp_store.save(p)
        for i in range(3):
            tmp_store.record_run(saved.id, "gpt-4o", {}, "content",
                                f"Response {i}", 1000 + i*100, 50, 100, 0.001, score=float(7+i))
        stats = tmp_store.get_stats(saved.id)
        assert stats["runs"] == 3
        assert stats["avg_score"] is not None
        assert stats["total_cost"] > 0


class TestModelConfigs:
    def test_all_providers_present(self):
        from src.runners.runner import MODEL_CONFIGS
        providers = {cfg["provider"] for cfg in MODEL_CONFIGS.values()}
        assert "anthropic" in providers
        assert "openai" in providers
        assert "google" in providers
        assert "ollama" in providers

    def test_cost_estimation(self):
        from src.runners.runner import estimate_cost
        cost = estimate_cost("claude-opus-4-5", 1000, 500)
        expected = (1000 * 15.00 + 500 * 75.00) / 1_000_000
        assert abs(cost - expected) < 0.0000001

    def test_zero_cost_for_ollama(self):
        from src.runners.runner import estimate_cost
        cost = estimate_cost("ollama/llama3.2", 10000, 5000)
        assert cost == 0.0
