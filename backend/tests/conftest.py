"""Test setup: route tests run without real keys, network or AI models."""
import sys
import types
from pathlib import Path

import pytest
from flask import Flask

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# These modules connect to outside services as soon as they are imported.
STUBBED = {
    "upload_pdf": "process_pdf",
    "process_pdf_for_quiz": "process_pdf_for_quiz",
    "QA_ANSWER": "generate_and_save_mcqs",
    "matching_q_a": "evaluate_and_save_quiz",
}
for module_name, function_name in STUBBED.items():
    module = types.ModuleType(module_name)
    setattr(module, function_name, None)
    sys.modules[module_name] = module


class FakeQuery:
    def __init__(self, rows):
        self.rows = rows
        self.changes = None
        self.filters = []
        self.sort = None
        self.count = None

    def select(self, *_):
        return self

    def update(self, changes):
        self.changes = changes
        return self

    def eq(self, column, value):
        self.filters.append(lambda row: row.get(column) == value)
        return self

    def lt(self, column, value):
        self.filters.append(lambda row: row[column] < value)
        return self

    def in_(self, column, values):
        self.filters.append(lambda row: row[column] in values)
        return self

    def order(self, column, desc=False):
        self.sort = (column, desc)
        return self

    def limit(self, count):
        self.count = count
        return self

    def execute(self):
        matches = [r for r in self.rows if all(f(r) for f in self.filters)]
        if self.changes:
            for row in matches:
                row.update(self.changes)
        if self.sort:
            column, desc = self.sort
            matches.sort(key=lambda r: r.get(column, ""), reverse=desc)
        return types.SimpleNamespace(data=[dict(r) for r in matches[: self.count]])


class FakeSupabase:
    def __init__(self):
        self.tables = {}

    def table(self, name):
        return FakeQuery(self.tables.setdefault(name, []))


@pytest.fixture
def supabase():
    return FakeSupabase()


@pytest.fixture
def client(supabase, tmp_path):
    from routes.file_routes import file_bp
    from routes.quiz_routes import quiz_bp

    app = Flask(__name__)
    app.config.update(
        supabase=supabase,
        GEMINI_API_KEY="test",
        UPLOAD_FOLDER=str(tmp_path / "uploads"),
        MAX_CONTENT_LENGTH=5 * 1024 * 1024,
        allowed_file=lambda name: name.lower().endswith(".pdf"),
    )
    app.register_blueprint(file_bp)
    app.register_blueprint(quiz_bp)
    return app.test_client()
