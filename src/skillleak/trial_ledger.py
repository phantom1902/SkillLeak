"""Record the finite, predefined baseline candidates in a local JSON ledger."""
from pathlib import Path
from types import SimpleNamespace
import json


class Study:
    def __init__(self, storage):
        self.storage = Path(storage)
        self.rows = json.loads(self.storage.read_text("utf8")) if self.storage.exists() else []

    @property
    def trials(self):
        return [SimpleNamespace(**row) for row in self.rows]

    def ask(self, params):
        number = len(self.rows)
        self.rows.append(dict(params=params, value=None, state="running"))
        self._save()
        return number

    def tell(self, number, value=None, state="complete"):
        self.rows[number].update(value=value, state=state)
        self._save()

    def _save(self):
        self.storage.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.storage.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.rows, indent=2) + "\n", encoding="utf8")
        temporary.replace(self.storage)


def create_study(direction, storage, seed):
    if direction != "maximize":
        raise ValueError("Baseline selection maximizes validation macro-F1.")
    return Study(storage)
