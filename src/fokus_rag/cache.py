"""Cache LRU de respostas por consulta normalizada."""
from __future__ import annotations

import hashlib
from collections import OrderedDict

from .retrieval import tokenize


def query_key(query: str) -> str:
    canonical = " ".join(sorted(set(tokenize(query))))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class LRUCache:
    def __init__(self, max_items: int = 256) -> None:
        self.max_items = max_items
        self._data: OrderedDict[str, object] = OrderedDict()

    def get(self, key: str):
        if key not in self._data:
            return None
        self._data.move_to_end(key)
        return self._data[key]

    def put(self, key: str, value: object) -> None:
        self._data[key] = value
        self._data.move_to_end(key)
        while len(self._data) > self.max_items:
            self._data.popitem(last=False)

    def __len__(self) -> int:
        return len(self._data)
