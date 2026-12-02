"""Database layer for DataPilot.
Supports real MongoDB (via Motor) when available, and automatically falls back
to an in-memory async store when MongoDB is offline or unconfigured.
"""

import asyncio
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

logger = logging.getLogger(__name__)

MONGO_URL = os.environ.get("MONGO_URL", "mongodb://localhost:27017")
DB_NAME = os.environ.get("DB_NAME", "datapilot")


class InMemoryCursor:
    def __init__(self, items: List[Dict[str, Any]]):
        self._items = items
        self._limit_val: Optional[int] = None
        self._sort_key: Optional[str] = None
        self._sort_desc: bool = False

    def sort(self, key_or_list: Any, direction: int = 1) -> "InMemoryCursor":
        if isinstance(key_or_list, list) and key_or_list:
            key, direction = key_or_list[0]
            self._sort_key = key
            self._sort_desc = direction < 0
        elif isinstance(key_or_list, str):
            self._sort_key = key_or_list
            self._sort_desc = direction < 0
        return self

    def limit(self, count: int) -> "InMemoryCursor":
        self._limit_val = count
        return self

    async def to_list(self, length: Optional[int] = None) -> List[Dict[str, Any]]:
        items = list(self._items)
        if self._sort_key:
            items.sort(
                key=lambda x: (x.get(self._sort_key) is None, x.get(self._sort_key, "")),
                reverse=self._sort_desc,
            )
        lim = self._limit_val if self._limit_val is not None else length
        if lim is not None:
            items = items[:lim]
        return items

    def __aiter__(self):
        self._iter = iter(self._items)
        return self

    async def __anext__(self):
        try:
            return next(self._iter)
        except StopIteration:
            raise StopAsyncIteration


class InMemoryCollection:
    def __init__(self, name: str):
        self.name = name
        self._storage: List[Dict[str, Any]] = []

    def _matches(self, doc: Dict[str, Any], query: Dict[str, Any]) -> bool:
        for k, v in query.items():
            if k == "_id":
                if str(doc.get("_id", doc.get("id"))) != str(v):
                    return False
            elif doc.get(k) != v:
                return False
        return True

    async def insert_one(self, doc: Dict[str, Any]) -> Any:
        copied = dict(doc)
        if "id" not in copied and "_id" not in copied:
            import uuid
            copied["id"] = str(uuid.uuid4())
        self._storage.append(copied)
        class InsertResult:
            inserted_id = copied.get("_id") or copied.get("id")
        return InsertResult()

    async def find_one(self, query: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        query = query or {}
        for doc in self._storage:
            if self._matches(doc, query):
                return dict(doc)
        return None

    def find(self, query: Optional[Dict[str, Any]] = None) -> InMemoryCursor:
        query = query or {}
        matches = [dict(doc) for doc in self._storage if self._matches(doc, query)]
        return InMemoryCursor(matches)

    async def update_one(self, query: Dict[str, Any], update: Dict[str, Any], upsert: bool = False) -> Any:
        set_vals = update.get("$set", update)
        for doc in self._storage:
            if self._matches(doc, query):
                doc.update(set_vals)
                return True
        if upsert:
            new_doc = dict(query)
            new_doc.update(set_vals)
            self._storage.append(new_doc)
            return True
        return False

    async def delete_one(self, query: Dict[str, Any]) -> Any:
        for idx, doc in enumerate(self._storage):
            if self._matches(doc, query):
                del self._storage[idx]
                return True
        return False

    async def count_documents(self, query: Optional[Dict[str, Any]] = None) -> int:
        query = query or {}
        return sum(1 for doc in self._storage if self._matches(doc, query))

    async def create_indexes(self, models: Any) -> None:
        pass


class InMemoryDatabase:
    def __init__(self):
        self._collections: Dict[str, InMemoryCollection] = {}

    def __getitem__(self, item: str) -> InMemoryCollection:
        if item not in self._collections:
            self._collections[item] = InMemoryCollection(item)
        return self._collections[item]

    def __getattr__(self, item: str) -> InMemoryCollection:
        return self[item]


# Database initialization: InMemoryDatabase by default, or Motor if explicitly configured
_real_mongo_available = False
client = None

if os.environ.get("USE_REAL_MONGO") == "true" and os.environ.get("MONGO_URL"):
    try:
        from motor.motor_asyncio import AsyncIOMotorClient
        client = AsyncIOMotorClient(os.environ["MONGO_URL"], serverSelectionTimeoutMS=500)
        _real_mongo_available = True
    except Exception as e:
        logger.info("Motor client init skipped: %s", e)

_fallback_db = InMemoryDatabase()

if _real_mongo_available and client:
    db = client[DB_NAME]
else:
    db = _fallback_db


async def ensure_indexes() -> None:
    if not _real_mongo_available or not client:
        return
    try:
        from pymongo import ASCENDING, DESCENDING, IndexModel
        indexes = {
            "status_checks": [IndexModel([("timestamp", DESCENDING)], name="timestamp_desc")],
            "dataset_profiles": [IndexModel([("id", ASCENDING)], name="id", unique=True)],
            "users": [IndexModel([("email", ASCENDING)], name="email", unique=True)],
        }
        for collection, models in indexes.items():
            for model in models:
                try:
                    await db[collection].create_indexes([model])
                except Exception as exc:
                    logger.debug("Index creation skipped for %s: %s", collection, exc)
    except Exception as exc:
        logger.debug("ensure_indexes skipped: %s", exc)
