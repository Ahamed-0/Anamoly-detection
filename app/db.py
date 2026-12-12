"""Firebase Cloud Firestore client, in-memory test backend, and domain models."""

from __future__ import annotations

import copy
import os
import threading
import uuid
from collections.abc import Generator, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import firebase_admin
from firebase_admin import credentials, firestore
from google.cloud.firestore_v1 import FieldFilter

from app.config import Settings, get_settings

DbClient = Any


def utcnow() -> datetime:
    """Return current UTC timestamp."""
    return datetime.now(UTC)


def to_utc_datetime(value: Any) -> datetime:
    """Normalize a Firestore timestamp or ISO string to a UTC-aware datetime."""
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value)
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    raise TypeError(f"Expected datetime or ISO string, got {type(value)!r}")


# ---------------------------------------------------------------------------
# Domain Models (preserve exact attributes expected by schemas & templates)
# ---------------------------------------------------------------------------


@dataclass
class Metric:
    """Registered time-series metric definition."""

    metric_id: int
    name: str
    unit: str = ""
    granularity_minutes: int = 60
    created_at: datetime = field(default_factory=utcnow)


@dataclass
class Reading:
    """Time-series observation point."""

    metric_id: int
    time: datetime
    value: float


@dataclass
class Baseline:
    """Learned seasonal baseline per (metric_id, weekday, hour)."""

    metric_id: int
    weekday: int
    hour: int
    median: float
    mad: float
    n_samples: int
    updated_at: datetime = field(default_factory=utcnow)


@dataclass
class Threshold:
    """Per-metric detection sensitivity parameters."""

    metric_id: int
    k_multiplier: float = 3.5
    min_duration_points: int = 1
    updated_at: datetime = field(default_factory=utcnow)


@dataclass
class Anomaly:
    """Detected anomaly incident."""

    anomaly_id: int
    metric_id: int
    start_time: datetime
    end_time: datetime
    observed: float | None
    expected: float | None
    deviation_pct: float | None
    score: float
    severity: str
    detectors: list[str]
    kind: str
    explanation: str
    narrative: str | None = None
    status: str = "open"
    created_at: datetime = field(default_factory=utcnow)


@dataclass
class Feedback:
    """User feedback history for detected anomalies."""

    feedback_id: int
    anomaly_id: int
    label: str
    comment: str = ""
    created_at: datetime = field(default_factory=utcnow)


@dataclass
class SuppressedSlot:
    """Weekday-hour slots suppressed due to repeated false positives."""

    metric_id: int
    weekday: int
    hour: int
    reason: str
    created_at: datetime = field(default_factory=utcnow)


@dataclass
class ThresholdLog:
    """Audit log of adaptive k_multiplier updates."""

    log_id: int
    metric_id: int
    old_k: float
    new_k: float
    reason: str
    created_at: datetime = field(default_factory=utcnow)


@dataclass
class Forecast:
    """Holt-Winters 24-hour forecast points and confidence bounds."""

    metric_id: int
    time: datetime
    yhat: float
    lower: float
    upper: float


# ---------------------------------------------------------------------------
# In-Memory Cloud Firestore Emulation (for offline pytest & demo)
# ---------------------------------------------------------------------------


def _deep_merge(target: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge nested dictionaries like Firestore set(..., merge=True)."""
    merged = copy.deepcopy(target)
    for key, val in updates.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _normalize_cmp(value: Any) -> Any:
    """Normalize datetimes for reliable comparisons in-memory."""
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    return value


def _matches_filter(doc_data: dict[str, Any], field_path: str, op: str, target: Any) -> bool:
    """Evaluate a single Firestore filter condition against a document dict."""
    parts = field_path.split(".")
    curr: Any = doc_data
    for part in parts:
        if not isinstance(curr, dict) or part not in curr:
            curr = None
            break
        curr = curr[part]

    lhs = _normalize_cmp(curr)
    rhs = _normalize_cmp(target)

    if op == "==":
        return bool(lhs == rhs)
    if op == "!=":
        return bool(lhs != rhs)
    if op == "in":
        if not isinstance(rhs, (list, tuple, set)):
            return False
        return lhs in [_normalize_cmp(v) for v in rhs]
    if op == "not-in":
        if not isinstance(rhs, (list, tuple, set)):
            return True
        return lhs not in [_normalize_cmp(v) for v in rhs]

    if lhs is None or rhs is None:
        return False
    if op == "<":
        return bool(lhs < rhs)
    if op == "<=":
        return bool(lhs <= rhs)
    if op == ">":
        return bool(lhs > rhs)
    if op == ">=":
        return bool(lhs >= rhs)
    raise ValueError(f"Unsupported Firestore filter operator: {op!r}")


class InMemoryDocumentSnapshot:
    """In-memory equivalent of Firestore DocumentSnapshot."""

    def __init__(
        self,
        doc_id: str,
        reference: InMemoryDocumentReference,
        data: dict[str, Any] | None,
    ) -> None:
        self.id = doc_id
        self.reference = reference
        self._data = copy.deepcopy(data) if data is not None else None

    @property
    def exists(self) -> bool:
        """Return True if the document exists."""
        return self._data is not None

    def to_dict(self) -> dict[str, Any] | None:
        """Return a deep copy of document fields or None."""
        return copy.deepcopy(self._data) if self._data is not None else None

    def get(self, field_path: str) -> Any:
        """Fetch a top-level or dotted field from the snapshot."""
        if self._data is None:
            return None
        curr: Any = self._data
        for part in field_path.split("."):
            if not isinstance(curr, dict) or part not in curr:
                return None
            curr = curr[part]
        return copy.deepcopy(curr)


class InMemoryQuery:
    """In-memory equivalent of Firestore Query."""

    def __init__(
        self,
        store: InMemoryFirestoreClient,
        collection_path: str,
        filters: list[tuple[str, str, Any]] | None = None,
        orders: list[tuple[str, str]] | None = None,
        limit_n: int | None = None,
    ) -> None:
        self._store = store
        self._collection_path = collection_path
        self._filters: list[tuple[str, str, Any]] = list(filters or [])
        self._orders: list[tuple[str, str]] = list(orders or [])
        self._limit_n = limit_n

    def where(
        self,
        field_path: str | None = None,
        op_string: str | None = None,
        value: Any = None,
        *,
        filter: Any = None,
    ) -> InMemoryQuery:
        """Return a narrowed query matching the given filter."""
        next_filters = list(self._filters)
        if filter is not None:
            next_filters.append((filter.field_path, filter.op_string, filter.value))
        elif field_path is not None and op_string is not None:
            next_filters.append((field_path, op_string, value))
        else:
            raise ValueError("where() requires either filter=FieldFilter or (field, op, value).")
        return InMemoryQuery(
            store=self._store,
            collection_path=self._collection_path,
            filters=next_filters,
            orders=self._orders,
            limit_n=self._limit_n,
        )

    def order_by(self, field_path: str, direction: str = "ASCENDING") -> InMemoryQuery:
        """Return a query sorted by field_path."""
        next_orders = list(self._orders)
        next_orders.append((field_path, str(direction).upper()))
        return InMemoryQuery(
            store=self._store,
            collection_path=self._collection_path,
            filters=self._filters,
            orders=next_orders,
            limit_n=self._limit_n,
        )

    def limit(self, count: int) -> InMemoryQuery:
        """Return a query capped at count results."""
        return InMemoryQuery(
            store=self._store,
            collection_path=self._collection_path,
            filters=self._filters,
            orders=self._orders,
            limit_n=int(count),
        )

    def stream(self) -> Iterator[InMemoryDocumentSnapshot]:
        """Yield matching document snapshots."""
        return iter(self.get())

    def get(self) -> list[InMemoryDocumentSnapshot]:
        """Materialize matching document snapshots."""
        docs = self._store._list_collection_docs(self._collection_path)
        matched: list[tuple[str, dict[str, Any]]] = []
        for doc_id, data in docs:
            if all(_matches_filter(data, fp, op, val) for fp, op, val in self._filters):
                matched.append((doc_id, data))

        for field_path, direction in reversed(self._orders):
            reverse = direction == "DESCENDING"
            matched.sort(
                key=lambda item: (
                    _normalize_cmp(item[1].get(field_path)) is None,
                    _normalize_cmp(item[1].get(field_path)),
                ),
                reverse=reverse,
            )

        if self._limit_n is not None:
            matched = matched[: self._limit_n]

        col_ref = InMemoryCollectionReference(self._store, self._collection_path)
        return [
            InMemoryDocumentSnapshot(doc_id, col_ref.document(doc_id), data)
            for doc_id, data in matched
        ]


class InMemoryCollectionReference(InMemoryQuery):
    """In-memory equivalent of Firestore CollectionReference."""

    def __init__(self, store: InMemoryFirestoreClient, collection_path: str) -> None:
        super().__init__(store=store, collection_path=collection_path)

    @property
    def id(self) -> str:
        """Return collection name."""
        return self._collection_path.rsplit("/", 1)[-1]

    @property
    def path(self) -> str:
        """Return full collection path."""
        return self._collection_path

    def document(self, document_id: str | None = None) -> InMemoryDocumentReference:
        """Return a document reference inside this collection."""
        doc_id = document_id if document_id is not None else uuid.uuid4().hex
        return InMemoryDocumentReference(self._store, f"{self._collection_path}/{doc_id}")


class InMemoryDocumentReference:
    """In-memory equivalent of Firestore DocumentReference."""

    def __init__(self, store: InMemoryFirestoreClient, doc_path: str) -> None:
        self._store = store
        self._doc_path = doc_path

    @property
    def id(self) -> str:
        """Return document ID."""
        return self._doc_path.rsplit("/", 1)[-1]

    @property
    def path(self) -> str:
        """Return full document path."""
        return self._doc_path

    def collection(self, name: str) -> InMemoryCollectionReference:
        """Return a subcollection under this document."""
        return InMemoryCollectionReference(self._store, f"{self._doc_path}/{name}")

    def get(self) -> InMemoryDocumentSnapshot:
        """Read current document snapshot."""
        data = self._store._get_doc(self._doc_path)
        return InMemoryDocumentSnapshot(self.id, self, data)

    def set(self, document_data: dict[str, Any], merge: bool = False) -> None:
        """Create or overwrite (or merge) this document."""
        self._store._set_doc(self._doc_path, document_data, merge=merge)

    def update(self, field_updates: dict[str, Any]) -> None:
        """Update specific fields on an existing document."""
        self._store._update_doc(self._doc_path, field_updates)

    def delete(self) -> None:
        """Delete this document."""
        self._store._delete_doc(self._doc_path)


class InMemoryWriteBatch:
    """In-memory equivalent of Firestore WriteBatch."""

    def __init__(self, store: InMemoryFirestoreClient) -> None:
        self._store = store
        self._ops: list[tuple[str, InMemoryDocumentReference, dict[str, Any], bool]] = []

    def set(
        self,
        reference: InMemoryDocumentReference,
        document_data: dict[str, Any],
        merge: bool = False,
    ) -> None:
        """Queue a set operation."""
        self._ops.append(("set", reference, copy.deepcopy(document_data), merge))

    def update(
        self,
        reference: InMemoryDocumentReference,
        field_updates: dict[str, Any],
    ) -> None:
        """Queue an update operation."""
        self._ops.append(("update", reference, copy.deepcopy(field_updates), False))

    def delete(self, reference: InMemoryDocumentReference) -> None:
        """Queue a delete operation."""
        self._ops.append(("delete", reference, {}, False))

    def commit(self) -> None:
        """Execute all queued operations atomically."""
        with self._store._lock:
            for op, ref, data, merge in self._ops:
                if op == "set":
                    self._store._set_doc_unlocked(ref.path, data, merge=merge)
                elif op == "update":
                    self._store._update_doc_unlocked(ref.path, data)
                elif op == "delete":
                    self._store._delete_doc_unlocked(ref.path)
        self._ops.clear()


class InMemoryFirestoreClient:
    """Thread-safe in-memory Cloud Firestore client for offline tests and demos."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._collections: dict[str, dict[str, dict[str, Any]]] = {}

    def collection(self, collection_path: str) -> InMemoryCollectionReference:
        """Return a top-level collection reference."""
        return InMemoryCollectionReference(self, collection_path)

    def batch(self) -> InMemoryWriteBatch:
        """Create a new write batch."""
        return InMemoryWriteBatch(self)

    def _split_path(self, doc_path: str) -> tuple[str, str]:
        col_path, doc_id = doc_path.rsplit("/", 1)
        return col_path, doc_id

    def _get_doc(self, doc_path: str) -> dict[str, Any] | None:
        col_path, doc_id = self._split_path(doc_path)
        with self._lock:
            col = self._collections.get(col_path, {})
            data = col.get(doc_id)
            return copy.deepcopy(data) if data is not None else None

    def _set_doc_unlocked(self, doc_path: str, data: dict[str, Any], merge: bool) -> None:
        col_path, doc_id = self._split_path(doc_path)
        col = self._collections.setdefault(col_path, {})
        if merge and doc_id in col:
            col[doc_id] = _deep_merge(col[doc_id], data)
        else:
            col[doc_id] = copy.deepcopy(data)

    def _set_doc(self, doc_path: str, data: dict[str, Any], merge: bool) -> None:
        with self._lock:
            self._set_doc_unlocked(doc_path, data, merge=merge)

    def _update_doc_unlocked(self, doc_path: str, updates: dict[str, Any]) -> None:
        col_path, doc_id = self._split_path(doc_path)
        col = self._collections.get(col_path)
        if col is None or doc_id not in col:
            raise KeyError(f"Document {doc_path!r} does not exist.")
        col[doc_id] = _deep_merge(col[doc_id], updates)

    def _update_doc(self, doc_path: str, updates: dict[str, Any]) -> None:
        with self._lock:
            self._update_doc_unlocked(doc_path, updates)

    def _delete_doc_unlocked(self, doc_path: str) -> None:
        col_path, doc_id = self._split_path(doc_path)
        col = self._collections.get(col_path)
        if col is not None:
            col.pop(doc_id, None)

    def _delete_doc(self, doc_path: str) -> None:
        with self._lock:
            self._delete_doc_unlocked(doc_path)

    def _list_collection_docs(self, col_path: str) -> list[tuple[str, dict[str, Any]]]:
        with self._lock:
            col = self._collections.get(col_path, {})
            return [(doc_id, copy.deepcopy(data)) for doc_id, data in col.items()]

    def allocate_sequence_id(self, counter_name: str) -> int:
        """Atomically increment and return the next integer ID for a collection."""
        with self._lock:
            col = self._collections.setdefault("_counters", {})
            curr = int(col.get(counter_name, {}).get("last_id", 0))
            next_id = curr + 1
            col[counter_name] = {"last_id": next_id}
            return next_id


# ---------------------------------------------------------------------------
# Sequence Allocation & Client Factory
# ---------------------------------------------------------------------------


def next_sequence_id(db: DbClient, counter_name: str) -> int:
    """Atomically allocate a monotonically increasing integer ID in Firestore."""
    if isinstance(db, InMemoryFirestoreClient):
        return db.allocate_sequence_id(counter_name)

    counter_ref = db.collection("_counters").document(counter_name)
    transaction = db.transaction()

    def _increment_in_tx(tx: Any) -> int:
        snap = counter_ref.get(transaction=tx)
        current = int((snap.to_dict() or {}).get("last_id", 0)) if snap.exists else 0
        nxt = current + 1
        tx.set(counter_ref, {"last_id": nxt})
        return nxt

    transactional_fn: Any = firestore.transactional(_increment_in_tx)
    return int(transactional_fn(transaction))


def make_field_filter(field_path: str, op_string: str, value: Any) -> FieldFilter:
    """Construct a Firestore FieldFilter compatible with both real & in-memory clients."""
    return FieldFilter(field_path, op_string, value)


_firebase_lock = threading.Lock()
_cached_client: DbClient | None = None


def build_firestore_client(settings: Settings | None = None) -> DbClient:
    """Create a Cloud Firestore client (or in-memory backend when configured)."""
    cfg = settings or get_settings()
    if cfg.firebase_use_in_memory:
        return InMemoryFirestoreClient()

    app_name = "anomaly-platform"
    with _firebase_lock:
        try:
            fb_app = firebase_admin.get_app(app_name)
        except ValueError:
            options: dict[str, Any] = {}
            if cfg.firebase_project_id.strip():
                options["projectId"] = cfg.firebase_project_id.strip()

            cred_path = cfg.firebase_credentials_path.strip()
            emulator_host = os.environ.get("FIRESTORE_EMULATOR_HOST", "").strip()
            gac_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS", "").strip()

            if cred_path:
                cred = credentials.Certificate(cred_path)
                fb_app = firebase_admin.initialize_app(cred, options=options or None, name=app_name)
            elif emulator_host:
                if "projectId" not in options:
                    options["projectId"] = "demo-anomaly-platform"
                fb_app = firebase_admin.initialize_app(None, options=options, name=app_name)
            elif gac_path:
                cred = credentials.ApplicationDefault()
                fb_app = firebase_admin.initialize_app(cred, options=options or None, name=app_name)
            else:
                raise RuntimeError(
                    "Firebase Firestore is not configured. Set FIREBASE_CREDENTIALS_PATH "
                    "(service account JSON from Firebase Spark project), "
                    "GOOGLE_APPLICATION_CREDENTIALS, FIRESTORE_EMULATOR_HOST, or "
                    "FIREBASE_USE_IN_MEMORY=true for offline local mode."
                ) from None

        db_id = cfg.firebase_database_id.strip()
        if db_id and db_id != "(default)":
            return firestore.client(app=fb_app, database_id=db_id)
        return firestore.client(app=fb_app)


def get_firestore_client() -> DbClient:
    """Return lazily initialized global Firestore client."""
    global _cached_client
    if _cached_client is None:
        _cached_client = build_firestore_client()
    return _cached_client


def reset_cached_client() -> None:
    """Reset the cached Firestore client (used in tests)."""
    global _cached_client
    _cached_client = None


def get_db() -> Generator[DbClient, None, None]:
    """FastAPI dependency yielding the Firestore client."""
    yield get_firestore_client()
