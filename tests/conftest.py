"""Shared pytest fixtures for isolated in-memory Firestore and FastAPI TestClient."""

from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.db import DbClient, InMemoryFirestoreClient, get_db
from app.main import create_app


@pytest.fixture()
def db_session() -> Generator[DbClient, None, None]:
    """Create a fresh isolated in-memory Firestore client per test function."""
    yield InMemoryFirestoreClient()


@pytest.fixture()
def client() -> Generator[TestClient, None, None]:
    """Return a FastAPI TestClient wired to an isolated in-memory Firestore backend."""
    store = InMemoryFirestoreClient()
    app = create_app(Settings(firebase_use_in_memory=True))

    def override_get_db() -> Generator[DbClient, None, None]:
        yield store

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
