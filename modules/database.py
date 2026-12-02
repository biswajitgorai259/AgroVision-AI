"""
PostgreSQL persistence layer for AgroVision AI using SQLAlchemy + psycopg (v3).
Reads DATABASE_URL securely from environment variables / .env.
Automatically initializes tables and indexes when required.
"""

from __future__ import annotations

import json
import socket
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional
from urllib.parse import urlparse

if TYPE_CHECKING:
    import pandas as pd

from sqlalchemy import (
    CheckConstraint,
    Float,
    Index,
    Integer,
    String,
    Text,
    case,
    create_engine,
    delete,
    func,
    or_,
    select,
    text,
    update,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from config import get_database_url


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    """ORM model for plant leaf disease diagnostic predictions."""

    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint("is_healthy IN (0, 1)", name="ck_predictions_is_healthy"),
        Index("idx_predictions_created_at", "created_at"),
        Index("idx_predictions_plant", "plant_species"),
        Index("idx_predictions_healthy", "is_healthy"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[str] = mapped_column(String(64), nullable=False)
    image_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    image_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    plant_species: Mapped[str] = mapped_column(String(120), nullable=False)
    disease_name: Mapped[str] = mapped_column(String(180), nullable=False)
    predicted_class: Mapped[str] = mapped_column(String(220), nullable=False)
    is_healthy: Mapped[int] = mapped_column(Integer, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    top_3_json: Mapped[str] = mapped_column(Text, nullable=False)
    healthy_green_pct: Mapped[float] = mapped_column(Float, nullable=False)
    lesion_pct: Mapped[float] = mapped_column(Float, nullable=False)
    hsv_stats_json: Mapped[str] = mapped_column(Text, nullable=False)
    ai_explanation: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, default="upload")
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)


_ENGINE_CACHE: Dict[str, Engine] = {}
_INITIALIZED_URLS: set[str] = set()
_FAILED_URL_COOLDOWN: Dict[str, float] = {}
_LAST_DB_ERROR: str = ""
_RETRY_COOLDOWN_SECONDS = 15.0
_READ_CACHE: Dict[Any, tuple[float, Any]] = {}
_READ_CACHE_TTL_SECONDS = 15.0


def _invalidate_read_cache() -> None:
    _READ_CACHE.clear()


def is_db_configured() -> bool:
    """Return True if a PostgreSQL DATABASE_URL environment variable is configured."""
    return bool(get_database_url())


def get_last_db_error() -> str:
    """Return the latest non-fatal PostgreSQL connection error message, if any."""
    return _LAST_DB_ERROR


def get_engine() -> Engine:
    """Return a pooled SQLAlchemy Engine for PostgreSQL configured from DATABASE_URL."""
    db_url = get_database_url()
    if not db_url:
        raise RuntimeError(
            "DATABASE_URL environment variable is not configured. "
            "Set DATABASE_URL to your Render PostgreSQL connection string."
        )
    engine = _ENGINE_CACHE.get(db_url)
    if engine is None:
        engine = create_engine(
            db_url,
            connect_args={"connect_timeout": 3},
            pool_pre_ping=False,
            pool_recycle=180,
            pool_size=5,
            max_overflow=10,
        )
        _ENGINE_CACHE[db_url] = engine
    return engine


def reset_engine_cache() -> None:
    """Dispose cached engines (useful for testing or connection reloads)."""
    global _LAST_DB_ERROR
    for eng in _ENGINE_CACHE.values():
        eng.dispose()
    _ENGINE_CACHE.clear()
    _INITIALIZED_URLS.clear()
    _FAILED_URL_COOLDOWN.clear()
    _READ_CACHE.clear()
    _LAST_DB_ERROR = ""


def init_db() -> bool:
    """
    Create PostgreSQL tables automatically when DATABASE_URL is configured and reachable.
    Uses a fast single-query table existence check before running DDL metadata reflection.
    """
    global _LAST_DB_ERROR
    db_url = get_database_url()
    if not db_url:
        _LAST_DB_ERROR = ""
        return False
    if db_url in _INITIALIZED_URLS:
        return True

    last_failed_at = _FAILED_URL_COOLDOWN.get(db_url)
    if last_failed_at is not None and (time.monotonic() - last_failed_at) < _RETRY_COOLDOWN_SECONDS:
        return False

    try:
        parsed = urlparse(db_url)
        host = parsed.hostname
        port = parsed.port or 5432
        if host:
            socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        engine = get_engine()
        with engine.connect() as conn:
            exists = conn.execute(text("SELECT to_regclass('public.predictions')")).scalar()
        if exists is None:
            Base.metadata.create_all(bind=engine)
    except (OSError, SQLAlchemyError) as exc:
        _FAILED_URL_COOLDOWN[db_url] = time.monotonic()
        _LAST_DB_ERROR = (
            f"PostgreSQL server is unreachable from this environment ({exc.__class__.__name__}). "
            "If DATABASE_URL uses a Render Internal hostname (e.g., dpg-...-a), it connects automatically when deployed on Render; "
            "for external connections, use the Render External Database URL."
        )
        return False

    _FAILED_URL_COOLDOWN.pop(db_url, None)
    _LAST_DB_ERROR = ""
    _INITIALIZED_URLS.add(db_url)
    return True


def insert_prediction(
    *,
    image_filename: str,
    image_path: Optional[str],
    plant_species: str,
    disease_name: str,
    predicted_class: str,
    is_healthy: bool,
    confidence: float,
    top_3: List[Dict[str, Any]],
    healthy_green_pct: float,
    lesion_pct: float,
    hsv_stats: Dict[str, Any],
    ai_explanation: Optional[str] = None,
    source_type: str = "upload",
    notes: Optional[str] = None,
) -> Optional[int]:
    """Insert a new plant disease prediction record into PostgreSQL and return its row ID."""
    global _LAST_DB_ERROR
    if not init_db():
        return None
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    record = PredictionRecord(
        created_at=created_at,
        image_filename=image_filename,
        image_path=image_path,
        plant_species=plant_species,
        disease_name=disease_name,
        predicted_class=predicted_class,
        is_healthy=1 if is_healthy else 0,
        confidence=float(confidence),
        top_3_json=json.dumps(top_3),
        healthy_green_pct=float(healthy_green_pct),
        lesion_pct=float(lesion_pct),
        hsv_stats_json=json.dumps(hsv_stats),
        ai_explanation=ai_explanation,
        source_type=source_type,
        notes=notes,
    )
    try:
        with Session(get_engine()) as session:
            session.add(record)
            session.commit()
            session.refresh(record)
            _invalidate_read_cache()
            return int(record.id)
    except SQLAlchemyError as exc:
        _LAST_DB_ERROR = f"Unable to save prediction to PostgreSQL ({exc.__class__.__name__})."
        return None


def update_ai_explanation(prediction_id: Optional[int], ai_explanation: str) -> None:
    """Attach or update AI agronomic advice on an existing PostgreSQL prediction row."""
    global _LAST_DB_ERROR
    if prediction_id is None or not init_db():
        return
    try:
        with Session(get_engine()) as session:
            session.execute(
                update(PredictionRecord)
                .where(PredictionRecord.id == int(prediction_id))
                .values(ai_explanation=ai_explanation)
            )
            session.commit()
            _invalidate_read_cache()
    except SQLAlchemyError as exc:
        _LAST_DB_ERROR = f"Unable to update AI explanation in PostgreSQL ({exc.__class__.__name__})."


def get_predictions(
    search_query: str = "",
    status_filter: str = "All",
    plant_filter: str = "All",
    limit: Optional[int] = None,
) -> "pd.DataFrame":
    """Query PostgreSQL predictions with optional search, health status, and crop species filters."""
    import pandas as pd

    columns = [
        "id",
        "created_at",
        "image_filename",
        "image_path",
        "plant_species",
        "disease_name",
        "predicted_class",
        "is_healthy",
        "confidence",
        "top_3_json",
        "healthy_green_pct",
        "lesion_pct",
        "hsv_stats_json",
        "ai_explanation",
        "source_type",
        "notes",
    ]
    if not init_db():
        return pd.DataFrame(columns=columns)

    cache_key = ("get_predictions", get_database_url(), search_query.strip(), status_filter, plant_filter, limit)
    cached = _READ_CACHE.get(cache_key)
    if cached is not None and (time.monotonic() - cached[0]) < _READ_CACHE_TTL_SECONDS:
        return cached[1].copy()

    stmt = select(PredictionRecord)

    if search_query.strip():
        like = f"%{search_query.strip()}%"
        stmt = stmt.where(
            or_(
                PredictionRecord.image_filename.ilike(like),
                PredictionRecord.plant_species.ilike(like),
                PredictionRecord.disease_name.ilike(like),
                PredictionRecord.predicted_class.ilike(like),
                func.coalesce(PredictionRecord.notes, "").ilike(like),
            )
        )

    if status_filter == "Healthy":
        stmt = stmt.where(PredictionRecord.is_healthy == 1)
    elif status_filter == "Diseased":
        stmt = stmt.where(PredictionRecord.is_healthy == 0)

    if plant_filter != "All":
        stmt = stmt.where(PredictionRecord.plant_species == plant_filter)

    stmt = stmt.order_by(PredictionRecord.id.desc())
    if limit is not None and limit > 0:
        stmt = stmt.limit(int(limit))

    global _LAST_DB_ERROR
    try:
        with Session(get_engine()) as session:
            rows = session.scalars(stmt).all()
    except SQLAlchemyError as exc:
        _LAST_DB_ERROR = f"Unable to query PostgreSQL predictions ({exc.__class__.__name__})."
        return pd.DataFrame(columns=columns)

    if not rows:
        empty_df = pd.DataFrame(columns=columns)
        _READ_CACHE[cache_key] = (time.monotonic(), empty_df.copy())
        return empty_df

    data = [
        {
            "id": r.id,
            "created_at": r.created_at,
            "image_filename": r.image_filename,
            "image_path": r.image_path,
            "plant_species": r.plant_species,
            "disease_name": r.disease_name,
            "predicted_class": r.predicted_class,
            "is_healthy": r.is_healthy,
            "confidence": r.confidence,
            "top_3_json": r.top_3_json,
            "healthy_green_pct": r.healthy_green_pct,
            "lesion_pct": r.lesion_pct,
            "hsv_stats_json": r.hsv_stats_json,
            "ai_explanation": r.ai_explanation,
            "source_type": r.source_type,
            "notes": r.notes,
        }
        for r in rows
    ]
    df_out = pd.DataFrame(data, columns=columns)
    _READ_CACHE[cache_key] = (time.monotonic(), df_out.copy())
    return df_out


def get_distinct_plants() -> List[str]:
    """Return sorted list of crop species present in PostgreSQL prediction history."""
    global _LAST_DB_ERROR
    if not init_db():
        return []
    cache_key = ("get_distinct_plants", get_database_url())
    cached = _READ_CACHE.get(cache_key)
    if cached is not None and (time.monotonic() - cached[0]) < _READ_CACHE_TTL_SECONDS:
        return list(cached[1])
    stmt = select(PredictionRecord.plant_species).distinct().order_by(PredictionRecord.plant_species.asc())
    try:
        with Session(get_engine()) as session:
            plants_out = [str(p) for p in session.scalars(stmt).all()]
            _READ_CACHE[cache_key] = (time.monotonic(), plants_out)
            return list(plants_out)
    except SQLAlchemyError as exc:
        _LAST_DB_ERROR = f"Unable to load crop list from PostgreSQL ({exc.__class__.__name__})."
        return []


def delete_prediction(prediction_id: int) -> bool:
    """Delete a prediction record by ID (and remove local uploaded thumbnail if present)."""
    global _LAST_DB_ERROR
    if not init_db():
        return False
    try:
        with Session(get_engine()) as session:
            record = session.get(PredictionRecord, int(prediction_id))
            if record is None:
                return False
            if record.image_path:
                try:
                    p = Path(record.image_path)
                    if p.exists() and p.is_file() and "uploads" in p.parts:
                        p.unlink()
                except OSError:
                    pass
            session.delete(record)
            session.commit()
            _invalidate_read_cache()
        return True
    except SQLAlchemyError as exc:
        _LAST_DB_ERROR = f"Unable to delete PostgreSQL record ({exc.__class__.__name__})."
        return False


def delete_all_predictions() -> int:
    """Delete all prediction records from PostgreSQL and return count removed."""
    global _LAST_DB_ERROR
    if not init_db():
        return 0
    try:
        with Session(get_engine()) as session:
            paths = session.scalars(select(PredictionRecord.image_path)).all()
            for img_path in paths:
                if img_path:
                    try:
                        p = Path(img_path)
                        if p.exists() and p.is_file() and "uploads" in p.parts:
                            p.unlink()
                    except OSError:
                        pass
            result = session.execute(delete(PredictionRecord))
            session.commit()
            _invalidate_read_cache()
            return int(result.rowcount or 0)
    except SQLAlchemyError as exc:
        _LAST_DB_ERROR = f"Unable to clear PostgreSQL records ({exc.__class__.__name__})."
        return 0


def get_dashboard_stats() -> Dict[str, Any]:
    """Compute real aggregate metrics strictly from PostgreSQL prediction rows."""
    empty = {
        "total_scans": 0,
        "healthy_count": 0,
        "diseased_count": 0,
        "healthy_rate": 0.0,
        "avg_confidence": 0.0,
        "avg_lesion_pct": 0.0,
        "unique_crops": 0,
        "unique_diseases": 0,
    }
    if not init_db():
        return empty

    cache_key = ("get_dashboard_stats", get_database_url())
    cached = _READ_CACHE.get(cache_key)
    if cached is not None and (time.monotonic() - cached[0]) < _READ_CACHE_TTL_SECONDS:
        return dict(cached[1])

    stmt = select(
        func.count(PredictionRecord.id).label("total_scans"),
        func.coalesce(func.sum(case((PredictionRecord.is_healthy == 1, 1), else_=0)), 0).label("healthy_count"),
        func.coalesce(func.sum(case((PredictionRecord.is_healthy == 0, 1), else_=0)), 0).label("diseased_count"),
        func.coalesce(func.avg(PredictionRecord.confidence), 0.0).label("avg_confidence"),
        func.coalesce(func.avg(PredictionRecord.lesion_pct), 0.0).label("avg_lesion_pct"),
        func.count(func.distinct(PredictionRecord.plant_species)).label("unique_crops"),
        func.count(
            func.distinct(
                case((PredictionRecord.is_healthy == 0, PredictionRecord.disease_name), else_=None)
            )
        ).label("unique_diseases"),
    )
    global _LAST_DB_ERROR
    try:
        with Session(get_engine()) as session:
            row = session.execute(stmt).mappings().one()
    except SQLAlchemyError as exc:
        _LAST_DB_ERROR = f"Unable to compute PostgreSQL dashboard metrics ({exc.__class__.__name__})."
        return empty

    total = int(row["total_scans"] or 0)
    healthy = int(row["healthy_count"] or 0)
    diseased = int(row["diseased_count"] or 0)
    healthy_rate = (healthy / total * 100.0) if total > 0 else 0.0

    stats_out = {
        "total_scans": total,
        "healthy_count": healthy,
        "diseased_count": diseased,
        "healthy_rate": healthy_rate,
        "avg_confidence": float(row["avg_confidence"] or 0.0) * 100.0 if total > 0 else 0.0,
        "avg_lesion_pct": float(row["avg_lesion_pct"] or 0.0) if total > 0 else 0.0,
        "unique_crops": int(row["unique_crops"] or 0),
        "unique_diseases": int(row["unique_diseases"] or 0),
    }
    _READ_CACHE[cache_key] = (time.monotonic(), dict(stats_out))
    return stats_out


def get_dashboard_snapshot(limit: int = 8) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Fetch Dashboard KPIs and recent scan rows in ONE PostgreSQL session without importing pandas.
    Cached in memory for 15s for ultra-fast home page loading.
    """
    empty_stats = {
        "total_scans": 0,
        "healthy_count": 0,
        "diseased_count": 0,
        "healthy_rate": 0.0,
        "avg_confidence": 0.0,
        "avg_lesion_pct": 0.0,
        "unique_crops": 0,
        "unique_diseases": 0,
    }
    if not init_db():
        return empty_stats, []

    cache_key = ("dashboard_snapshot", get_database_url(), limit)
    cached = _READ_CACHE.get(cache_key)
    if cached is not None and (time.monotonic() - cached[0]) < _READ_CACHE_TTL_SECONDS:
        st_copy, rows_copy = cached[1]
        return dict(st_copy), [dict(r) for r in rows_copy]

    stats_stmt = select(
        func.count(PredictionRecord.id).label("total_scans"),
        func.coalesce(func.sum(case((PredictionRecord.is_healthy == 1, 1), else_=0)), 0).label("healthy_count"),
        func.coalesce(func.sum(case((PredictionRecord.is_healthy == 0, 1), else_=0)), 0).label("diseased_count"),
        func.coalesce(func.avg(PredictionRecord.confidence), 0.0).label("avg_confidence"),
        func.coalesce(func.avg(PredictionRecord.lesion_pct), 0.0).label("avg_lesion_pct"),
        func.count(func.distinct(PredictionRecord.plant_species)).label("unique_crops"),
        func.count(
            func.distinct(
                case((PredictionRecord.is_healthy == 0, PredictionRecord.disease_name), else_=None)
            )
        ).label("unique_diseases"),
    )
    recent_stmt = (
        select(
            PredictionRecord.id,
            PredictionRecord.created_at,
            PredictionRecord.plant_species,
            PredictionRecord.disease_name,
            PredictionRecord.is_healthy,
            PredictionRecord.confidence,
            PredictionRecord.lesion_pct,
        )
        .order_by(PredictionRecord.id.desc())
        .limit(int(limit))
    )

    global _LAST_DB_ERROR
    try:
        with Session(get_engine()) as session:
            row = session.execute(stats_stmt).mappings().one()
            total = int(row["total_scans"] or 0)
            healthy = int(row["healthy_count"] or 0)
            diseased = int(row["diseased_count"] or 0)
            recent_rows = (
                [dict(r) for r in session.execute(recent_stmt).mappings().all()]
                if total > 0
                else []
            )
    except SQLAlchemyError as exc:
        _LAST_DB_ERROR = f"Unable to load PostgreSQL dashboard snapshot ({exc.__class__.__name__})."
        return empty_stats, []

    stats_out = {
        "total_scans": total,
        "healthy_count": healthy,
        "diseased_count": diseased,
        "healthy_rate": (healthy / total * 100.0) if total > 0 else 0.0,
        "avg_confidence": float(row["avg_confidence"] or 0.0) * 100.0 if total > 0 else 0.0,
        "avg_lesion_pct": float(row["avg_lesion_pct"] or 0.0) if total > 0 else 0.0,
        "unique_crops": int(row["unique_crops"] or 0),
        "unique_diseases": int(row["unique_diseases"] or 0),
    }
    _READ_CACHE[cache_key] = (time.monotonic(), (dict(stats_out), [dict(r) for r in recent_rows]))
    return stats_out, recent_rows


def export_predictions_csv(df: "pd.DataFrame") -> bytes:
    """Serialize filtered predictions DataFrame to UTF-8 CSV bytes."""
    if df.empty:
        return b""
    export_cols = [
        "id",
        "created_at",
        "image_filename",
        "plant_species",
        "disease_name",
        "predicted_class",
        "is_healthy",
        "confidence",
        "healthy_green_pct",
        "lesion_pct",
        "source_type",
        "notes",
    ]
    available = [c for c in export_cols if c in df.columns]
    clean_df = df[available].copy()
    if "is_healthy" in clean_df.columns:
        clean_df["status"] = clean_df["is_healthy"].map({1: "Healthy", 0: "Diseased"})
    if "confidence" in clean_df.columns:
        clean_df["confidence_pct"] = (clean_df["confidence"] * 100.0).round(2)
    return clean_df.to_csv(index=False).encode("utf-8")
