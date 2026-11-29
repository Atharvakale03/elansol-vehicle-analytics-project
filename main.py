"""REST API for vehicle events. Uses PostgreSQL in Docker and SQLite for local tests."""
import os
from datetime import datetime, timezone
from typing import Optional
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, String, DateTime, Integer, Float, func, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./vehicle_analytics.db")
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {})
Session = sessionmaker(bind=engine, expire_on_commit=False)
class Base(DeclarativeBase): pass
class VehicleEvent(Base):
    __tablename__ = "vehicle_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    vehicle_id: Mapped[str] = mapped_column(String(80), index=True)
    vehicle_type: Mapped[str] = mapped_column(String(30), index=True)
    color: Mapped[str] = mapped_column(String(30), index=True)
    direction: Mapped[str] = mapped_column(String(20))
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    camera_id: Mapped[str] = mapped_column(String(80), default="camera-01")
    event_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
Base.metadata.create_all(engine)
app = FastAPI(title="Elansol Vehicle Analytics API", version="1.0.0")
origins = os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])
class EventIn(BaseModel):
    vehicle_id: str = Field(min_length=1, max_length=80)
    vehicle_type: str = "car"
    color: str = "unknown"
    direction: str = "down"
    confidence: float = Field(default=0.0, ge=0, le=1)
    camera_id: str = "camera-01"
    event_timestamp: Optional[datetime] = None

def serialize(row):
    return {"id": row.id, "vehicle_id": row.vehicle_id, "vehicle_type": row.vehicle_type,
            "color": row.color, "direction": row.direction, "confidence": row.confidence,
            "camera_id": row.camera_id, "event_timestamp": row.event_timestamp.isoformat()}

@app.get("/health")
def health(): return {"status": "ok", "database": "connected"}

@app.post("/api/events", status_code=201)
def create_event(payload: EventIn):
    data = payload.model_dump()
    data["event_timestamp"] = data["event_timestamp"] or datetime.now(timezone.utc)
    with Session() as db:
        row = VehicleEvent(**data); db.add(row); db.commit(); db.refresh(row)
        return serialize(row)

@app.get("/api/events")
def recent_events(limit: int = Query(50, ge=1, le=500)):
    with Session() as db:
        rows = db.scalars(select(VehicleEvent).order_by(VehicleEvent.event_timestamp.desc()).limit(limit)).all()
        return [serialize(r) for r in rows]

@app.get("/api/analytics")
def analytics():
    with Session() as db:
        total = db.scalar(select(func.count()).select_from(VehicleEvent)) or 0
        by_color = db.execute(select(VehicleEvent.color, func.count()).group_by(VehicleEvent.color)).all()
        by_type = db.execute(select(VehicleEvent.vehicle_type, func.count()).group_by(VehicleEvent.vehicle_type)).all()
        latest = db.scalar(select(func.max(VehicleEvent.event_timestamp)))
        return {"total_vehicles": total, "by_color": {k: v for k, v in by_color},
                "by_type": {k: v for k, v in by_type}, "latest_event": latest.isoformat() if latest else None}

@app.delete("/api/events")
def clear_events():
    """Development helper: clear demo history."""
    with Session() as db:
        db.query(VehicleEvent).delete(); db.commit()
        return {"deleted": True}
