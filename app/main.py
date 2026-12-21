"""Локальное API и статическая страница интеграции продаж."""

import logging
from pathlib import Path
import sqlite3
from threading import Lock

from fastapi import FastAPI, HTTPException, Path as ApiPath, Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from app.config import PROJECT_ROOT, STORAGE_PATH
from app.etl import ReportFinalizationError, run_etl
from app.ml import load_model
from app import storage
from app.schemas import (
    ErrorResponse, MLMetrics, RejectionsPage, RunReport, SalesPage, Source,
)
from app.transform import SQLITE_MAX


LOGGER = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"


def api_error(status: int, code: str, message: str, **fields):
    return HTTPException(status, detail={
        "code": code, "message": message, **fields,
    })


def create_app(
    *, storage_path: Path = STORAGE_PATH,
    metrics_path: Path = PROJECT_ROOT / "reports" / "ml_metrics.json",
    source_paths: dict | None = None,
) -> FastAPI:
    """Создать приложение; тесты передают отдельное временное хранилище."""
    application = FastAPI(title="Интеграция учебных продаж", version="1.0")
    target = Path(storage_path)
    run_lock = Lock()
    application.state.run_lock = run_lock
    errors = {status: {"model": ErrorResponse}
              for status in (404, 409, 422, 500, 503)}

    @application.exception_handler(RequestValidationError)
    async def invalid_parameters(request, error):
        return JSONResponse(status_code=422, content={"detail": {
            "code": "invalid_parameters",
            "message": "Проверьте номер запуска, фильтры и параметры порции.",
        }})

    @application.exception_handler(sqlite3.Error)
    async def storage_unavailable(request, error):
        LOGGER.error("Ошибка чтения хранилища", exc_info=error)
        return JSONResponse(status_code=503, content={"detail": {
            "code": "storage_unavailable",
            "message": "Не удалось прочитать хранилище. Проверьте файл БД.",
        }})

    def has_storage():
        # В пустом файле SQLite ещё нет таблиц до первого запуска ETL.
        return target.exists() and target.stat().st_size > 0

    def latest_run():
        return storage.get_run(path=target) if has_storage() else None

    @application.get("/api/runs/latest", response_model=RunReport | None,
                     responses=errors)
    def get_latest_run():
        return latest_run()

    @application.post("/api/etl/run", response_model=RunReport,
                      responses=errors)
    def start_etl():
        if not run_lock.acquire(blocking=False):
            raise api_error(409, "etl_running",
                            "ETL уже выполняется. Дождитесь завершения.")
        previous = None
        try:
            previous = latest_run()
            return run_etl(
                model_loader=load_model, storage_path=target,
                source_paths=source_paths,
            )
        except ReportFinalizationError as error:
            raise api_error(
                500, "report_finalization_failed", str(error),
                run_id=error.run_id, committed=True,
            ) from error
        except Exception as error:
            LOGGER.error("Ошибка запуска ETL", exc_info=error)
            current = None
            try:
                current = latest_run()
            except sqlite3.Error:
                pass
            run_id = (current["id"] if current and (
                previous is None or current["id"] > previous["id"]
            ) else None)
            raise api_error(
                500, "etl_failed",
                f"ETL завершился ошибкой: {error}. "
                "Проверьте источники, сохраненную модель и доступ к БД.",
                run_id=run_id, committed=False,
            ) from error
        finally:
            run_lock.release()

    @application.get("/api/sales", response_model=SalesPage,
                     responses=errors)
    def get_sales(
        source: Source | None = None,
        is_anomaly: int | None = Query(None, ge=0, le=1),
        limit: int = Query(50, ge=1, le=100),
        offset: int = Query(0, ge=0, le=SQLITE_MAX),
    ):
        if not has_storage():
            return {"total": 0, "items": []}
        return storage.list_sales(
            target, source=source, is_anomaly=is_anomaly,
            limit=limit, offset=offset,
        )

    @application.get("/api/runs/{run_id}/rejections",
                     response_model=RejectionsPage, responses=errors)
    def get_rejections(
        run_id: int = ApiPath(gt=0, le=SQLITE_MAX),
        limit: int = Query(50, ge=1, le=100),
        offset: int = Query(0, ge=0, le=SQLITE_MAX),
    ):
        if not has_storage() or storage.get_run(run_id, target) is None:
            raise api_error(404, "run_not_found", "Запуск не найден.")
        return storage.list_rejections(
            run_id, target, limit=limit, offset=offset,
        )

    @application.get("/api/ml/metrics", response_model=MLMetrics,
                     responses=errors)
    def get_metrics():
        try:
            return MLMetrics.model_validate_json(
                Path(metrics_path).read_text(encoding="utf-8"),
            )
        except (OSError, ValueError, ValidationError) as error:
            raise api_error(
                503, "metrics_unavailable",
                "Сохраненная ML-оценка недоступна. "
                "Проверьте reports/ml_metrics.json и команду обучения.",
            ) from error

    @application.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    application.mount("/static", StaticFiles(directory=STATIC_DIR),
                      name="static")
    return application


app = create_app()
