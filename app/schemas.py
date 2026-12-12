"""Контракты ответов API для продаж, запусков и сохраненной ML-оценки."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, PlainSerializer


Source = Literal["retail_csv", "online_json", "warehouse_sqlite"]
ExactInteger = Annotated[
    int, PlainSerializer(str, return_type=str, when_used="json"),
]


class Contract(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)


class Sale(Contract):
    id: int
    source: Source
    external_id: str
    sale_date: str
    product: str
    quantity: ExactInteger
    price: ExactInteger
    discount: int
    total: ExactInteger
    anomaly_score: float
    is_anomaly: Literal[0, 1]
    run_id: int


class SalesPage(Contract):
    total: int
    items: list[Sale]


class RunReport(Contract):
    id: int
    started_at: str
    finished_at: str | None
    status: Literal["running", "success", "failed"]
    read_rows: int | None
    loaded_rows: int
    rejected_rows: int
    duplicate_rows: int | None
    model_load_seconds: float | None
    extract_seconds: float | None
    transform_seconds: float | None
    predict_seconds: float | None
    load_seconds: float | None
    total_seconds: float | None
    error_message: str | None


class Rejection(Contract):
    id: int
    run_id: int
    source: Source
    external_id: str | None
    row_number: int
    error_code: Literal["invalid_row", "conflicting_key"]
    reason: str
    raw_data: str


class RejectionsPage(Contract):
    total: int
    items: list[Rejection]


class TestMetrics(Contract):
    size: int = Field(gt=0)
    anomalies: int = Field(ge=0)
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)


class MLMetrics(Contract):
    synthetic: Literal[True]
    positive_class: Literal["anomaly"]
    features: list[str]
    threshold: float
    test: TestMetrics
    target_f1: float = Field(ge=0, le=1)
    target_met: bool
    limitation: str


class ErrorDetail(Contract):
    code: str
    message: str
    run_id: int | None = None
    committed: bool | None = None


class ErrorResponse(Contract):
    detail: ErrorDetail
