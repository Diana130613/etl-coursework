"use strict";

const byId = (id) => document.getElementById(id);
const setText = (id, value) => { byId(id).textContent = value; };
const sourceNames = {retail_csv: "Розница", online_json: "Интернет-магазин", warehouse_sqlite: "Склад"};
const pageSize = 50;
let page = 1;
let rejectionPage = 1;
let report = null;
let posting = false;
let salesRequest = 0;
let rejectionRequest = 0;
let reportRequest = 0;
let reportTimer;

async function request(url, options = {}) {
  let response;
  try { response = await fetch(url, {cache: "no-store", ...options}); }
  catch { throw new Error("Нет связи с приложением. Проверьте запуск сервера и обновите страницу."); }
  let data;
  try { data = await response.json(); }
  catch { throw new Error("Сервер вернул непонятный ответ. Обновите страницу."); }
  if (!response.ok) {
    const error = new Error(data.detail?.message || `Ошибка HTTP ${response.status}`);
    error.detail = data.detail;
    throw error;
  }
  return data;
}

function showError(id, message) {
  setText(id, message);
  byId(id).hidden = !message;
}

function addCell(row, value, className = "") {
  const cell = row.insertCell();
  cell.textContent = value;
  cell.className = className;
  return cell;
}

function money(kopecks) {
  const amount = BigInt(kopecks);
  const rubles = (amount / 100n).toLocaleString("ru-RU");
  const remainder = (amount % 100n).toString().padStart(2, "0");
  return `${rubles},${remainder}`;
}

function pagination(prefix, total, current) {
  const pages = Math.max(1, Math.ceil(total / pageSize));
  setText(prefix === "sales" ? "sales-summary" : "rejections-summary",
    `Страница ${current} из ${pages} · найдено ${total.toLocaleString("ru-RU")}`);
  byId(prefix === "sales" ? "previous-page" : "previous-rejections").disabled = current <= 1;
  byId(prefix === "sales" ? "next-page" : "next-rejections").disabled = current >= pages;
}

async function refreshSales() {
  const serial = ++salesRequest;
  const query = new URLSearchParams({limit: pageSize, offset: (page - 1) * pageSize});
  const source = byId("source-filter").value;
  const anomaly = byId("anomaly-filter").value;
  if (source !== "all") query.set("source", source);
  if (anomaly !== "all") query.set("is_anomaly", anomaly);
  byId("previous-page").disabled = true;
  byId("next-page").disabled = true;
  try {
    const data = await request(`/api/sales?${query}`);
    if (serial !== salesRequest) return;
    if (page > 1 && (page - 1) * pageSize >= data.total) {
      page = 1;
      return refreshSales();
    }
    showError("sales-error", "");
    const body = byId("sales-body");
    body.replaceChildren();
    for (const sale of data.items) {
      const row = body.insertRow();
      const sourceCell = addCell(row, sourceNames[sale.source]);
      const id = document.createElement("small");
      id.textContent = sale.external_id;
      sourceCell.append(id);
      addCell(row, sale.sale_date);
      addCell(row, sale.product);
      addCell(row, sale.quantity, "numeric");
      addCell(row, money(sale.price), "numeric");
      addCell(row, `${sale.discount / 100}%`, "numeric");
      addCell(row, money(sale.total), "numeric");
      const flag = document.createElement("span");
      flag.textContent = sale.is_anomaly ? "Аномалия" : "Без отметки";
      flag.className = sale.is_anomaly ? "anomaly" : "ordinary";
      addCell(row, "").append(flag);
    }
    byId("sales-empty").hidden = data.total > 0;
    setText("sales-empty", "По выбранным фильтрам продаж нет. Измените фильтры или выполните загрузку.");
    pagination("sales", data.total, page);
  } catch (error) {
    if (serial !== salesRequest) return;
    byId("sales-body").replaceChildren();
    byId("sales-empty").hidden = true;
    setText("sales-summary", "Список продаж недоступен");
    showError("sales-error", error.message);
  }
}

async function refreshRejections() {
  const serial = ++rejectionRequest;
  const runId = report?.id;
  byId("rejected-list").replaceChildren();
  pagination("rejections", 0, 1);
  if (!runId) {
    setText("rejected-description", "Отчета запуска пока нет.");
    return;
  }
  try {
    const query = new URLSearchParams({limit: pageSize, offset: (rejectionPage - 1) * pageSize});
    const data = await request(`/api/runs/${runId}/rejections?${query}`);
    if (serial !== rejectionRequest) return;
    setText("rejected-description", data.total ? `Отклонения запуска №${runId}. Исходные значения можно раскрыть.` : "Сохраненных отклонений этого запуска нет.");
    for (const rejected of data.items) {
      const article = document.createElement("article");
      article.className = "rejection";
      const title = document.createElement("h4");
      title.textContent = `${sourceNames[rejected.source]} · ID ${rejected.external_id ?? "не указан"} · запись ${rejected.row_number}`;
      const reason = document.createElement("p");
      reason.textContent = `${rejected.error_code}: ${rejected.reason}`;
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = "Исходные значения";
      const raw = document.createElement("pre");
      raw.textContent = rejected.raw_data;
      details.append(summary, raw);
      article.append(title, reason, details);
      byId("rejected-list").append(article);
    }
    pagination("rejections", data.total, rejectionPage);
  } catch (error) {
    if (serial !== rejectionRequest) return;
    setText("rejected-description", error.message);
    setText("rejections-summary", "Отклонения недоступны");
  }
}

function renderReport() {
  const running = posting || report?.status === "running";
  byId("run-etl").disabled = running;
  byId("run-etl").textContent = running ? "Выполняется..." : "Запустить ETL";
  byId("sources").setAttribute("aria-busy", String(running));
  const status = running ? "Выполняется" : {success: "Успех", failed: "Ошибка"}[report?.status] || "Нет запуска";
  setText("report-status", status);
  setText("run-status", running ? "Идет обработка. Дождитесь отчета, повторный запуск временно недоступен."
    : report ? `Последний запуск №${report.id}: ${status.toLowerCase()}.` : "Можно запустить интеграцию. Отчета последнего запуска пока нет.");
  const keys = ["read_rows", "loaded_rows", "rejected_rows", "duplicate_rows"];
  ["read-count", "loaded-count", "rejected-count", "duplicate-count"].forEach((id, index) => {
    const value = running ? null : report?.[keys[index]];
    setText(id, value == null ? (report || running ? "неизвестно" : "нет запуска") : value.toLocaleString("ru-RU"));
    byId(id).classList.toggle("placeholder", value == null);
  });
  const dates = report ? `Начало: ${new Date(report.started_at).toLocaleString("ru-RU", {timeZone: "Europe/Moscow"})} (МСК).` : "";
  setText("report-description", running ? "Итоги будут доступны после завершения запуска." : report?.error_message || dates || "Здесь появятся статус, счетчики, длительности этапов и причины отклонений.");
  setText("counter-note", report?.status === "success" && !running
    ? `${report.read_rows} = ${report.loaded_rows} продаж + ${report.rejected_rows} отклонений + ${report.duplicate_rows} повторов. Ранее загруженные продажи сохраняются.`
    : "Неизвестные значения не подменяются нулем.");
  for (const stage of ["model_load", "extract", "transform", "predict", "load", "total"]) {
    const seconds = running ? null : report?.[`${stage}_seconds`];
    setText(`${stage}-seconds`, seconds == null ? "не измерено" : `${seconds.toFixed(4)} с`);
  }
}

async function refreshReport() {
  const serial = ++reportRequest;
  clearTimeout(reportTimer);
  try {
    const previousId = report?.id;
    const wasRunning = report?.status === "running";
    const latest = await request("/api/runs/latest");
    if (serial !== reportRequest) return;
    report = latest;
    if (previousId !== report?.id) rejectionPage = 1;
    renderReport();
    await refreshRejections();
    if (serial !== reportRequest) return;
    if (report?.status === "running") reportTimer = setTimeout(refreshReport, 1000);
    else if (wasRunning) await refreshSales();
  } catch (error) {
    if (serial !== reportRequest) return;
    renderReport();
    setText("report-status", "Отчет недоступен");
    setText("report-description", error.message);
    showError("run-error", error.message);
  }
}

async function refreshMetrics() {
  try {
    const data = await request("/api/ml/metrics");
    for (const key of ["precision", "recall", "f1"]) setText(`metric-${key}`, data.test[key].toFixed(6));
    setText("metric-size", data.test.size.toLocaleString("ru-RU"));
    setText("metrics-status", `Синтетический test, аномалий: ${data.test.anomalies}. ${data.limitation}`);
  } catch (error) { setText("metrics-status", error.message); }
}

byId("run-etl").addEventListener("click", async () => {
  posting = true;
  ++reportRequest;
  ++rejectionRequest;
  clearTimeout(reportTimer);
  showError("run-error", "");
  renderReport();
  let runError = "";
  try { report = await request("/api/etl/run", {method: "POST"}); }
  catch (error) {
    runError = error.detail?.committed === true
      ? `${error.message}. Продажи сохранены. Ошибка относится к окончательному отчету; откат не выполнялся.`
      : error.message;
  } finally {
    posting = false;
    page = 1;
    rejectionPage = 1;
    const refresh = refreshReport();
    const serial = reportRequest;
    await Promise.all([refresh, refreshSales()]);
    if (runError && serial === reportRequest) showError("run-error", runError);
  }
});

for (const id of ["source-filter", "anomaly-filter"]) {
  byId(id).addEventListener("change", () => { page = 1; refreshSales(); });
}
byId("previous-page").addEventListener("click", () => { page -= 1; refreshSales(); });
byId("next-page").addEventListener("click", () => { page += 1; refreshSales(); });
byId("previous-rejections").addEventListener("click", () => { rejectionPage -= 1; refreshRejections(); });
byId("next-rejections").addEventListener("click", () => { rejectionPage += 1; refreshRejections(); });
renderReport();
Promise.all([refreshReport(), refreshSales(), refreshMetrics()]);
