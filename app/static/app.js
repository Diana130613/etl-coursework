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
let storageRequest = 0;
let rejectionRequest = 0;
let reportRequest = 0;
let reportTimer;

const loadFailure = "Загрузка не завершена. Проверьте файлы источников, модель и доступ к хранилищу.";
const apiMessages = {
  etl_failed: loadFailure,
  etl_running: "Загрузка уже идет. Дождитесь ее завершения.",
  storage_unavailable: "Не удалось открыть хранилище. Проверьте доступ к файлу базы данных.",
  metrics_unavailable: "Результаты проверки модели недоступны. Проверьте файл с метриками.",
};

async function request(url, options = {}) {
  let response;
  try { response = await fetch(url, {cache: "no-store", ...options}); }
  catch { throw new Error("Нет связи с приложением. Проверьте запуск сервера и обновите страницу."); }
  let data;
  try { data = await response.json(); }
  catch { throw new Error("Сервер вернул непонятный ответ. Обновите страницу."); }
  if (!response.ok) {
    const error = new Error(apiMessages[data.detail?.code] || data.detail?.message ||
      "Не удалось получить данные. Обновите страницу и повторите попытку.");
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

async function updateStorageTotal(unfilteredSales) {
  const serial = ++storageRequest;
  try {
    const {total} = await unfilteredSales;
    if (serial !== storageRequest) return;
    setText("storage-count", total.toLocaleString("ru-RU"));
    byId("storage-count").classList.toggle("placeholder", false);
  } catch {
    if (serial !== storageRequest) return;
    setText("storage-count", "недоступно");
    byId("storage-count").classList.toggle("placeholder", true);
  }
}

async function refreshSales({syncTotal = false} = {}) {
  const serial = ++salesRequest;
  const query = new URLSearchParams({limit: pageSize, offset: (page - 1) * pageSize});
  const source = byId("source-filter").value;
  const anomaly = byId("anomaly-filter").value;
  if (source !== "all") query.set("source", source);
  if (anomaly !== "all") query.set("is_anomaly", anomaly);
  byId("previous-page").disabled = true;
  byId("next-page").disabled = true;
  try {
    const sales = request(`/api/sales?${query}`);
    // У отфильтрованной страницы total относится только к выборке.
    if (source === "all" && anomaly === "all") updateStorageTotal(sales);
    else if (syncTotal) updateStorageTotal(request("/api/sales?limit=1"));
    const data = await sales;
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

function rejectionReason({source, error_code, reason}) {
  if (error_code === "conflicting_key") {
    return reason.includes("уже сохранен")
      ? "В хранилище уже есть продажа с этим номером из того же источника. Сверьте данные с сохраненной продажей."
      : "В источнике есть другие записи с этим номером. Данные различаются или одна из записей содержит ошибку.";
  }
  const messages = {
    external_id: source === "retail_csv" ? "Не указан номер продажи. Заполните его в исходном файле."
      : "Укажите номер продажи в текстовом формате.",
    product: "Укажите название товара текстом.",
    quantity: "Количество должно быть целым числом больше нуля.",
    sale_date: {
      retail_csv: "Проверьте дату продажи. Нужен формат ДД.ММ.ГГГГ.",
      online_json: "Проверьте дату и время заказа, включая часовой пояс.",
      warehouse_sqlite: "Проверьте дату продажи. Укажите время в секундах с начала 1970 года.",
    }[source],
    price: source === "warehouse_sqlite" ? "Укажите цену в целых копейках больше нуля."
      : "Укажите цену больше нуля с точностью до копейки.",
    discount: {
      retail_csv: "Укажите скидку от 0 до 100 со знаком процента.",
      online_json: "Укажите скидку в виде доли от 0 до 1.",
      warehouse_sqlite: "Укажите скидку от 0 до 10 000 базисных пунктов.",
    }[source],
    total: "Сумма продажи слишком велика для хранения. Проверьте количество и цену.",
  };
  return reason.split(/;\s*/).map(part => {
    const width = part.match(/^CSV: ожидалось (\d+) полей, получено (\d+)/);
    if (width) return `Неверное число полей в CSV. Ожидалось ${width[1]}, получено ${width[2]}. Проверьте разделители.`;
    return messages[part.split(":")[0]] || "Проверьте исходные значения записи.";
  }).join(" ");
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
    setText("rejected-description", data.total ? `Запуск №${runId}. Исправьте ошибки в исходном файле и повторите загрузку.` : "Сохраненных отклонений этого запуска нет.");
    for (const rejected of data.items) {
      const article = document.createElement("article");
      article.className = "rejection";
      const title = document.createElement("h4");
      title.textContent = `${sourceNames[rejected.source]} · запись ${rejected.row_number}` +
        (rejected.external_id ? ` · продажа №${rejected.external_id}` : "");
      const reason = document.createElement("p");
      reason.textContent = rejectionReason(rejected);
      const details = document.createElement("details");
      const summary = document.createElement("summary");
      summary.textContent = "Исходные значения";
      const raw = document.createElement("pre");
      raw.textContent = rejected.raw_data;
      const diagnostic = document.createElement("p");
      diagnostic.className = "diagnostic";
      diagnostic.textContent = `${rejected.error_code}: ${rejected.reason}`;
      details.append(summary, raw, diagnostic);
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
  const link = byId("rejections-link");
  const hasRejections = !running && report?.rejected_rows > 0;
  if (hasRejections) {
    link.setAttribute("href", "#rejections");
    link.setAttribute("aria-label", `Отклонено строк: ${report.rejected_rows}. Показать причины`);
  } else {
    link.removeAttribute("href");
    link.removeAttribute("aria-label");
  }
  byId("rejections-action").hidden = !hasRejections;
  const dates = report ? `Начало: ${new Date(report.started_at).toLocaleString("ru-RU", {timeZone: "Europe/Moscow"})} (МСК).` : "";
  setText("report-description", running ? "Итоги будут доступны после завершения запуска."
    : report?.status === "failed" ? loadFailure : dates || "Здесь появятся итоги загрузки и причины отклонений.");
  byId("run-details").hidden = running || !report?.error_message;
  setText("run-diagnostic", report?.error_message || "");
  setText("counter-note", !running && report?.status === "success" && report.loaded_rows === 0
    ? "Новых продаж нет. Ранее загруженные продажи доступны в разделе «Продажи»."
    : "В хранилище учтены продажи за все запуски. Фильтры таблицы на это число не влияют.");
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
    else if (wasRunning) await refreshSales({syncTotal: true});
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
    const size = data.test.size.toLocaleString("ru-RU");
    setText("metric-size", size);
    setText("metrics-status",
      `В отложенной выборке из ${size} синтетических продаж было ${data.test.anomalies} аномалий заданных типов. ` +
      "На реальных продажах качество модели пока не оценивалось.");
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
      ? "Продажи сохранены. Не удалось подтвердить итоговый отчет. Повторно загружать данные не нужно."
      : error.message;
  } finally {
    posting = false;
    page = 1;
    rejectionPage = 1;
    const refresh = refreshReport();
    const serial = reportRequest;
    await Promise.all([refresh, refreshSales({syncTotal: true})]);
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
Promise.all([refreshReport(), refreshSales({syncTotal: true}), refreshMetrics()]);
