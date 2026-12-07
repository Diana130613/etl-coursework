"use strict";

const sourceNames = {
  retail_csv: "Розница",
  online_json: "Интернет-магазин",
  warehouse_sqlite: "Склад",
};
// Примеры для макета. Это не результат чтения источников или прогноза ML.
const sampleSales = [
  ["retail_csv", "000001", "2026-01-15", "Бумага А4", 2, 65000, 1000, 117000, 0],
  ["online_json", "000001", "2026-01-16", "Картридж", 1, 240000, 500, 228000, 0],
  ["warehouse_sqlite", "000001", "2026-01-17", "Папка", 10, 12000, 0, 120000, 0],
  ["retail_csv", "000002", "2026-01-18", "Тетрадь", 120, 15000, 1000, 1620000, 1],
  ["online_json", "000002", "2026-01-19", "Степлер", 2, 80000, 8000, 32000, 1],
  ["warehouse_sqlite", "000002", "2026-01-20", "Шариковая ручка", 5, 4000, 0, 20000, 0],
  ["retail_csv", "000003", "2026-01-21", "Бумага А4", 1, 70000, 0, 70000, 0],
];
const sampleRejections = [
  {source: "retail_csv", id: "000010", row: 10, code: "invalid_row", reason: "Количество должно быть целым и больше нуля.", raw: {sale_no: "000010", qty: "0"}},
  {source: "online_json", id: "000011", row: 11, code: "invalid_row", reason: "Дата не содержит часовой пояс.", raw: {order_id: "000011", created_at: "2026-01-15T12:00:00"}},
  {source: "warehouse_sqlite", id: "000012", row: 12, code: "conflicting_key", reason: "У одного ключа различаются значения. Строки ключа отклонены.", raw: {operation_id: "000012", quantity: 3}},
];
const byId = (id) => document.getElementById(id);
const statePicker = byId("preview-state");
const sourceFilter = byId("source-filter");
const anomalyFilter = byId("anomaly-filter");
const runButton = byId("run-etl");
const pageSize = 3;
let state = "initial";
let page = 1;
let timer;

function setText(id, value) { byId(id).textContent = value; }
function hasExampleData() { return ["success", "repeat", "empty"].includes(state); }
function money(kopecks) {
  return (kopecks / 100).toLocaleString("ru-RU", {minimumFractionDigits: 2, maximumFractionDigits: 2});
}
function addCell(row, value, className = "") {
  const cell = row.insertCell();
  cell.textContent = value;
  cell.className = className;
  return cell;
}

function renderSales() {
  const rows = hasExampleData() ? sampleSales.filter((row) =>
    (sourceFilter.value === "all" || row[0] === sourceFilter.value) &&
    (anomalyFilter.value === "all" || String(row[8]) === anomalyFilter.value)) : [];
  const pages = Math.max(1, Math.ceil(rows.length / pageSize));
  page = Math.min(page, pages);
  const body = byId("sales-body");
  body.replaceChildren();
  for (const sale of rows.slice((page - 1) * pageSize, page * pageSize)) {
    const row = body.insertRow();
    const source = addCell(row, sourceNames[sale[0]]);
    const id = document.createElement("small");
    id.textContent = sale[1];
    source.append(id);
    addCell(row, sale[2]);
    addCell(row, sale[3]);
    addCell(row, sale[4], "numeric");
    addCell(row, money(sale[5]), "numeric");
    addCell(row, `${sale[6] / 100}%`, "numeric");
    addCell(row, money(sale[7]), "numeric");
    const flag = document.createElement("span");
    flag.textContent = sale[8] ? "Аномалия" : "Без отметки";
    flag.className = sale[8] ? "anomaly" : "ordinary";
    addCell(row, "").append(flag);
  }
  byId("sales-empty").hidden = rows.length > 0;
  setText("sales-empty", hasExampleData() ? "По выбранным фильтрам продаж нет. Измените источник или отметку модели." : "Продаж для просмотра пока нет. После успешной загрузки они появятся здесь.");
  setText("sales-summary", rows.length ? `Страница ${page} из ${pages} · найдено ${rows.length} примеров` : "Найдено 0 продаж");
  byId("previous-page").disabled = page === 1;
  byId("next-page").disabled = page >= pages;
}

function renderRejections() {
  const list = byId("rejected-list");
  list.replaceChildren();
  setText("rejected-description", hasExampleData() ? "Три примера из структуры отчета. В работающем приложении здесь будут отклонения выбранного последнего запуска." : "Сохраненных отклонений этого запуска нет.");
  if (!hasExampleData()) return;
  for (const rejected of sampleRejections) {
    const article = document.createElement("article");
    article.className = "rejection";
    const title = document.createElement("h4");
    title.textContent = `${sourceNames[rejected.source]} · ID ${rejected.id} · запись ${rejected.row}`;
    const reason = document.createElement("p");
    reason.textContent = `${rejected.code}: ${rejected.reason}`;
    const details = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "Исходные значения (пример)";
    const raw = document.createElement("pre");
    raw.textContent = JSON.stringify(rejected.raw, null, 2);
    details.append(summary, raw);
    article.append(title, reason, details);
    list.append(article);
  }
}

function applyState(nextState) {
  clearTimeout(timer);
  const allowed = Array.from(statePicker.options, (option) => option.value);
  state = allowed.includes(nextState) ? nextState : "initial";
  statePicker.value = state;
  page = 1;
  sourceFilter.value = state === "empty" ? "warehouse_sqlite" : "all";
  anomalyFilter.value = state === "empty" ? "1" : "all";
  runButton.disabled = state === "running";
  runButton.textContent = state === "running" ? "Выполняется..." : "Запустить ETL";
  byId("sources").setAttribute("aria-busy", String(state === "running"));
  byId("run-error").hidden = state !== "failed";
  setText("run-error", state === "failed" ? "Пример ошибки: не удалось открыть online_orders.json. Проверьте наличие файла и повторите запуск. В этом примере партия не записана." : "");
  const texts = {
    initial: ["Можно запустить интеграцию. Отчета последнего запуска пока нет.", "Нет запуска", "Здесь появятся статус запуска, счетчики, длительности этапов и причины отклонений."],
    running: ["Идет обработка. Дождитесь отчета, повторный запуск временно недоступен.", "Выполняется", "Итоги будут доступны после завершения запуска."],
    success: ["Пример успешной загрузки. Числа показывают ожидаемый баланс стандартного набора.", "Успех (пример)", "Ожидаемая первая загрузка: 6090 = 6000 продаж + 30 отклонений + 60 повторов."],
    repeat: ["Пример повторной загрузки. Новых продаж нет, ранее загруженные записи сохраняются.", "Повтор (пример)", "Ожидаемый повтор: 6090 = 0 новых продаж + 30 отклонений + 6060 повторов."],
    failed: ["Запуск завершился ошибкой. Подробности приведены ниже.", "Ошибка (пример)", "Пример сбоя до чтения источников. Прочитанные строки и повторы неизвестны; добавленные продажи и отклонения равны 0."],
    empty: ["Пример успешной загрузки. Для таблицы выбрано сочетание фильтров без результатов.", "Успех (пример)", "Отчет запуска не зависит от фильтров таблицы продаж."],
  };
  const [notice, status, description] = texts[state];
  setText("run-status", notice);
  setText("report-status", status);
  setText("report-description", description);
  const counters = hasExampleData() ? [6090, state === "repeat" ? 0 : 6000, 30, state === "repeat" ? 6060 : 60]
    : state === "failed" ? [null, 0, 0, null] : [null, null, null, null];
  ["read-count", "loaded-count", "rejected-count", "duplicate-count"].forEach((id, index) => {
    setText(id, counters[index] === null ? (state === "initial" ? "нет запуска" : "неизвестно") : counters[index].toLocaleString("ru-RU"));
    byId(id).classList.toggle("placeholder", counters[index] === null);
  });
  setText("counter-note", hasExampleData() ? "Плановый пример для макета, не результат выполненного ETL. Длительности еще не измерены." : "Неизвестные значения не подменяются нулем.");
  renderSales();
  renderRejections();
}

statePicker.addEventListener("change", () => applyState(statePicker.value));
for (const filter of [sourceFilter, anomalyFilter]) {
  filter.addEventListener("change", () => { page = 1; renderSales(); });
}
byId("previous-page").addEventListener("click", () => { page -= 1; renderSales(); });
byId("next-page").addEventListener("click", () => { page += 1; renderSales(); });
runButton.addEventListener("click", () => {
  const repeat = hasExampleData();
  applyState("running");
  timer = setTimeout(() => applyState(repeat ? "repeat" : "success"), 900);
});
applyState(new URLSearchParams(location.search).get("state") || "initial");
