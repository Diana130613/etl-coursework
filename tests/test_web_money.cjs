"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "../app/static/app.js"), "utf8");

function node(tagName = "div") {
  return {
    tagName, children: [], value: "all", textContent: "",
    classList: {toggle() {}},
    addEventListener(type, handler) { this[type] = handler; },
    setAttribute(name, value) { this[name] = value; },
    removeAttribute(name) { delete this[name]; },
    append(...children) { this.children.push(...children); },
    replaceChildren(...children) { this.children = children; },
    insertRow() { const row = node("tr"); this.append(row); return row; },
    insertCell() { const cell = node("td"); this.append(cell); return cell; },
  };
}

function page() {
  const elements = new Map();
  const context = vm.createContext({
    document: {
      getElementById(id) {
        if (!elements.has(id)) elements.set(id, node());
        return elements.get(id);
      },
      createElement: node,
    },
    // Начальные запросы страницы не участвуют в проверке форматирования.
    fetch: () => new Promise(() => {}),
    URLSearchParams, clearTimeout, setTimeout,
  });
  vm.runInContext(source, context);
  return {context, elements};
}

test("Копейки и нули выводятся без округления", () => {
  const {context} = page();
  for (const [kopecks, expected] of [
    ["0", "0,00"], ["1", "0,01"], ["10", "0,10"],
    ["100", "1,00"], ["1001", "10,01"],
    ["123456789", "1\u00a0234\u00a0567,89"],
  ]) {
    assert.equal(context.money(kopecks), expected, kopecks);
  }
});

test("Значения за пределами Number и максимум SQLite точны", () => {
  const {context} = page();
  assert.equal(context.money("9007199254740991"),
    "90\u00a0071\u00a0992\u00a0547\u00a0409,91");
  assert.equal(context.money("9007199254740993"),
    "90\u00a0071\u00a0992\u00a0547\u00a0409,93");
  assert.equal(context.money("9223372036854775807"),
    "92\u00a0233\u00a0720\u00a0368\u00a0547\u00a0758,07");
});

test("Таблица сохраняет количество и денежные строки API", async () => {
  const {context, elements} = page();
  context.fetch = async () => ({ok: true, json: async () => ({
    total: 1,
    items: [{
      source: "retail_csv", external_id: "000001", sale_date: "2026-01-01",
      product: "Товар", quantity: "9007199254740993",
      price: "9223372036854775807", discount: 0, total: "0", is_anomaly: 0,
    }],
  })});
  await context.refreshSales();
  const cells = elements.get("sales-body").children[0].children;
  assert.equal(cells[3].textContent, "9007199254740993");
  assert.equal(cells[4].textContent,
    "92\u00a0233\u00a0720\u00a0368\u00a0547\u00a0758,07");
  assert.equal(cells[6].textContent, "0,00");
});

test("Исходный JSON отклонения показывается без числового разбора", async () => {
  const {context, elements} = page();
  const raw = '{\n  "units": 9007199254740993, "price": 1.0000000000000001\n}';
  context.fetch = async () => ({ok: true, json: async () => ({
    total: 1,
    items: [{source: "online_json", external_id: "000001", row_number: 1,
      error_code: "invalid_row", reason: "Ошибка значения", raw_data: raw}],
  })});
  await vm.runInContext("report = {id: 1}; refreshRejections()", context);
  const article = elements.get("rejected-list").children[0];
  const details = article.children.find((child) => child.tagName === "details");
  const pre = details.children.find((child) => child.tagName === "pre");
  assert.equal(pre.textContent, raw);
});

async function successfulRun(url) {
  const data = url === "/api/etl/run" || url === "/api/runs/latest"
    ? {id: 1, started_at: "2026-01-01T10:00:00.000Z", status: "success",
       read_rows: 3, loaded_rows: 2, rejected_rows: 0, duplicate_rows: 1}
    : {total: 0, items: []};
  return {ok: true, json: async () => data};
}

test("Запоздавший пустой отчет не стирает результат нового запуска", async () => {
  const {context, elements} = page();
  let release;
  context.fetch = () => new Promise(resolve => { release = resolve; });
  const previous = context.refreshReport();
  context.fetch = successfulRun;
  await elements.get("run-etl").click();
  release({ok: true, json: async () => null});
  await previous;
  assert.equal(elements.get("report-status").textContent, "Успех");
  assert.equal(elements.get("loaded-count").textContent, "2");
});

test("Сбой чтения отчета после успешного POST не блокирует кнопку ETL", async () => {
  const {context, elements} = page();
  context.fetch = async url => {
    if (url === "/api/runs/latest") throw new Error("Нет связи");
    return successfulRun(url);
  };
  await elements.get("run-etl").click();
  assert.equal(elements.get("report-status").textContent, "Отчет недоступен");
  assert.equal(elements.get("run-etl").disabled, false);
  assert.equal(elements.get("run-etl").textContent, "Запустить ETL");
  assert.equal(elements.get("loaded-count").textContent, "2");
});

test("Фильтры и повторный запуск не подменяют размер хранилища размером выборки", async () => {
  const {context, elements} = page();
  context.fetch = async url => ({ok: true, json: async () => url.startsWith("/api/sales")
    ? {total: url.includes("source=") ? 90 : 6000, items: []}
    : url.endsWith("/rejections?limit=50&offset=0") ? {total: 0, items: []}
    : {id: 2, status: "success", read_rows: 6090, loaded_rows: 0,
       rejected_rows: 30, duplicate_rows: 6060, started_at: "2026-01-02T10:00:00Z"}});
  elements.get("source-filter").value = "online_json";
  await elements.get("run-etl").click();
  assert.equal(elements.get("loaded-count").textContent, "0");
  assert.equal(elements.get("storage-count").textContent, "6\u00a0000");
  assert.match(elements.get("sales-summary").textContent, /найдено 90/);
  assert.equal(elements.get("rejections-link").href, "#rejections");
  assert.equal(elements.get("rejections-action").hidden, false);
  context.fetch = successfulRun;
  await elements.get("run-etl").click();
  assert.equal(elements.get("rejections-link").href, undefined);
  assert.equal(elements.get("rejections-action").hidden, true);
});

test("Устаревший ответ и недоступное хранилище не дают ложного нуля", async () => {
  const {context, elements} = page();
  let release;
  context.fetch = () => new Promise(resolve => { release = resolve; });
  const old = context.refreshSales();
  context.fetch = async () => ({ok: true, json: async () => ({total: 3, items: []})});
  await context.refreshSales();
  release({ok: true, json: async () => ({total: 0, items: []})});
  await old;
  assert.equal(elements.get("storage-count").textContent, "3");
  context.fetch = async () => { throw new Error("Сбой чтения"); };
  await context.refreshSales();
  assert.equal(elements.get("storage-count").textContent, "недоступно");
});

test("Причины отклонения учитывают формат источника, несколько ошибок и конфликты", () => {
  const {context} = page();
  const reason = (source, reason, error_code = "invalid_row") =>
    context.rejectionReason({source, reason, error_code});
  assert.match(reason("retail_csv", "external_id: пустой или нестроковый"), /Не указан номер продажи/);
  assert.match(reason("online_json", "quantity: ошибка; discount: ошибка"), /Количество.*от 0 до 1\./);
  assert.match(reason("warehouse_sqlite", "price: ошибка"), /целых копейках/);
  assert.match(reason("retail_csv", "CSV: ожидалось 6 полей, получено 5"), /6, получено 5/);
  assert.match(reason("online_json", "Ключ уже сохранен с другими бизнес-значениями", "conflicting_key"), /В хранилище/);
  assert.match(reason("retail_csv", "Ключ имеет разные значения", "conflicting_key"), /В источнике/);
});
