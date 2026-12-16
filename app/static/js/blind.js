"use strict";

const ui = {};
for (const id of ["status", "error", "retry", "work", "position", "count", "progress",
  "task", "answers", "previous", "next", "finished", "review", "intro", "start", "new", "saved"]) {
  ui[id] = document.getElementById("blind-" + id);
}
let session;
let position = 0;
let saving = false;
let pending = null;
let retryAction = restore;

async function request(path, options) {
  const response = await fetch(path, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "Не вдалося виконати запит.");
  return payload;
}

function post(path, body) {
  return request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

function showError(error) {
  ui.error.textContent = error.message || "Немає зв’язку із сервером. Спробуйте ще раз.";
  ui.error.hidden = false;
  ui.retry.hidden = false;
}

function taskComplete(item) {
  return item.answers.every(answer => answer.fluency !== null && answer.correctness !== null);
}

function progress() {
  ui.count.textContent = `Оцінено відповідей: ${session.rated} / ${session.total}`;
  ui.progress.max = session.total;
  ui.progress.value = session.rated;
  ui.previous.disabled = position === 0 || saving || pending !== null;
  ui.next.disabled = !taskComplete(session.items[position]) || saving || pending !== null;
  ui.next.textContent = position === session.items.length - 1 ? "Зберегти результати" : "Далі →";
  ui.answers.querySelectorAll("input").forEach(input => {
    input.disabled = saving || pending !== null;
  });
}

function ratingControl(answer, criterion, title, hint) {
  const field = document.createElement("fieldset");
  const legend = document.createElement("legend");
  legend.textContent = title;
  field.appendChild(legend);
  const description = document.createElement("p");
  description.className = "blind-hint";
  description.textContent = hint;
  field.appendChild(description);
  const options = document.createElement("div");
  options.className = "blind-scores";
  for (let score = 1; score <= 5; score++) {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "radio";
    input.name = `${answer.letter}-${criterion}`;
    input.value = score;
    input.checked = answer[criterion] === score;
    input.setAttribute("aria-label", `Відповідь ${answer.letter}: ${title}, ${score} з 5`);
    input.addEventListener("change", () => {
      pending = { item_id: session.items[position].id, letter: answer.letter, criterion, score };
      saveRating();
    });
    const number = document.createElement("span");
    number.textContent = score;
    label.append(input, number);
    options.appendChild(label);
  }
  field.appendChild(options);
  return field;
}

function render() {
  ui.intro.hidden = true;
  ui.finished.hidden = true;
  ui.work.hidden = false;
  const item = session.items[position];
  ui.position.textContent = `Завдання ${position + 1} / ${session.items.length}`;
  ui.task.textContent = item.task;
  ui.answers.replaceChildren();
  for (const answer of item.answers) {
    const card = document.createElement("article");
    card.className = "blind-answer";
    const heading = document.createElement("h2");
    heading.textContent = `Відповідь ${answer.letter}`;
    const text = document.createElement("p");
    text.className = "blind-response";
    text.textContent = answer.text || "(Порожня відповідь)";
    card.append(heading, text,
      ratingControl(answer, "fluency", "Мовлення", "Природна, граматична українська"),
      ratingControl(answer, "correctness", "Правильність", "Відповідність завданню, точність фактів"));
    ui.answers.appendChild(card);
  }
  progress();
}

async function finish() {
  retryAction = finish;
  saving = true;
  ui.intro.hidden = true;
  ui.finished.hidden = true;
  ui.retry.hidden = true;
  ui.error.hidden = true;
  ui.new.disabled = true;
  ui.status.textContent = "Збереження результатів…";
  progress();
  try {
    const result = await post("/api/blind/finish", {});
    ui.work.hidden = true;
    ui.finished.hidden = false;
    ui.saved.textContent = `Ваші оцінки збережено у ${result.saved_as}. Можна закрити сторінку.`;
    ui.status.textContent = "Усі оцінки збережено.";
    ui.finished.scrollIntoView({ block: "start" });
  } catch (error) {
    ui.status.textContent = "Не вдалося зберегти результати.";
    showError(error);
  } finally {
    saving = false;
    ui.new.disabled = false;
    progress();
  }
}

function showSession(value) {
  session = value;
  position = session.resume_index;
  ui.status.textContent = "";
  if (session.complete) finish();
  else render();
}

async function restore() {
  retryAction = restore;
  ui.start.disabled = true;
  ui.error.hidden = true;
  ui.retry.hidden = true;
  try {
    const saved = await request("/api/blind/session");
    if (saved.started) showSession(saved);
  } catch (error) {
    showError(error);
  } finally {
    ui.start.disabled = false;
  }
}

async function start(newSession = false) {
  retryAction = () => start(newSession);
  ui.start.disabled = true;
  ui.new.disabled = true;
  ui.retry.hidden = true;
  ui.error.hidden = true;
  ui.status.textContent = "Завантаження…";
  try {
    showSession(await post("/api/blind/session", { new: newSession }));
  } catch (error) {
    ui.status.textContent = "Не вдалося завантажити завдання.";
    showError(error);
  } finally {
    ui.start.disabled = false;
    ui.new.disabled = false;
  }
}

async function saveRating() {
  retryAction = saveRating;
  saving = true;
  progress();
  ui.error.hidden = true;
  ui.retry.hidden = true;
  ui.status.textContent = "Збереження…";
  try {
    const result = await post("/api/blind/rating", pending);
    const item = session.items.find(item => item.id === pending.item_id);
    item.answers.find(answer => answer.letter === pending.letter)[pending.criterion] = pending.score;
    Object.assign(session, result);
    pending = null;
    ui.status.textContent = "Збережено.";
  } catch (error) {
    ui.status.textContent = "Оцінку ще не збережено.";
    showError(error);
  } finally {
    saving = false;
    progress();
  }
}

ui.start.addEventListener("click", () => start());
ui.new.addEventListener("click", () => start(true));
ui.retry.addEventListener("click", () => retryAction());
ui.previous.addEventListener("click", () => { position--; render(); });
ui.next.addEventListener("click", () => {
  if (position < session.items.length - 1) {
    position++;
    render();
    ui.work.scrollIntoView({ block: "start" });
  }
  else if (session.complete) finish();
});
ui.review.addEventListener("click", () => { position = 0; render(); });
window.addEventListener("beforeunload", event => {
  if (pending) { event.preventDefault(); event.returnValue = ""; }
});
restore();
