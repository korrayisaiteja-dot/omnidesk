/**
 * OmniDesk pickers: a small, dependency-free UI module for rich chat widgets.
 *
 * It knows nothing about the chat app. Give it a widget object (the JSON the
 * server returns) and a callback, and it gives you back a DOM element:
 *
 *   import { renderWidget } from "/static/pickers/pickers.js";
 *   const el = renderWidget(widget, ({ action, value, label }) => send(action, value, label));
 *   container.appendChild(el);
 *
 * Widget types: list_picker, time_picker, quick_replies, confirm, card.
 * After the user picks, the widget locks itself so the same choice can't be sent twice.
 */

const h = (tag, cls, text) => {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (text != null) el.textContent = text;
  return el;
};

/** Disable every button in a widget and highlight the one that was chosen. */
export function lock(widgetEl, chosenBtn) {
  widgetEl.querySelectorAll("button").forEach((b) => (b.disabled = true));
  widgetEl.classList.add("pk-used");
  if (chosenBtn) chosenBtn.classList.add("pk-picked");
}

function choose(root, btn, widget, item, onPick, label = item.title) {
  lock(root, btn);
  onPick?.({ action: widget.action, value: item.id, label, item, widget });
}

export function ListPicker(widget, onPick) {
  const root = h("div", "pk pk-list-wrap");
  if (widget.title) root.appendChild(h("div", "pk-title", widget.title));
  const list = h("div", "pk-list");
  list.setAttribute("role", "listbox");
  for (const item of widget.items || []) {
    const b = h("button");
    b.setAttribute("role", "option");
    const left = h("span");
    left.appendChild(h("div", "pk-t", item.title));
    if (item.subtitle) left.appendChild(h("div", "pk-s", item.subtitle));
    b.appendChild(left);
    if (item.badge) b.appendChild(h("span", "pk-badge", item.badge));
    b.onclick = () => choose(root, b, widget, item, onPick);
    list.appendChild(b);
  }
  root.appendChild(list);
  return root;
}

function buttonRow(cls) {
  return (widget, onPick) => {
    const root = h("div", "pk");
    if (widget.title) root.appendChild(h("div", "pk-title", widget.title));
    const row = h("div", cls);
    for (const item of widget.items || []) {
      const b = h("button", null, item.title);
      b.onclick = () => choose(root, b, widget, item, onPick);
      row.appendChild(b);
    }
    root.appendChild(row);
    return root;
  };
}

export const QuickReplies = buttonRow("pk-chips");
export const Confirm = buttonRow("pk-confirm");

/** Time picker: items carry the day in `subtitle` and the time in `title`. */
export function TimePicker(widget, onPick) {
  const root = h("div", "pk");
  if (widget.title) root.appendChild(h("div", "pk-title", widget.title));
  const items = widget.items || [];
  const days = [...new Set(items.map((i) => i.subtitle))];
  const tabs = h("div", "pk-days");
  const grid = h("div", "pk-times");
  const show = (day) => {
    tabs.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.day === day)));
    grid.replaceChildren();
    for (const item of items.filter((i) => i.subtitle === day)) {
      const b = h("button", null, item.title);
      b.onclick = () => choose(root, b, widget, item, onPick, `${item.subtitle}, ${item.title}`);
      grid.appendChild(b);
    }
  };
  for (const day of days) {
    const b = h("button", null, day);
    b.type = "button";
    b.dataset.day = day;
    b.onclick = () => show(day);
    tabs.appendChild(b);
  }
  root.append(tabs, grid);
  if (days.length) show(days[0]);
  return root;
}

export function Card(widget) {
  const root = h("div", "pk");
  const card = h("div", "pk-card");
  if (widget.title) card.appendChild(h("h4", null, widget.title));
  const dl = h("dl");
  for (const [k, v] of widget.fields || []) {
    dl.append(h("dt", null, k), h("dd", null, v));
  }
  card.appendChild(dl);
  root.appendChild(card);
  return root;
}

const RENDERERS = {
  list_picker: ListPicker,
  time_picker: TimePicker,
  quick_replies: QuickReplies,
  confirm: Confirm,
  card: Card,
};

/** Render any widget. Unknown types render nothing (forward compatible). */
export function renderWidget(widget, onPick) {
  const fn = RENDERERS[widget?.type];
  return fn ? fn(widget, onPick) : document.createComment(`unknown widget ${widget?.type}`);
}

/** Make every widget inside `container` read-only (e.g. when restoring old chat HTML). */
export function lockAll(container) {
  container.querySelectorAll(".pk button").forEach((b) => (b.disabled = true));
}

export const WIDGET_TYPES = Object.keys(RENDERERS);
