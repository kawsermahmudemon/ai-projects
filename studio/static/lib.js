// Small helpers shared by every page.

/** Create an element: h("p", { class: "soft" }, "text", child). Text is never parsed as HTML. */
export function h(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (value === false || value === null || value === undefined) continue;
    if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else if (key === "vars") for (const [name, v] of Object.entries(value)) node.style.setProperty(name, v);
    else if (key in node && typeof value !== "string") node[key] = value;
    else node.setAttribute(key, value === true ? "" : value);
  }
  node.append(...children.flat().filter((child) => child !== null && child !== undefined && child !== false));
  return node;
}

/** Call the API. Failures become Errors whose message can be shown as it is. */
export async function call(path, { json, form, method, headers = {}, signal } = {}) {
  let response;
  try {
    response = await fetch(`/api/${path}`, {
      method: method ?? (json || form ? "POST" : "GET"),
      headers: json ? { "Content-Type": "application/json", ...headers } : headers,
      body: json ? JSON.stringify(json) : form,
      signal,
    });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("The server cannot be reached. Check your connection and try again.");
  }
  if (response.ok) return response;
  const body = await response.json().catch(() => ({}));
  const error = new Error(body.detail || (response.status === 413 && "The file is too large. Use a smaller one.") || `The server answered with error ${response.status}.`);
  error.status = response.status;
  throw error;
}

export const getJson = async (path, options) => (await call(path, options)).json();

export function formData(values) {
  const form = new FormData();
  for (const [key, value] of Object.entries(values)) if (value !== null && value !== undefined) form.append(key, value);
  return form;
}

/** Scale a photo down before sending it. Phone photos are far larger than the models need. */
export async function shrinkPhoto(file, longest = 1280) {
  try {
    const bitmap = await createImageBitmap(file);
    const scale = Math.min(1, longest / Math.max(bitmap.width, bitmap.height));
    if (scale === 1 && file.size < 2e6) return file;
    const canvas = h("canvas", { width: Math.round(bitmap.width * scale), height: Math.round(bitmap.height * scale) });
    const context = canvas.getContext("2d");
    context.fillStyle = "#fff"; context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
    return new File([await new Promise((done) => canvas.toBlob(done, "image/jpeg", 0.9))], "photo.jpg");
  } catch { return file; } // the server explains what is wrong with it
}

/** A line that reports progress and errors, and is read out by screen readers. */
export function statusLine() {
  const node = h("p", { class: "status", role: "status" });
  return {
    node,
    say(text = "") { node.className = "status"; node.textContent = text; },
    fail(error) { if (error.name !== "AbortError") { node.className = "status bad"; node.textContent = error.message; } },
  };
}

/** Disable a button and report progress while `work` runs. */
export async function busy(button, status, message, work) {
  button.disabled = true;
  status.say(message);
  try { await work(); if (status.node.textContent === message) status.say(); }
  catch (error) { status.fail(error); }
  finally { button.disabled = false; }
}

export const percent = (value, digits = 0) => `${(value * 100).toFixed(digits)}%`;

/** Horizontal bars. Items: { label, value, text, tone }. */
export function bars(items, { labelWidth = "9rem", max } = {}) {
  const top = max ?? Math.max(...items.map((item) => Math.abs(item.value)), 1e-9);
  return h("dl", { class: "bars", vars: { "--label": labelWidth } }, items.map((item) => {
    const bar = h("i");
    bar.style.width = `${Math.min(100, (Math.abs(item.value) / top) * 100)}%`;
    return h("div", { class: item.tone ?? "" }, h("dt", { title: item.label }, item.label), h("dd", {}, bar), h("dd", {}, item.text ?? percent(item.value)));
  }));
}

/** Radio buttons drawn as a row of choices. */
export function choices(legend, options, selected, onchange) {
  const name = `c${Math.random().toString(36).slice(2)}`;
  return h("fieldset", { class: "choices" }, h("legend", {}, legend), options.map(([value, label]) =>
    h("label", {}, h("input", { type: "radio", name, value, checked: value === selected, onchange: () => onchange(value) }), h("span", {}, label))));
}

export function slider(label, { min, max, step, value, format = String }) {
  const output = h("output", {}, format(value));
  const input = h("input", { type: "range", min: String(min), max: String(max), step: String(step), value: String(value) });
  input.addEventListener("input", () => { output.textContent = format(Number(input.value)); });
  return { node: h("label", { class: "field" }, h("span", {}, label, output), input), get value() { return Number(input.value); } };
}

export function filePicker(label, accept, onpick) {
  const input = h("input", { type: "file", accept, "aria-label": label });
  input.addEventListener("change", () => { const file = input.files[0]; input.value = ""; if (file) onpick(file); });
  return h("span", { class: "button quiet file" }, label, input);
}

export function intro(title, text) {
  return h("div", { class: "intro" }, h("h1", {}, title), h("p", { class: "soft" }, text));
}

/** Paint a 28x28 greyscale picture, given as bytes, on a canvas. */
export function paintGrey(canvas, bytes, offset = 0) {
  canvas.width = canvas.height = 28;
  const context = canvas.getContext("2d");
  const picture = context.createImageData(28, 28);
  for (let i = 0; i < 784; i++) {
    const value = bytes[offset + i];
    picture.data.set([value, value, value, 255], i * 4);
  }
  context.putImageData(picture, 0, 0);
}
