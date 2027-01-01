// The drawing pad and its live prediction, used on the front page and the Digits page.
import { bars, call, formData, h, paintGrey, percent, statusLine } from "../lib.js";

export function drawingPad(onresult = () => {}) {
  const canvas = h("canvas", { width: 560, height: 560, "aria-label": "Drawing pad. Draw one digit from 0 to 9 with the mouse or a finger." });
  const context = canvas.getContext("2d");
  const hint = h("p", {}, "Draw a digit from 0 to 9");
  const pad = h("div", { class: "pad" }, canvas, hint);
  const digit = h("div", { class: "digit none", "aria-hidden": "true" }, "?");
  const chart = h("div", { class: "digits-bars" });
  const status = statusLine();
  let last = null, dirty = false, timer = 0, request = null;

  const showBars = (values) => {
    const best = values.indexOf(Math.max(...values));
    chart.replaceChildren(bars(values.map((value, i) => ({ label: String(i), value, tone: values[i] > 0 && i === best ? "top" : "" })), { labelWidth: "1rem", max: 1 }));
  };
  const clear = () => {
    context.clearRect(0, 0, 560, 560);
    clearTimeout(timer); request?.abort();
    dirty = false; hint.hidden = false;
    digit.textContent = "?"; digit.className = "digit none";
    showBars(Array(10).fill(0)); status.say(); onresult(null);
  };
  const recognise = async (blob) => {
    request?.abort();
    request = new AbortController();
    try {
      const result = await (await call("digits/predict", { form: formData({ image: new File([blob], "digit.png") }), signal: request.signal })).json();
      digit.textContent = result.digit; digit.className = "digit";
      showBars(result.probabilities);
      const sure = result.probabilities[result.digit];
      status.say(sure < 0.6 ? `Looks like a ${result.digit}, but it is not sure.` : `Recognised ${result.digit}, ${percent(sure)} sure.`);
      onresult(result);
    } catch (error) { status.fail(error); }
  };
  const submit = () => {
    // The strokes are transparent on the pad, so put them on white before sending.
    const copy = h("canvas", { width: 280, height: 280 });
    const paper = copy.getContext("2d");
    paper.fillStyle = "#fff"; paper.fillRect(0, 0, 280, 280); paper.drawImage(canvas, 0, 0, 280, 280);
    copy.toBlob(recognise);
  };
  const point = (event) => {
    const box = canvas.getBoundingClientRect();
    return [((event.clientX - box.left) / box.width) * 560, ((event.clientY - box.top) / box.height) * 560];
  };
  const line = (from, to) => {
    context.strokeStyle = "#17224d"; context.lineWidth = 42; context.lineCap = "round";
    context.beginPath(); context.moveTo(...from); context.lineTo(...to); context.stroke();
  };
  pad.addEventListener("pointerdown", (event) => {
    if (event.button) return;
    pad.setPointerCapture(event.pointerId);
    hint.hidden = true; dirty = true; clearTimeout(timer);
    last = point(event); line(last, last);
  });
  pad.addEventListener("pointermove", (event) => {
    if (!last) return;
    for (const step of event.getCoalescedEvents?.() ?? [event]) { const next = point(step); line(last, next); last = next; }
  });
  const lift = () => { if (last && dirty) { last = null; timer = setTimeout(submit, 180); } };
  pad.addEventListener("pointerup", lift);
  pad.addEventListener("pointercancel", lift);
  clear();
  return { pad, clear, recognise, status, verdict: h("div", { class: "verdict" }, digit, chart) };
}

/** Show what the network received and which strokes counted for or against its answer. */
export function explanation() {
  const seen = h("img", { class: "pixels", alt: "The drawing after it was scaled to 28 by 28 pixels" });
  const evidence = h("canvas", { class: "pixels", role: "img", "aria-label": "Map of the evidence for the answer" });
  const node = h("div", { class: "pair", hidden: true },
    h("figure", {}, seen, h("figcaption", {}, "What the network receives: 28 by 28 pixels")),
    h("figure", {}, evidence, h("figcaption", {}, "Blue areas spoke for the answer, red areas against it")));
  return {
    node,
    show(result) {
      node.hidden = !result;
      if (!result) return;
      seen.src = result.network_input;
      paintGrey(evidence, new Uint8Array(784));
      const context = evidence.getContext("2d");
      const picture = context.createImageData(28, 28);
      for (let i = 0; i < 784; i++) {
        const value = result.evidence[i / 28 >> 1][(i % 28) >> 1];
        const strength = Math.min(1, Math.abs(value));
        const colour = value > 0 ? [70, 120, 255] : [235, 80, 50];
        picture.data.set([...colour.map((c) => c * strength), 255], i * 4);
      }
      context.putImageData(picture, 0, 0);
    },
  };
}
