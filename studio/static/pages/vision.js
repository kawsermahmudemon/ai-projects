import { bars, busy, call, choices, filePicker, formData, getJson, h, intro, shrinkPhoto, statusLine } from "../lib.js";

const LIVE_LIMIT = 120_000;
const HELP = {
  objects: "Finds 80 kinds of everyday objects.",
  explain: "Names the picture and colours the area that led to the name.",
  pose: "Marks the joints of up to six people.",
  anonymise: "Covers faces with a coarse mosaic. Check the result before you share it, because a face can be missed.",
  portrait: "Keeps the subject sharp and blurs what is behind it.",
  cutout: "Replaces everything behind the subject with white.",
  hologram: "Redraws the subject as glowing lines.",
  heatmap: "Colours the picture by brightness. It looks thermal but does not measure heat.",
};

export function render(main) {
  let mode = "objects", source = null, stream = null, live = false, request = null;
  const status = statusLine();
  const picture = h("img", { alt: "Result", hidden: true });
  const empty = h("p", {}, "Add a photo or start the camera to see a result here.");
  const help = h("p", { class: "soft" }, HELP[mode]);
  const findings = h("div");
  const modes = h("div");
  const video = h("video", { playsInline: true, muted: true, hidden: true });
  const save = h("a", { class: "button quiet", download: "result.jpg", hidden: true }, "Save the result");
  const compare = h("button", { class: "quiet", hidden: true, "aria-pressed": "false" }, "Show the original");
  let result = null, original = null;

  const paint = (body) => {
    result = body.image;
    picture.src = result; picture.hidden = false; empty.hidden = true;
    save.href = result; save.hidden = false; compare.hidden = live;
    compare.setAttribute("aria-pressed", "false"); compare.textContent = "Show the original";
    findings.replaceChildren(body.findings.length
      ? bars(body.findings.slice(0, 12).map((f) => ({ label: f.label, value: f.score, tone: "top" })), { max: 1 })
      : h("p", { class: "soft" }, { objects: "No known objects found.", pose: "No people found.", anonymise: "No faces found.", heatmap: "No known objects found." }[mode] ?? ""));
  };
  compare.addEventListener("click", () => {
    const showing = compare.getAttribute("aria-pressed") === "true";
    compare.setAttribute("aria-pressed", String(!showing));
    picture.src = showing ? result : original;
    compare.textContent = showing ? "Show the original" : "Show the result";
  });
  const apply = async () => {
    if (!source || live) return;
    request?.abort(); request = new AbortController();
    status.say("Working on it. The first picture in a mode can take longer while its model loads.");
    try {
      const body = await (await call("vision/apply", { form: formData({ image: source, mode }), signal: request.signal })).json();
      paint(body); status.say(`Done in ${(body.milliseconds / 1000).toFixed(2)} seconds.`);
    } catch (error) { status.fail(error); }
  };
  const use = (file) => {
    stop(); source = file;
    if (original) URL.revokeObjectURL(original);
    original = URL.createObjectURL(file);
    apply();
  };
  const stop = () => {
    live = false; stream?.getTracks().forEach((track) => track.stop()); stream = null;
    camera.textContent = "Start the camera";
  };
  const loop = async () => {
    const frame = h("canvas");
    let started = performance.now();
    const end = started + LIVE_LIMIT;
    while (live) {
      if (performance.now() > end) { stop(); status.say("The camera stopped after two minutes. Start it again to go on."); return; }
      if (!video.videoWidth || document.hidden) { await new Promise((done) => setTimeout(done, 100)); continue; }
      const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
      frame.width = video.videoWidth * scale; frame.height = video.videoHeight * scale;
      const context = frame.getContext("2d");
      context.translate(frame.width, 0); context.scale(-1, 1); context.drawImage(video, 0, 0, frame.width, frame.height);
      const blob = await new Promise((done) => frame.toBlob(done, "image/jpeg", 0.8));
      try {
        const body = await getJson("vision/apply", { form: formData({ image: new File([blob], "frame.jpg"), mode }) });
        if (!live) return;
        paint(body);
        const now = performance.now();
        status.say(`${(1000 / (now - started)).toFixed(1)} pictures per second`); started = now;
      } catch (error) {
        if (error.status === 429) { await new Promise((done) => setTimeout(done, 1500)); continue; }
        stop(); status.fail(error);
      }
    }
  };
  const camera = h("button", { onclick: () => {
    if (live) { stop(); status.say("Camera stopped."); return; }
    busy(camera, status, "Waiting for the camera.", async () => {
      if (!navigator.mediaDevices?.getUserMedia) throw new Error("The camera only works on a secure (https) address or on localhost.");
      try { stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280 } }); }
      catch { throw new Error("The camera could not be opened. Allow camera access in the browser and try again."); }
      video.srcObject = stream; await video.play();
      live = true; camera.textContent = "Stop the camera"; loop();
    });
  } }, "Start the camera");
  const sample = (name, title) => h("button", { class: "quiet", onclick: async () => {
    try { use(new File([await (await fetch(name)).blob()], name)); } catch { status.fail(new Error("The example could not be loaded.")); }
  } }, title);

  main.append(
    intro("Vision", "Choose what to do, then add a photo or switch on your camera."),
    h("div", { class: "split" },
      h("div", { class: "stack" }, modes, help,
        h("div", { class: "row" }, camera, filePicker("Add a photo", "image/*", async (file) => use(await shrinkPhoto(file)))),
        h("div", { class: "row" }, sample("sample-dog.jpg", "Try the dog"), sample("sample-astronaut.jpg", "Try the astronaut")),
        status.node, findings),
      h("div", { class: "stack" }, h("div", { class: "stage" }, empty, picture), h("div", { class: "row" }, compare, save), video)));
  getJson("vision/modes").then((body) => modes.append(choices("Mode", body.modes.map((m) => [m.id, m.title]), mode, (value) => {
    mode = value; help.textContent = HELP[value] ?? ""; apply();
  }))).catch(status.fail);
  return () => { stop(); request?.abort(); if (original) URL.revokeObjectURL(original); };
}
