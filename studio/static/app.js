// Routing between pages. Each page module exports render(main) and may return a clean-up function.
import { h } from "./lib.js";

export const PAGES = [
  ["digits", "Digits"], ["vision", "Vision"], ["images", "Image maker"], ["writer", "Writer"],
  ["tables", "Tables"], ["text", "Text"], ["chat", "Chat"],
];
const main = document.getElementById("main");
const nav = document.getElementById("nav");
nav.append(...PAGES.map(([id, title]) => h("a", { href: `#/${id}`, id: `nav-${id}` }, title)));
let cleanUp = null;
let visit = 0;

async function show() {
  const wanted = location.hash.replace(/^#\/?/, "");
  if (wanted === "main") return;
  const page = PAGES.find(([id]) => id === wanted);
  const current = ++visit;
  const name = page ? page[0] : "home";
  let module;
  try { module = await import(`./pages/${name}.js`); }
  catch {
    main.replaceChildren(h("p", { class: "status bad" }, "This page could not be loaded. Reload to try again."));
    return;
  }
  if (current !== visit) return;
  cleanUp?.();
  document.title = page ? `${page[1]}, AI Projects` : "AI Projects";
  for (const link of nav.children) {
    if (link.id === `nav-${name}`) { link.setAttribute("aria-current", "page"); link.scrollIntoView({ block: "nearest", inline: "nearest" }); }
    else link.removeAttribute("aria-current");
  }
  main.replaceChildren();
  cleanUp = module.render(main) ?? null;
  if (current > 1) { scrollTo(0, 0); main.focus({ preventScroll: true }); }
}
addEventListener("hashchange", show);
show();
