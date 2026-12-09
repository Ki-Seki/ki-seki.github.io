// Shows the CV: reads cv.yaml (the content) and i18n.js (the page's own words)
// and writes the page. The language follows the browser. The address can ask for:
//   ?lang=zh or ?lang=en    one language, whatever the browser's
//   ?contact                also the phone number and the e-mail address
import ICONS from "./icons.js";
import WORDS from "./i18n.js";
import { load } from "./vendor/js-yaml.esm.min.mjs";

const params = new URLSearchParams(location.search);
const asked = params.get("lang");
const lang = asked === "zh" || asked === "en" ? asked : (navigator.language || "").toLowerCase().startsWith("zh") ? "zh" : "en";
const withContact = params.has("contact");
const W = WORDS[lang];
// The bar between two things on one line; the style sheet gives it a width of its own.
const BAR = ' <span class="bar">|</span> ';

// Where cv.yaml is kept on GitHub. The footer's "last updated" is the day of the
// last commit that changed it there.
const SOURCE = { repo: "Ki-Seki/ki-seki.github.io", path: "static/features/cv/cv.yaml" };

// The icon that stands for each kind of link of a paper.
const LINK_ICON = {
  paper: "book",
  code: "github",
  dataset: "huggingface",
  models: "huggingface",
  models_dataset: "huggingface",
  dataset_creation: "tools",
  package: "pypi",
  website: "globe",
  game: "gamepad",
  blog: "pennib",
};

// ---------------------------------------------------------------- small helpers

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

// A text of cv.yaml in the language of the page: written once, or once per language.
const t = (v) => (typeof v === "string" ? v : v[lang]);

const a = (href, html) => `<a href="${esc(href)}">${html}</a>`;

const icon = (name) => `<svg class="icon" viewBox="${ICONS[name].box}" aria-hidden="true"><path d="${ICONS[name].d}"/></svg>`;

// A link shown as an icon alone: its name appears when the pointer rests on it, and is read out by screen readers.
const iconLink = (href, name, title) => `<a href="${esc(href)}" title="${esc(title)}" aria-label="${esc(title)}">${icon(name)}</a>`;

// An address as it reads without "https://" and the last slash.
const bare = (url) => url.replace(/^https?:\/\//, "").replace(/\/$/, "");

// "{venue} (Under Review)" + {venue: ...}: the pattern is text, the values are HTML.
const fill = (pattern, values) => esc(pattern).replace(/\{(\w+)\}/g, (_, k) => values[k]);

const label = (name) => `<strong>${esc(name + W.colon)}</strong>`;

// **bold**, *italic*, a typographic apostrophe after a letter, and compounds
// such as "pre-training" or "CI/CD" kept on one line, as the PDF kept them.
const emphasis = (s) =>
  esc(s)
    .replace(/[A-Za-z0-9][A-Za-z0-9.+]*(?:[-/][A-Za-z0-9.+]+)+/g, '<span class="nb">$&</span>')
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\*(.+?)\*/g, "<em>$1</em>")
    .replace(/(\p{L})'/gu, "$1’");

// The markup of a text: [words](address) around **bold** and *italic*.
function inline(s) {
  let out = "";
  let last = 0;
  for (const m of s.matchAll(/\[([^\]]+)\]\(([^)\s]+)\)/g)) {
    out += emphasis(s.slice(last, m.index)) + a(m[2], emphasis(m[1]));
    last = m.index + m[0].length;
  }
  return out + emphasis(s.slice(last));
}

function date(d) {
  if (d === "present") return esc(W.present);
  const [year, month] = d.split("-");
  return month ? fill(W.date, { year, month: esc(W.months[Number(month) - 1]) }) : year;
}

const span = (e) => [e.start, e.end].filter(Boolean).map(date).join(" - ");

function people(list, one, many) {
  const names = list.map((p) => {
    const name = p.url ? a(p.url, esc(t(p.name))) : esc(t(p.name));
    return p.title ? fill(W.titles[p.title], { name }) : name;
  });
  return esc(W[list.length > 1 ? many : one] + W.colon) + names.join(esc(W.and));
}

// ---------------------------------------------------------------- the header

function masthead(p) {
  const first = [
    ...(withContact ? [`${icon("phone")} ${esc(p.phone)}`, `${icon("envelope")} ${a("mailto:" + p.email, esc(p.email))}`] : []),
    `${icon("globe")} ${a(p.website, esc(bare(p.website)))}`,
  ];
  const second = [`${icon("github")} ${a(p.github, esc(bare(p.github)))}`, `${icon("google")} ${a(p.scholar, esc(W.scholar))}`];
  return (
    `<h1>${esc(t(p.name))}</h1>` +
    `<p class="contact">${first.join(BAR)}</p>` +
    `<p class="contact">${second.join(BAR)}</p>` +
    (p.bio ? `<p class="bio">${inline(t(p.bio))}</p>` : "")
  );
}

// ---------------------------------------------------------------- the sections

// The two rows that head an entry: a name and a date, then a line about it and something on the right.
const head = (name, when, about, right) =>
  `<div class="row"><h3>${name}</h3><span class="when">${when}</span></div>` +
  `<div class="row about"><span>${about}</span><span>${right}</span></div>`;

const logo = (e) => `<img class="logo" src="${esc(e.logo)}" alt="">`;

const bullets = (items) => (items.length ? `<ul>${items.map((x) => `<li>${x}</li>`).join("")}</ul>` : "");

const RENDER = {
  education: (e) =>
    head(logo(e) + a(e.url, esc(t(e.school))), span(e), esc(t(e.degree)), esc(t(e.place))) +
    bullets([[esc(W.gpa) + esc(t(e.gpa)), people(e.advisors, "advisor", "advisors")].join(BAR), esc(W.focus + W.colon) + inline(t(e.focus))]),

  experience: (e) =>
    head(
      logo(e) + a(e.url, esc(t(e.org))),
      [span(e), esc(W.mode[e.mode])].join(BAR),
      [esc(t(e.role)) + (e.team ? esc(W.comma) + a(e.team.url, esc(t(e.team.name))) : ""), e.mentors ? people(e.mentors, "mentor", "mentors") : ""]
        .filter(Boolean)
        .join(BAR),
      esc(t(e.place)),
    ) + bullets(e.items.map((it) => `<strong>${inline(t(it.title))}${esc(W.colon)}</strong>${inline(t(it.text))}`)),

  papers: (e, cv) => {
    const authors = e.authors.map((author) => {
      const [, name, mark] = author.match(/^(.*?)([*†]?)$/);
      const shown = esc(name) + (mark ? `<sup${mark === "†" ? ' class="dagger"' : ""}>${mark}</sup>` : "");
      return name === cv.person.author_name ? `<strong>${shown}</strong>` : shown;
    });
    const venue = e.status ? fill(W.status[e.status], { venue: esc(e.venue) }) : esc(e.venue);
    const meta = [venue, esc(t(e.role)), e.cited ? fill(W.cited, { n: esc(e.cited) }) : ""].filter(Boolean);
    const links = Object.keys(W.link_kinds)
      .filter((kind) => e.links && e.links[kind])
      .map((kind) => iconLink(e.links[kind], LINK_ICON[kind], W.link_kinds[kind]));
    return (
      head(esc(e.title), e.year, meta.join(BAR), `<span class="links">${links.join("")}</span>`) +
      bullets([label(W.authors) + authors.join(", "), label(W.contribution) + inline(t(e.contribution))])
    );
  },

  open_source: (e) =>
    head(
      `${a(e.url, esc(e.name))}: ${esc(e.tagline)}`,
      span(e),
      [esc(t(e.role)), `${icon("star")} ${esc(e.stars)}`].join(BAR),
      `<span class="links">${iconLink(e.url, "github", W.link_kinds.code)}</span>`,
    ) +
    bullets(e.items.map((it) => inline(t(it.text)))),
};

// Sections whose entries are one line each: a name or a label, then a text.
const LINES = {
  products: (e) => `<strong>${a(e.url, esc(e.name))}${esc(W.colon)}</strong>${inline(t(e.text))}`,
  skills: (e) => label(t(e.label)) + inline(t(e.text)),
};

function section(key, sec, cv) {
  const body = LINES[key]
    ? `<ul class="lines">${sec.entries.map((e) => `<li>${LINES[key](e)}</li>`).join("")}</ul>`
    : `<ul class="entries">${sec.entries.map((e) => `<li class="entry">${RENDER[key](e, cv)}</li>`).join("")}</ul>`;
  // Small capitals as the PDF sets them: the lower-case letters as capitals of a smaller size.
  const title = esc(t(sec.title)).replace(/[a-z]+/g, '<span class="sc">$&</span>');
  // Beside the title of the papers: what the marks after the authors' names mean.
  const marks = Object.entries(W.author_marks).map(([mark, meaning]) => `<span><sup>${mark}</sup> ${esc(meaning)}</span>`);
  const legend = key === "papers" ? `<p class="legend">${marks.join(" ")}</p>` : "";
  return `<section><div class="heading"><h2>${title}</h2>${legend}</div>${body}</section>`;
}

// ---------------------------------------------------------------- the footer

// The foot of the page: the day the content last changed (given as "2026-12-02"),
// and nothing at all while that day is not known.
function footer(changed) {
  const [, year, month, day] = changed.match(/^(\d{4})-(\d{2})-(\d{2})$/) || [];
  if (!year) return "";
  return `<p>${fill(W.updated, { date: fill(W.day, { year, month: esc(W.months[Number(month) - 1]), day: Number(day) }) })}</p>`;
}

// What this browser remembers of asking GitHub: {day: "2026-12-02", asked: a time},
// with an empty day while GitHub has not been able to say.
function remembered() {
  try {
    return JSON.parse(localStorage.getItem("cv-last-changed")) || {};
  } catch {
    return {};
  }
}

// The day, in Beijing, of the last commit on GitHub that changed cv.yaml. GitHub is
// asked at most once an hour, whether or not it answered; "" while no day is known.
async function lastChanged() {
  const memo = remembered();
  const since = Date.now() - memo.asked;
  if (since >= 0 && since < 3600e3) return memo.day || "";
  let day = memo.day || "";
  try {
    const api = `https://api.github.com/repos/${SOURCE.repo}/commits?per_page=1&path=${encodeURIComponent(SOURCE.path)}`;
    const response = await fetch(api, { signal: AbortSignal.timeout(8000) });
    if (!response.ok) throw new Error(`GitHub: ${response.status}`);
    const [last] = await response.json();
    const parts = new Intl.DateTimeFormat("en-US", { timeZone: "Asia/Shanghai", year: "numeric", month: "2-digit", day: "2-digit" }).formatToParts(
      new Date(last.commit.committer.date),
    );
    const part = (type) => parts.find((p) => p.type === type).value;
    day = `${part("year")}-${part("month")}-${part("day")}`;
  } catch {
    // no answer this time: the day known before, if any, stands
  }
  try {
    localStorage.setItem("cv-last-changed", JSON.stringify({ day, asked: Date.now() }));
  } catch {
    // a browser that will not remember asks again next time
  }
  return day;
}

// ---------------------------------------------------------------- Chinese punctuation

// Chinese punctuation takes a little less room than a full square, as in the PDF:
// marks such as ，、。： and closing brackets, and opening brackets, are wrapped so that
// the style sheet can take away some of their blank side.
function tightenPunctuation(root) {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const nodes = [];
  while (walker.nextNode()) nodes.push(walker.currentNode);
  for (const node of nodes) {
    if (!/[，、。：；）》」』（《「『]/.test(node.data)) continue;
    const holder = document.createElement("span");
    holder.innerHTML = esc(node.data)
      .replace(/[，、。：；）》」』]/g, '<span class="pc">$&</span>')
      .replace(/[（《「『]/g, '<span class="po">$&</span>');
    node.replaceWith(...holder.childNodes);
  }
}

// ---------------------------------------------------------------- the page

async function show() {
  const main = document.querySelector("main");
  const foot = document.querySelector("footer");
  const asking = lastChanged();
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  try {
    // Always check with the server that the content is current: a copy the browser kept
    // may be older than the rest of the page.
    const response = await fetch("cv.yaml", { cache: "no-cache" });
    if (!response.ok) throw new Error(`cv.yaml: ${response.status}`);
    const cv = load(await response.text());
    document.title = W.page_title.replace("{name}", t(cv.person.name));
    document.querySelector("header").innerHTML = masthead(cv.person);
    main.innerHTML = Object.entries(cv)
      .filter(([key]) => key !== "person")
      .map(([key, sec]) => section(key, sec, cv))
      .join("");
    const known = remembered().day || "";
    foot.innerHTML = footer(known);
    if (lang === "zh") tightenPunctuation(document.body);
    // The page does not wait for GitHub: the day is added, or corrected, when the answer comes.
    asking.then((day) => {
      if (day === known) return;
      foot.innerHTML = footer(day);
      if (lang === "zh") tightenPunctuation(foot);
    });
  } catch (error) {
    main.innerHTML = `<p class="notice">${esc(W.load_failed)} <small>${esc(error.message)}</small></p>`;
    throw error;
  }
}

show();
