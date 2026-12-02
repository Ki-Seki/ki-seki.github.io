// Shows the CV: reads cv.yaml (the content) and i18n.js (the page's own words)
// and writes the page. The language follows the browser. The address can ask for:
//   ?lang=zh or ?lang=en    one language, whatever the browser's
//   ?contact                also the phone number and the e-mail address
import WORDS from "./i18n.js";
import { load } from "./vendor/js-yaml.esm.min.mjs";

const params = new URLSearchParams(location.search);
const asked = params.get("lang");
const lang = asked === "zh" || asked === "en" ? asked : (navigator.language || "").toLowerCase().startsWith("zh") ? "zh" : "en";
const withContact = params.has("contact");
const W = WORDS[lang];
const BAR = " | ";

// Where cv.yaml is kept on GitHub. The footer's "last updated" is the day of the
// last commit that changed it there.
const SOURCE = { repo: "Ki-Seki/ki-seki.github.io", path: "static/features/cv/cv.yaml" };

// The marks of GitHub and Google, from Simple Icons (CC0).
const ICON = {
  github:
    '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 17.7c-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 22.092 24 17.592 24 12.297c0-6.627-5.373-12-12-12"/></svg>',
  google:
    '<svg class="icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M12.48 10.92v3.28h7.84c-.24 1.84-.853 3.187-1.787 4.133-1.147 1.147-2.933 2.4-6.053 2.4-4.827 0-8.6-3.893-8.6-8.72s3.773-8.72 8.6-8.72c2.6 0 4.507 1.027 5.907 2.347l2.307-2.307C18.747 1.44 16.133 0 12.48 0 5.867 0 .307 5.387.307 12s5.56 12 12.173 12c3.573 0 6.267-1.173 8.373-3.36 2.16-2.16 2.84-5.213 2.84-7.667 0-.76-.053-1.467-.173-2.053H12.48z"/></svg>',
};

// ---------------------------------------------------------------- small helpers

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);

// A text of cv.yaml in the language of the page: written once, or once per language.
const t = (v) => (typeof v === "string" ? v : v[lang]);

const a = (href, html) => `<a href="${esc(href)}">${html}</a>`;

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
  const first = [...(withContact ? [esc(p.phone), a("mailto:" + p.email, esc(p.email))] : []), a(p.website, esc(bare(p.website)))];
  const second = [`${ICON.github} ${a(p.github, esc(bare(p.github)))}`, `${ICON.google} ${a(p.scholar, esc(W.scholar))}`];
  return (
    `<h1>${esc(t(p.name))}</h1>` +
    `<p class="contact">${first.join(BAR)}</p>` +
    `<p class="contact">${second.join(BAR)}</p>`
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
    const links = Object.keys(W.link_kinds).filter((kind) => e.links && e.links[kind]);
    return (
      head(esc(e.title), e.year, meta.join(BAR), "") +
      bullets(
        [
          label(W.authors) + authors.join(", "),
          label(W.contribution) + inline(t(e.contribution)),
          links.length ? label(W.links) + links.map((kind) => a(e.links[kind], esc(W.link_kinds[kind]))).join(BAR) : "",
        ].filter(Boolean),
      )
    );
  },

  open_source: (e) =>
    head(`${a(e.url, esc(e.name))}: ${esc(e.tagline)}`, span(e), [esc(t(e.role)), "★ " + esc(e.stars)].join(BAR), a(e.url, ICON.github)) +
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
  return `<section><h2>${title}</h2>${body}</section>`;
}

// ---------------------------------------------------------------- the footer

// The foot of the page: what the marks after the authors' names mean, and the day
// the content last changed (as "2026-12-02"), left out while that day is not known.
function footer(changed) {
  const marks = Object.entries(W.author_marks).map(([mark, meaning]) => `<span><sup>${mark}</sup> ${esc(meaning)}</span>`);
  const [, year, month, day] = changed.match(/^(\d{4})-(\d{2})-(\d{2})$/) || [];
  const when = year ? fill(W.day, { year, month: esc(W.months[Number(month) - 1]), day: Number(day) }) : "";
  return `<p class="legend">${marks.join(" ")}</p>` + (when ? `<p>${fill(W.updated, { date: when })}</p>` : "");
}

// What this browser remembers of GitHub's answer: {day: "2026-12-02", asked: a time}.
function remembered() {
  try {
    return JSON.parse(localStorage.getItem("cv-last-changed")) || {};
  } catch {
    return {};
  }
}

// The day, in Beijing, of the last commit on GitHub that changed cv.yaml. GitHub is
// asked at most once an hour; "" when it cannot say and nothing is remembered.
async function lastChanged() {
  const memo = remembered();
  if (memo.day && Date.now() - memo.asked < 3600e3) return memo.day;
  try {
    const api = `https://api.github.com/repos/${SOURCE.repo}/commits?per_page=1&path=${encodeURIComponent(SOURCE.path)}`;
    const response = await fetch(api, { signal: AbortSignal.timeout(8000) });
    if (!response.ok) throw new Error(`GitHub: ${response.status}`);
    const [last] = await response.json();
    const parts = new Intl.DateTimeFormat("en-US", { timeZone: "Asia/Shanghai", year: "numeric", month: "2-digit", day: "2-digit" }).formatToParts(
      new Date(last.commit.committer.date),
    );
    const part = (type) => parts.find((p) => p.type === type).value;
    const day = `${part("year")}-${part("month")}-${part("day")}`;
    try {
      localStorage.setItem("cv-last-changed", JSON.stringify({ day, asked: Date.now() }));
    } catch {
      // a browser that will not remember asks again next time
    }
    return day;
  } catch {
    return memo.day || "";
  }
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
