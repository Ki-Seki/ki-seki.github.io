import * as params from '@params';

// The search page (layouts/_default/search.html). This file stands in for
// PaperMod's own fastsearch.js.
//
// Words are looked for as they are written, in each page's title, tags,
// summary and text (and its translation), and a page ranks by where it has
// them, the title counting most. Only when no page has them does fuse.js look
// for close spellings. `#tag` in the query keeps only the pages with that
// tag, and a tag under the search box puts it there. The query is kept in the
// address (?q=), so coming back from a result finds the search as it was left.

const sInput = document.getElementById('searchInput');
const resList = document.getElementById('searchResults');
const tagList = document.querySelector('.search-tags');
const chips = [...tagList.querySelectorAll('a[data-tag]')];
const known = new Set(chips.map((chip) => chip.dataset.tag.toLowerCase()));

// where a word may be found, and what finding it there is worth
const FIELDS = [
    ['title', 8],
    ['tagline', 6],
    ['summary', 3],
    ['content', 1],
    ['translation', 1],
];

// how far from the words a close spelling may be, on fuse.js's scale from 0
// (the same) to 1; real misspellings come out well under this, the rest above
const CLOSE = 0.5;

let pages = []; // the search index, newest page first
let fuse; // for close spellings

// --- the query: words to look for, and #tags to keep

function parse(query) {
    const tags = [];
    const words = [];
    for (const token of query.trim().split(/\s+/)) {
        if (token.length > 1 && token.startsWith('#')) tags.push(token.slice(1).toLowerCase());
        else if (token && token !== '#') words.push(token);
    }
    return { tags, words };
}

// A tag that exists has to match exactly; anything else is a tag still being
// typed, and matches the tags that start with it
function tagged(page, tag) {
    const own = page.tags.map((name) => name.toLowerCase());
    return known.has(tag) ? own.includes(tag) : own.some((name) => name.startsWith(tag));
}

// A word in Latin letters or digits has to begin a word of the text ("agent"
// finds "agents" but not "reagent"), and a very short one has to be the whole
// word. Anything else, Chinese say, may stand anywhere.
function finder(word, flags = 'i') {
    const literal = word.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    const latin = /^[a-z0-9]+$/i.test(word);
    return new RegExp(latin ? `\\b${literal}${word.length < 3 ? '\\b' : ''}` : literal, flags);
}

// every word has to be somewhere in the page; each counts for the best place it is in
function score(page, finders) {
    let total = 0;
    for (const find of finders) {
        const hit = FIELDS.find(([field]) => find.test(page[field]));
        if (!hit) return 0;
        total += hit[1];
    }
    return total;
}

// null when nothing is asked (or the index is not here yet)
function search(query) {
    const { tags, words } = parse(query);
    if (!fuse || (!tags.length && !words.length)) return null;
    const within = pages.filter((page) => tags.every((tag) => tagged(page, tag)));
    if (!words.length) return { found: within, words };
    const finders = words.map((word) => finder(word));
    let found = within
        .map((page) => ({ page, score: score(page, finders) }))
        .filter((hit) => hit.score)
        .sort((a, b) => b.score - a.score) // equal scores stay newest first
        .map((hit) => hit.page);
    // no page has the words as written: a few with the closest spellings
    if (!found.length) {
        found = fuse
            .search(words.join(' '))
            .filter((result) => result.score <= CLOSE)
            .map((result) => result.item)
            .filter((page) => within.includes(page))
            .slice(0, 8);
    }
    return { found, words };
}

// --- a result: PaperMod's title row, then the text around the words found,
// and the page's date and kind

const escape = (text) => text.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);

// some 140 characters of the page, from a little before the first word found
// in it, with the words marked; its summary when the words are elsewhere
function snippet(page, words) {
    const finders = words.map((word) => finder(word));
    let text = page.summary || page.content;
    let at = 0;
    for (const field of ['content', 'translation', 'summary']) {
        const first = Math.min(...finders.map((find) => page[field].search(find)).filter((i) => i >= 0));
        if (first !== Infinity) {
            text = page[field];
            at = first;
            break;
        }
    }
    let start = Math.max(0, at - 40);
    if (start) {
        const space = text.indexOf(' ', start); // begin at a word, where there are spaces
        if (space >= 0 && space < at) start = space + 1;
    }
    const end = Math.min(text.length, start + 140);
    let piece = (start ? '…' : '') + text.slice(start, end) + (end < text.length ? '…' : '');
    if (words.length) {
        const all = new RegExp(words.map((word) => finder(word).source).join('|'), 'gi');
        piece = piece.replace(all, '\u0001$&\u0002');
    }
    return escape(piece).replaceAll('\u0001', '<mark>').replaceAll('\u0002', '</mark>');
}

function row(page, words) {
    // a page without a title goes by its first words
    const name = page.title || page.content.slice(0, 60) + (page.content.length > 60 ? '…' : '');
    const item = document.createElement('li');
    item.className = 'post-entry';
    const title = document.createElement('header');
    title.className = 'entry-header';
    title.textContent = name + ' »';
    const text = document.createElement('div');
    text.className = 'entry-content';
    text.innerHTML = snippet(page, words);
    const meta = document.createElement('footer');
    meta.className = 'entry-footer';
    meta.textContent = [page.date, page.kind].filter(Boolean).join(' · ');
    const link = document.createElement('a');
    link.href = page.permalink;
    link.setAttribute('aria-label', name);
    item.append(title, text, meta, link);
    return item;
}

function show(result) {
    if (!result) return resList.replaceChildren();
    if (!result.found.length) {
        const none = document.createElement('li');
        none.className = 'search-none';
        none.textContent = 'No results';
        return resList.replaceChildren(none);
    }
    resList.replaceChildren(...result.found.map((page) => row(page, result.words)));
}

function run() {
    const query = sInput.value.trim();
    show(search(query));
    const { tags } = parse(query);
    for (const chip of chips) {
        if (tags.includes(chip.dataset.tag.toLowerCase())) chip.setAttribute('aria-current', 'true');
        else chip.removeAttribute('aria-current');
    }
    history.replaceState(history.state, '', query ? '?q=' + encodeURIComponent(query) : location.pathname);
}

sInput.addEventListener('input', run);

// --- a tag under the box becomes the query's tag, in place of any other:
// the count on a tag is the number of pages it gives by itself, and tags
// picked together would mostly give none. A click on a tag that is in the
// query takes that one back and leaves the rest of the query as it is.

for (const chip of chips) {
    chip.addEventListener('click', (e) => {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return; // a new tab gets the tag's own page
        e.preventDefault();
        const tag = '#' + chip.dataset.tag;
        const tokens = sInput.value.trim().split(/\s+/).filter(Boolean);
        const mine = (token) => token.toLowerCase() === tag.toLowerCase();
        const aTag = (token) => token.length > 1 && token.startsWith('#');
        const next = tokens.some(mine)
            ? tokens.filter((token) => !mine(token))
            : [tag, ...tokens.filter((token) => !aTag(token))];
        sInput.value = next.join(' ');
        run();
        // the results come up under the box, which may be out of sight above
        if (sInput.getBoundingClientRect().top < 0) {
            const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
            scrollTo({ top: 0, behavior: calm ? 'auto' : 'smooth' });
        }
    });
}

// --- the tags used only once are folded away behind a button; one of them
// that is in the query stays in sight (search.css)

const once = tagList.querySelectorAll('.search-tag-once').length;
if (once && once < chips.length) {
    const more = document.createElement('button');
    more.type = 'button';
    const fold = (folded) => {
        tagList.classList.toggle('is-folded', folded);
        more.textContent = folded ? `${once} more` : 'fewer';
        more.setAttribute('aria-expanded', String(!folded));
    };
    more.addEventListener('click', () => fold(!tagList.classList.contains('is-folded')));
    const slot = document.createElement('li');
    slot.className = 'search-tags-more';
    slot.append(more);
    tagList.append(slot);
    fold(true);
}

// --- keys, as in PaperMod: down and up walk the results, right opens one,
// Escape starts over

function walkTo(link) {
    resList.querySelector('.focus')?.classList.remove('focus');
    if (!link) return sInput.focus();
    link.focus();
    link.parentElement.classList.add('focus');
}

sInput.addEventListener('focus', () => resList.querySelector('.focus')?.classList.remove('focus'));

document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
        sInput.value = '';
        run();
        sInput.focus();
        return;
    }
    const links = [...resList.querySelectorAll('a')];
    if (!links.length || !document.getElementById('searchbox').contains(document.activeElement)) return;
    const at = links.indexOf(document.activeElement); // -1 in the search box
    if (e.key === 'ArrowDown') {
        e.preventDefault();
        if (at < links.length - 1) walkTo(links[at + 1]);
    } else if (e.key === 'ArrowUp' && at >= 0) {
        e.preventDefault();
        walkTo(at ? links[at - 1] : null);
    } else if (e.key === 'ArrowRight' && at >= 0) {
        links[at].click();
    }
});

// --- the index

fetch('../index.json')
    .then((response) => response.json())
    .then((data) => {
        // one line of text per place a word may be found in
        const flat = (text) => (text || '').replace(/\s+/g, ' ').trim();
        pages = data.map((page) => ({
            ...page,
            tags: page.tags || [],
            tagline: (page.tags || []).join(' '),
            title: flat(page.title),
            summary: flat(page.summary),
            content: flat(page.content),
            translation: flat(page.translation),
        }));
        const opts = params.fuseOpts;
        // fuse.js options; check fuse.js website for details
        fuse = new Fuse(
            pages,
            opts
                ? {
                      isCaseSensitive: opts.iscasesensitive ?? false,
                      includeScore: true,
                      includeMatches: opts.includematches ?? false,
                      minMatchCharLength: opts.minmatchcharlength ?? 1,
                      shouldSort: opts.shouldsort ?? true,
                      findAllMatches: opts.findallmatches ?? false,
                      keys: opts.keys ?? ['title', 'permalink', 'summary', 'content'],
                      location: opts.location ?? 0,
                      threshold: opts.threshold ?? 0.4,
                      distance: opts.distance ?? 100,
                      ignoreLocation: opts.ignorelocation ?? true,
                  }
                : { includeScore: true, distance: 100, threshold: 0.4, ignoreLocation: true, keys: ['title', 'permalink', 'summary', 'content'] }
        );
        const asked = new URLSearchParams(location.search).get('q');
        if (asked) sInput.value = asked;
        if (sInput.value) run();
    })
    .catch((error) => console.error('The search index did not load:', error));
