import * as params from '@params';

// The search page (layouts/_default/search.html). This file stands in for
// PaperMod's own fastsearch.js: the same fuzzy search, plus tags. `#tag` in
// the query keeps only the pages with that tag, a tag under the search box
// puts it there, and the query is kept in the address (?q=), so coming back
// from a result finds the search as it was left.

const sInput = document.getElementById('searchInput');
const resList = document.getElementById('searchResults');
const chips = [...document.querySelectorAll('.search-tags a[data-tag]')];
const known = new Set(chips.map((chip) => chip.dataset.tag.toLowerCase()));

let pages = []; // the search index, newest page first
let fuse;

// --- the query: words to search for, and #tags to keep

function parse(query) {
    const tags = [];
    const words = [];
    for (const token of query.trim().split(/\s+/)) {
        if (token.length > 1 && token.startsWith('#')) tags.push(token.slice(1).toLowerCase());
        else if (token && token !== '#') words.push(token);
    }
    return { tags, text: words.join(' ') };
}

// A tag that exists has to match exactly; anything else is a tag still being
// typed, and matches the tags that start with it
function tagged(page, tag) {
    const own = (page.tags || []).map((name) => name.toLowerCase());
    return known.has(tag) ? own.includes(tag) : own.some((name) => name.startsWith(tag));
}

function find(query) {
    const { tags, text } = parse(query);
    if (!fuse || (!tags.length && !text)) return [];
    const found = text ? fuse.search(text, { limit: params.fuseOpts?.limit }).map((result) => result.item) : pages;
    return found.filter((page) => tags.every((tag) => tagged(page, tag)));
}

// --- results, in PaperMod's markup

function show(results) {
    resList.replaceChildren(
        ...results.map((page) => {
            const item = document.createElement('li');
            item.className = 'post-entry';
            const title = document.createElement('header');
            title.className = 'entry-header';
            title.textContent = page.title + ' »';
            const link = document.createElement('a');
            link.href = page.permalink;
            link.setAttribute('aria-label', page.title);
            item.append(title, link);
            return item;
        })
    );
}

function run() {
    const query = sInput.value.trim();
    show(find(query));
    const { tags } = parse(query);
    for (const chip of chips) {
        if (tags.includes(chip.dataset.tag.toLowerCase())) chip.setAttribute('aria-current', 'true');
        else chip.removeAttribute('aria-current');
    }
    history.replaceState(history.state, '', query ? '?q=' + encodeURIComponent(query) : location.pathname);
}

sInput.addEventListener('input', run);

// --- a tag under the box sets, or takes back, the query's tag

for (const chip of chips) {
    chip.addEventListener('click', (e) => {
        if (e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return; // a new tab gets the tag's own page
        e.preventDefault();
        const tag = chip.dataset.tag;
        const { tags, text } = parse(sInput.value);
        sInput.value = [tags.includes(tag.toLowerCase()) ? '' : '#' + tag, text].filter(Boolean).join(' ');
        run();
        // the results come up under the box, which may be out of sight above
        if (sInput.getBoundingClientRect().top < 0) {
            const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
            scrollTo({ top: 0, behavior: calm ? 'auto' : 'smooth' });
        }
    });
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
        pages = data;
        const opts = params.fuseOpts;
        // fuse.js options; check fuse.js website for details
        fuse = new Fuse(
            pages,
            opts
                ? {
                      isCaseSensitive: opts.iscasesensitive ?? false,
                      includeScore: opts.includescore ?? false,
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
                : { distance: 100, threshold: 0.4, ignoreLocation: true, keys: ['title', 'permalink', 'summary', 'content'] }
        );
        const asked = new URLSearchParams(location.search).get('q');
        if (asked) sInput.value = asked;
        if (sInput.value) run();
    })
    .catch((error) => console.error('The search index did not load:', error));
