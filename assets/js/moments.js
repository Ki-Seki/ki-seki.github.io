// A long note in the feed is folded, by its height alone: only where that
// hides a good part of it, and never through a picture, for the fold moves to
// the picture's end. Until a note is measured the styles cut it at the fold.
document.addEventListener("DOMContentLoaded", () => {
  const MEDIA = "img, video, iframe";

  const notes = [...document.querySelectorAll("[data-moment-toggle]")]
    .map((button) => ({ button, content: document.getElementById(button.getAttribute("aria-controls")) }))
    .filter(({ content }) => content);

  const fold = ({ button, content }) => {
    if (button.getAttribute("aria-expanded") === "true") return;
    content.style.maxHeight = "";
    content.classList.remove("is-whole", "is-cut-clean");
    content.classList.add("is-collapsed");
    content.scrollTop = 0;

    const limit = parseFloat(getComputedStyle(content).maxHeight);
    const fade = parseFloat(getComputedStyle(content, "::after").height) || 0;
    const top = content.getBoundingClientRect().top;
    let line = limit;
    for (const block of content.children) {
      if (!block.matches(MEDIA) && !block.querySelector(MEDIA)) continue;
      const box = block.getBoundingClientRect();
      if (box.top - top < line && box.bottom - top > line - fade) {
        line = box.bottom - top;
      }
    }

    // A fold that hides less than half of what it shows is not worth its button
    const worth = content.scrollHeight - line > line / 2;
    content.classList.toggle("is-collapsed", worth);
    content.classList.toggle("is-whole", !worth);
    button.hidden = !worth;
    if (worth && line !== limit) {
      content.style.maxHeight = `${line}px`;
      content.classList.add("is-cut-clean");
    }
  };

  const show = (note, whole) => {
    const { button, content } = note;
    button.setAttribute("aria-expanded", String(whole));
    button.textContent = (whole ? button.dataset.collapseLabel : button.dataset.expandLabel) || button.textContent;
    if (whole) {
      content.style.maxHeight = "";
      content.classList.remove("is-collapsed", "is-cut-clean");
      content.classList.add("is-whole");
    } else {
      fold(note);
    }
  };

  for (const note of notes) {
    const { button, content } = note;

    button.addEventListener("click", () => {
      const whole = button.getAttribute("aria-expanded") !== "true";
      show(note, whole);
      // The note was read to its end, far below its start: back to the card
      const card = button.closest(".moment-card");
      if (!whole && card && card.getBoundingClientRect().top < 0) {
        card.scrollIntoView();
      }
    });

    // The browser scrolls a folded note to bring its hidden part into view,
    // for the Tab key or for a find in the page: show the whole note instead,
    // with that part staying where it is on the screen
    content.addEventListener("scroll", () => {
      const by = content.scrollTop;
      if (by > 0 && content.classList.contains("is-collapsed")) {
        show(note, true);
        window.scrollBy(0, by);
      }
    });

    // Measured again whenever a part of the note changes size (the window's
    // width, the fonts once loaded, an embed that arrives late), and whenever
    // anything is put into the note or taken out of it: its translation, or a
    // player that arrives late in a frame of the size kept for it
    const sizes = new ResizeObserver(() => fold(note));
    const watch = () => {
      sizes.disconnect();
      for (const block of content.children) sizes.observe(block);
    };
    new MutationObserver(() => {
      watch();
      fold(note);
    }).observe(content, { childList: true, subtree: true });
    watch();
  }

  notes.forEach(fold);
});
