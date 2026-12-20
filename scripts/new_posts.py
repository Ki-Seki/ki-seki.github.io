"""Prepare release notes for new post bundles using the pages Hugo built."""

import json
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urljoin


class Post(HTMLParser):
    def __init__(self):
        super().__init__()
        self.meta = {}
        self.in_cover = False
        self.cover = ""

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "meta" and "property" in attrs:
            self.meta.setdefault(attrs["property"], attrs.get("content", ""))
        if tag == "figure":
            self.in_cover = "entry-cover" in attrs.get("class", "").split()
        if self.in_cover and tag == "img":
            self.cover = attrs["src"]

    def handle_endtag(self, tag):
        if tag == "figure":
            self.in_cover = False

    def release(self, slug):
        url = self.meta["og:url"]
        image = f"![]({urljoin(url, self.cover)})" if self.cover else ""
        summary = self.meta.get("og:description", "").strip()
        return {
            "tag_name": slug,
            "name": "📜 " + self.meta["og:title"],
            "body": "\n\n".join(filter(None, [image, summary, url])),
        }


def new_posts(before):
    if not before.strip("0"):  # No previous branch tip. Never backfill the archive.
        return
    changes = subprocess.check_output(
        [
            "git", "diff", "--find-renames", "--diff-filter=AM", "--name-status", "-z",
            before, "HEAD", "--", "content/posts/",
        ],
        text=True,
    ).split("\0")
    for status, path in zip(changes[::2], changes[1::2]):
        match = re.fullmatch(r"content/posts/(\w[\w.-]*)/index\.md", path)
        if not match:
            continue
        slug = match[1]
        page = Path("public/posts") / slug / "index.html"
        if not page.is_file():  # Hugo omitted the page, e.g. a draft or future post.
            continue
        if status == "M":  # Only announce an edit when it publishes a draft.
            old = subprocess.check_output(["git", "show", f"{before}:{path}"], text=True)
            front = old.partition("\n---")[0] if old.startswith("---\n") else ""
            if not re.search(r"^draft:[ \t]*true[ \t]*(?:#.*)?$", front, re.M | re.I):
                continue
        post = Post()
        post.feed(page.read_text(encoding="utf-8"))
        yield post.release(slug)


if __name__ == "__main__":
    print("posts=" + json.dumps(list(new_posts(sys.argv[1])), ensure_ascii=False))
