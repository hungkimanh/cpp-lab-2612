#!/usr/bin/env python3
"""Turn a Google Drive HTML response into the direct download URL.

Large Drive files are served behind a "can't scan for viruses" page whose form
carries the confirmation token (and, since 2024, a uuid). This script reads the
saved page, rebuilds the form's GET URL and prints it. If the page is not that
warning (e.g. a sign-in or access-denied page because the file is not shared as
"Anyone with the link"), it prints the page title to stderr and exits 1.
Never print the URL anywhere public: it identifies the licensed file.
"""
import html
import re
import sys
import urllib.parse


def main(path):
    page = open(path, encoding="utf-8", errors="replace").read()
    title = re.search(r"<title>(.*?)</title>", page, re.S | re.I)
    title = html.unescape(title.group(1).strip()) if title else "(no title)"
    for form in re.finditer(r"<form\b([^>]*)>(.*?)</form>", page, re.S | re.I):
        action = re.search(r'action="([^"]+)"', form.group(1))
        if not action or "download" not in action.group(1):
            continue
        params = []
        for tag in re.finditer(r"<input\b[^>]*>", form.group(2), re.I):
            name = re.search(r'name="([^"]+)"', tag.group(0))
            value = re.search(r'value="([^"]*)"', tag.group(0))
            if name:
                params.append((html.unescape(name.group(1)), html.unescape(value.group(1)) if value else ""))
        if params:
            print(html.unescape(action.group(1)) + "?" + urllib.parse.urlencode(params))
            return 0
    print(f"Google Drive returned a page without a download form: {title!r}. "
          "Share the file as 'Anyone with the link' (Viewer).", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
