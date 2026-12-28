import json
import re

from pypdf import PdfReader

from marjaa import config

HEADING = re.compile(r"^[ \t]*Article[ \t]+(premier|\d+)[ \t]*$", re.MULTILINE | re.IGNORECASE)
# print(f"{HEADING}")
PAGE_NUMBER = re.compile(r"^[ \t]*-?[ \t]*\d+[ \t]*-?[ \t]*$", re.MULTILINE)
MAX_JUMP = 5


def split_articles(pages: list[str]) -> list[dict]:
    # 1. Join the pages and remember where each one starts
    text = ""
    page_starts = []
    for page in pages:
        page_starts.append(len(text))
        text += PAGE_NUMBER.sub("", page) + "\n"

    # 2. Find the real titles
    headings = []
    last = 0
    for match in HEADING.finditer(text):
        label = match.group(1).lower()
        number = 1 if label == "premier" else int(label)
        if last < number <= last + MAX_JUMP:
            headings.append((number, match.start(), match.end()))
            last = number

    # 3. An article's text runs from its title to the next title
    articles = []
    for i, (number, start, body_start) in enumerate(headings):
        end = headings[i + 1][1] if i + 1 < len(headings) else len(text)
        body = text[body_start:end].strip()
        if body:
            page = sum(1 for s in page_starts if s <= start)
            articles.append({"article": number, "page": page, "text": body})
    return articles


# Temporary: we replace this block in part B
if __name__ == "__main__":
    for source in json.loads(config.SOURCES_FILE.read_text(encoding="utf-8")):
        reader = PdfReader(config.RAW_DIR / source["file"])
        pages = [page.extract_text() for page in reader.pages]
        articles = split_articles(pages)
        print(source["id"], ":", len(pages), "pages,", len(articles), "articles")
        for art in articles[:3]:
            print("  article", art["article"], "page", art["page"], ":", art["text"][:80])