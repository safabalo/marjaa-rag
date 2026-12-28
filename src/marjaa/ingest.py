import json
import re

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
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


def make_chunks(source: dict, articles: list[dict]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE, chunk_overlap=config.CHUNK_OVERLAP
    )
    chunks = []
    for art in articles:
        for part, text in enumerate(splitter.split_text(art["text"])):
            chunks.append(
                Document(
                    id=f"{source['id']}-{art['article']}-{part}",
                    page_content=f"{source['title']}, article {art['article']}\n{text}",
                    metadata={
                        "document": source["id"],
                        "title": source["title"],
                        "article": art["article"],
                        "page": art["page"],
                        "url": source["url"],
                    },
                )
            )
    return chunks


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=config.EMBEDDING_MODEL,
        encode_kwargs={"prompt": "passage: ", "normalize_embeddings": True},
        query_encode_kwargs={"prompt": "query: ", "normalize_embeddings": True},
    )


def load_chunks() -> list[Document]:
    chunks = []
    for source in json.loads(config.SOURCES_FILE.read_text(encoding="utf-8")):
        reader = PdfReader(config.RAW_DIR / source["file"])
        pages = [page.extract_text() for page in reader.pages]
        articles = split_articles(pages)
        numbers = [a["article"] for a in articles]
        missing = sorted(set(range(1, max(numbers, default=0) + 1)) - set(numbers))
        print(f"{source['id']} : {len(articles)} articles, manquants : {missing or 'aucun'}")
        chunks += make_chunks(source, articles)
    return chunks


def main() -> None:
    chunks = load_chunks()
    print(f"Calcul des embeddings pour {len(chunks)} chunks...")
    store = InMemoryVectorStore(get_embeddings())
    store.add_documents(chunks)
    config.INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
    store.dump(str(config.INDEX_FILE))
    print(f"Index enregistré : {config.INDEX_FILE}")


if __name__ == "__main__":
    main()