import re
import sys
import time

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel

from marjaa import config
from marjaa.retrieve import Mode, Retriever

REFUSAL = "Information insuffisante"

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Tu réponds à des questions sur le droit financier marocain.\n"
            "Utilise uniquement les extraits numérotés ci-dessous, jamais tes propres connaissances.\n"
            "Après chaque affirmation, cite le numéro de l'extrait entre crochets, par exemple [1].\n"
            f"Si les extraits ne contiennent pas la réponse, écris seulement : {REFUSAL}\n"
            "Réponds en français, en trois phrases au maximum.\n\n"
            "Extraits :\n{context}",
        ),
        ("human", "{question}"),
    ]
)


class Source(BaseModel):
    number: int
    document: str
    title: str
    article: int
    page: int
    url: str
    text: str
    cited: bool


class Answer(BaseModel):
    question: str
    answer: str
    answerable: bool
    sources: list[Source]
    seconds: float


def format_context(docs: list[Document]) -> str:
    return "\n\n".join(f"[{i}] {doc.page_content}" for i, doc in enumerate(docs, start=1))


def cited_numbers(text: str, n_sources: int) -> set[int]:
    # Accepts [1] and [1, 2], and ignores numbers that don't exist
    groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text)
    numbers = {int(n) for group in groups for n in group.split(",")}
    return {n for n in numbers if 1 <= n <= n_sources}


class Marjaa:
    def __init__(self, retriever: Retriever | None = None, llm: BaseChatModel | None = None):
        self.retriever = retriever or Retriever()
        llm = llm or ChatOllama(model=config.LLM_MODEL, temperature=0, num_ctx=4096, keep_alive="60m")
        self.chain = PROMPT | llm | StrOutputParser()

    def ask(self, question: str, mode: Mode = "hybrid") -> Answer:
        start = time.perf_counter()
        docs = self.retriever.search(question, mode=mode)
        text = self.chain.invoke({"context": format_context(docs), "question": question}).strip()
        cited = cited_numbers(text, len(docs))

        # Guardrail: no valid citation = refusal
        answerable = bool(cited) and REFUSAL.lower() not in text.lower()
        if not answerable:
            text, cited = REFUSAL, set()

        sources = [
            Source(number=i, text=doc.page_content, cited=i in cited, **doc.metadata)
            for i, doc in enumerate(docs, start=1)
        ]
        return Answer(
            question=question,
            answer=text,
            answerable=answerable,
            sources=sources,
            seconds=round(time.perf_counter() - start, 2),
        )


if __name__ == "__main__":
    result = Marjaa().ask(" ".join(sys.argv[1:]))
    print(result.answer)
    for s in result.sources:
        if s.cited:
            print(f"  [{s.number}] {s.title}, article {s.article}, page {s.page}")
    print(f"  ({result.seconds} s)")