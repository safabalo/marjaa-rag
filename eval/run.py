import json
import sys
from pathlib import Path

from marjaa import config
from marjaa.answer import Marjaa
from marjaa.retrieve import Retriever

HERE = Path(__file__).parent
MODES = ["vector", "bm25", "hybrid"]
K = config.TOP_K


def key(source: dict) -> tuple:
    # What identifies an article: its law and its number
    return source["document"], source["article"]


def eval_retrieval(retriever: Retriever, questions: list[dict]) -> None:
    answerable = [q for q in questions if q["answerable"]]
    print(f"\nRecherche ({len(answerable)} questions)\n")
    print(f"| Mode | Hit@1 | Hit@{K} | MRR |\n| --- | --- | --- | --- |")
    missed = []
    for mode in MODES:
        ranks = []
        for q in answerable:
            expected = {key(s) for s in q["expected_sources"]}
            found = [key(d.metadata) for d in retriever.search(q["question"], k=K, mode=mode)]
            # Position of the first right article, or None if it's missing
            ranks.append(next((i for i, f in enumerate(found, start=1) if f in expected), None))
        n = len(ranks)
        hit1 = sum(r == 1 for r in ranks)
        hitk = sum(r is not None for r in ranks)
        mrr = sum(1 / r for r in ranks if r) / n
        print(f"| {mode} | {hit1}/{n} | {hitk}/{n} | {mrr:.2f} |")
        missed += [f"- {mode} : {q['question']}" for q, r in zip(answerable, ranks) if r is None]
    print("\nBon article absent :\n" + ("\n".join(missed) or "aucun"))


def eval_answers(marjaa: Marjaa, questions: list[dict]) -> None:
    rows = []
    for q in questions:
        result = marjaa.ask(q["question"])
        cited = {(s.document, s.article) for s in result.sources if s.cited}
        expected = {key(s) for s in q["expected_sources"]}
        if q["answerable"]:
            ok = bool(cited & expected)  # at least one right article cited
        else:
            ok = not result.answerable  # it must refuse
        rows.append({**q, "answer": result.answer, "cited": sorted(cited), "ok": ok, "seconds": result.seconds})
        print(f"{'OK  ' if ok else 'RATÉ'} {q['question']}")
        print(f"     attendu : {q['expected_answer']}")
        print(f"     obtenu  : {result.answer}")

    yes = [r for r in rows if r["answerable"]]
    no = [r for r in rows if not r["answerable"]]
    print(f"\nBon article cité : {sum(r['ok'] for r in yes)}/{len(yes)}")
    print(f"Refus corrects   : {sum(r['ok'] for r in no)}/{len(no)}")
    print(f"Temps moyen      : {sum(r['seconds'] for r in rows) / len(rows):.1f} s")

    out = HERE / "results"
    out.mkdir(exist_ok=True)
    (out / "answers.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    retriever = Retriever()
    eval_retrieval(retriever, questions)
    if "--answers" in sys.argv:
        print()
        eval_answers(Marjaa(retriever=retriever), questions)