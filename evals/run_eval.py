"""Evaluate retrieval and answers against a small labelled question set.

Run:  python -m evals.run_eval              (retrieval + answers, needs an LLM key)
      python -m evals.run_eval --retrieval  (retrieval only, no LLM needed)

Metrics
- retrieval hit rate: the expected document is among the top-k chunks
- answer accuracy:   answerable questions are answered, mention the expected
                     facts and cite the expected document
- refusal accuracy:  unanswerable questions get the not-found message
"""
import argparse
import json
from pathlib import Path

from app.config import settings
from app.rag import answer_question, get_store, retrieve

QUESTIONS = Path(__file__).parent / "questions.json"


def evaluate(retrieval_only: bool = False, store=None, llm=None) -> dict:
    cases = json.loads(QUESTIONS.read_text())
    store = store or get_store()
    rows, hits, answered_ok, refused_ok = [], 0, 0, 0
    answerable = [c for c in cases if c["answerable"]]
    unanswerable = [c for c in cases if not c["answerable"]]

    for case in cases:
        row = {"question": case["question"]}
        if case["answerable"]:
            top = retrieve(store, case["question"])
            row["retrieved"] = any(d.metadata["source"] == case["expected_source"] for d, _ in top)
            hits += row["retrieved"]

        if not retrieval_only:
            result = answer_question(case["question"], store=store, llm=llm)
            if case["answerable"]:
                text = result.answer.lower()
                ok = (
                    not result.refused
                    and all(k.lower() in text for k in case["expected_keywords"])
                    and any(s.source == case["expected_source"] for s in result.sources)
                )
                answered_ok += ok
            else:
                ok = result.refused
                refused_ok += ok
            row["correct"] = ok
            row["answer"] = result.answer
        rows.append(row)

    summary = {"retrieval_hit_rate": round(hits / len(answerable), 3), "top_k": settings.top_k}
    if not retrieval_only:
        summary["answer_accuracy"] = round(answered_ok / len(answerable), 3)
        summary["refusal_accuracy"] = round(refused_ok / len(unanswerable), 3)
    return {"summary": summary, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval", action="store_true", help="only score retrieval")
    args = parser.parse_args()
    report = evaluate(retrieval_only=args.retrieval)
    for row in report["rows"]:
        flag = row.get("correct", row.get("retrieved"))
        mark = "PASS" if flag or flag is None else "FAIL"
        print(f"{mark}  {row['question']}")
        if "answer" in row:
            print(f"      -> {row['answer']}")
    print("\n" + json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
