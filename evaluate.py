"""Measure retrieval and answer quality: python evaluate.py (needs a Groq key)."""
import time

from rag import GROQ_MODEL, TOP_K, answer_question, get_llm, get_vectorstore

R, H, N = "football_rules_basics", "world_cup_history", "world_cup_2026"
UNKNOWN = "i don't know"
# (question, file that should be retrieved or None, text the answer should contain)
CASES = [
    ("How many players are on each team?", R, "11"),
    ("How long is each half of a match?", R, "45"),
    ("What happens after two yellow cards?", R, "red"),
    ("How far from goal is the penalty spot?", R, "12"),
    ("When was VAR introduced?", R, "2018"),
    ("How is play restarted when the ball crosses the sideline?", R, "throw"),
    ("Where was the first World Cup held?", H, "uruguay"),
    ("Which country has won the most World Cups?", H, "brazil"),
    ("How many goals did Just Fontaine score in 1958?", H, "13"),
    ("Why was there no World Cup in 1942?", H, "war"),
    ("Which three countries hosted the 2026 World Cup?", N, "canada"),
    ("How many teams played in 2026?", N, "48"),
    ("Who won the 2026 World Cup?", N, "spain"),
    ("Who scored in the 2026 final?", N, "torres"),
    ("Where was the 2026 final played?", N, "metlife"),
    ("Who won the 2026 Golden Boot?", N, "mbapp"),
    ("Who won the 2023 Cricket World Cup?", None, UNKNOWN),
    ("What is the offside rule in ice hockey?", None, UNKNOWN),
    ("Who won the Ballon d'Or in 2015?", None, UNKNOWN),
    ("How do I cook biryani?", None, UNKNOWN),
]


def main():
    store, llm = get_vectorstore(), get_llm()
    hits = correct = answerable = 0
    for question, source, expected in CASES:
        answer, docs = answer_question(question, store, llm)
        ok = expected in answer.lower().replace("’", "'")
        correct += ok
        if source:
            answerable += 1
            hit = any(source in d.metadata.get("source", "") for d in docs)
            hits += hit
        print(f"{'PASS' if ok else 'FAIL'}  {question}\n      {answer}\n")
        time.sleep(3)  # stay under free-tier rate limits
    print(f"Model: {GROQ_MODEL}, top_k: {TOP_K}")
    print(f"Retrieval hit rate: {hits}/{answerable}")
    print(f"Keyword match (check answers by hand too): {correct}/{len(CASES)}")


if __name__ == "__main__":
    main()
