import json
from collections import defaultdict

from llama_index.core import Settings

import rag_setup

with open("eval/results/answers_baseline_sources_v2.json", "r", encoding="utf-8") as f:
    data = json.load(f)

rag_setup.configure_models()
llm = Settings.llm

def build_prompt_correctness(prompt,question,reference,answer):
    return prompt.format(question=question,reference=reference,answer=answer)

def build_prompt_faithfullness(prompt,context,answer):
    return prompt.format(context=context,answer=answer)

prompt_correctness = """
        You are grading an answer to a question about the US Constitution.
        
        Question: {question}
        Reference answer: {reference}
        Given answer: {answer}
        
        Does the given answer state the same key facts as the reference answer?
        Ignore differences in wording, length, or extra details, as long as they do not contradict the reference.
        Reply with only one word: YES or NO.
        """

prompt_faithfullness = """You are checking whether an answer is supported by the provided context.

Context:
{context}

Answer: {answer}

Is every claim in the answer directly supported by the context?
Claims that come from general knowledge but are not stated in the context count as NOT supported.
Quotes, paraphrases, summaries, and simple inferences (like arithmetic) from the context count as supported.
Answer NO only if the answer states something the context does not say, or contradicts the context.
Reply with only one word: YES or NO.
"""


judged = []
for record in data:
    if record["category"] == "unanswerable":
        continue
    if record["refused"]:
        record["correct"] = False
        record["judge_reply"] = None
        record["faithful"] = None
        record["faithful_reply"] = None
    else:
        filled_prompt = build_prompt_correctness(prompt_correctness, record["question"], record["reference"], record["answer"])
        reply = llm.complete(filled_prompt)
        record["judge_reply"] = reply.text
        record["correct"] = reply.text.strip().upper().startswith("YES")
        context = "\n\n---\n\n".join(record["sources"])
        faith_prompt = build_prompt_faithfullness(prompt_faithfullness,context,record["answer"])
        faith_reply = llm.complete(faith_prompt).text
        record["faithful_reply"] = faith_reply
        record["faithful"] = faith_reply.strip().upper().startswith("YES")

    judged.append(record)
    print(record["id"],record["correct"],repr(record["judge_reply"]))
    print(record["id"], record["correct"], record["faithful"])

summary = defaultdict(list)
for entry in judged:
    summary[entry["category"]].append(entry["correct"])

for category,correct in summary.items():
    total = len(correct)
    correct_count = sum(correct)
    print(f"{category:12} {correct_count}/{total}  {correct_count / total:.2f}")

all_correct = [entry["correct"] for entry in judged]
print(f"{'OVERALL':12} {sum(all_correct)}/{len(all_correct)}  {sum(all_correct) / len(all_correct):.2f}")
answered = [r["faithful"] for r in judged if r["faithful"] is not None]
print(f"{'FAITHFUL':12} {sum(answered)}/{len(answered)} {sum(answered) / len(answered):.2f}")



with open("eval/results/answers_baseline_judged_sources_v2.json", "w", encoding="utf-8") as f:
    json.dump(judged, f, indent=2, ensure_ascii=False)