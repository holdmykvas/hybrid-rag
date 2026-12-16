import json

BEFORE="documents_hybrid_256_hybrid_pool10_rerank"
AFTER="documents_hybrid_256_hybrid_pool10_rerank_rewrite"

print()
with open(f"eval/results/{BEFORE}.json", "r",encoding="utf-8") as f:
    data_before = json.load(f)

with open(f"eval/results/{AFTER}.json", "r",encoding="utf-8") as f:
    data_after = json.load(f)


def dictionaried(data):
    records = {}
    for dictionaries in data:
        records[dictionaries["id"]] = dictionaries
    return records

before_dict = dictionaried(data_before)
after_dict = dictionaried(data_after)

groups = {"fixed": [], "broken": []}
for qid, before in before_dict.items():
    after = after_dict[qid]
    if before["hit"] == True and after["hit"] == False:
        groups["broken"].append(qid)

    if before["hit"] == False and after["hit"] == True:
        groups["fixed"].append(qid)

for key,value in groups.items():
    print(f"{key}: {len(value)}")
    for qid in value:
        print(f"qid: {qid} category {before_dict[qid]["category"]} ranks {before_dict[qid]["rank"]} {after_dict[qid]["rank"]}")
