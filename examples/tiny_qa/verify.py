import re

def verify(item, response, workdir):
    tagged = re.search(r"<answer>(.*?)</answer>", response, re.S)
    answer = tagged.group(1).strip() if tagged else response.strip()
    ok = answer == item["reference_output"]
    return ok, "" if ok else "Answer mismatch"
