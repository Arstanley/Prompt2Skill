import re, string

def _norm(s):
    s = str(s).lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", s).strip()

def verify(item, response, workdir):
    ref, got = _norm(item["reference_output"]), _norm(response)
    ok = bool(ref) and (ref == got or ref in got)
    return ok, "" if ok else f"expected {item['reference_output']!r} (got {got!r})"
