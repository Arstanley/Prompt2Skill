import re, string
def _norm(s):
    s = str(s).lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = s.translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\s+", " ", s).strip()

def verify(item, response, workdir):
    ref, got = _norm(item["reference_output"]), _norm(response)
    ok = bool(ref) and (ref == got or ref in got)
    if not ok:
        return ok, f"expected {item['reference_output']!r}"
    
    # Check if the reference output appears in at least one snippet
    input_text = item["input"]
    snippet_start = input_text.find("Snippets:")
    if snippet_start == -1:
        return False, "Input format invalid: no 'Snippets:' section found"
    
    snippets = input_text[snippet_start + len("Snippets:"):].strip().split("\n")
    if not any(ref in _norm(snippet) for snippet in snippets):
        return False, f"Reference output '{item['reference_output']}' not found in any snippet"
    
    return ok, ""
