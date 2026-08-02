---
name: trivia_snippet_answer
description: A skill for answering trivia questions using a set of web snippets, where the correct answer is unambiguously present in one of the snippets.
---
```

# Trivia Snippet Answering Skill

## Overview

This skill enables an agent to extract the correct answer to a declarative trivia clue from a set of 10 web search snippets. The correct answer is guaranteed to be present in one of the snippets, though the majority are irrelevant.

---

## Procedures

### 1. Parse the Clue and Snippets

- **Input Parsing:**
  - The input consists of a declarative trivia clue followed by 10 short web snippets.
  - The clue will be a single sentence or short paragraph.
  - The snippets will be numbered and separated by a `---` line.

- **Example Input Format:**

  ```
  This is the deepest oceanic trench on Earth, located in the western Pacific Ocean. What is its name?
  ---
  1. Snippet 1 (irrelevant)
  2. Snippet 2 (irrelevant)
  ...
  10. Snippet 10 (relevant)
  ```

- **Parsing Recipe (Python):**

  ```python
  def parse_input(text):
      parts = text.split("---")
      clue = parts[0].strip()
      snippets = [s.strip() for s in parts[1].strip().split("\n") if s.strip()]
      return clue, snippets
  ```

---

### 2. Filter Relevant Snippets

- **Goal:** Identify the snippet(s) that contain the answer to the clue.
- **Approach:**
  - Use keyword matching or semantic similarity to find the most relevant snippet(s).
  - Prefer snippets that directly mention the subject of the clue (e.g., "deepest trench", "western Pacific Ocean").

- **Keyword Matching Recipe (Python):**

  ```python
  from difflib import SequenceMatcher

  def similarity(a, b):
      return SequenceMatcher(None, a.lower(), b.lower()).ratio()

  def find_relevant_snippets(clue, snippets, threshold=0.15):
      relevant = []
      for i, snippet in enumerate(snippets):
          if similarity(clue, snippet) > threshold:
              relevant.append((i, snippet))
      return relevant
  ```

---

### 3. Extract the Answer

- **Goal:** Extract the correct answer from the most relevant snippet.
- **Approach:**
  - The answer is typically a short phrase (1–3 words) that uniquely identifies the subject.
  - Look for capitalized phrases, specific terms, or unique descriptors that match the clue.

- **Answer Extraction Recipe (Python):**

  ```python
  import re

  def extract_answer(snippet):
      # Look for capitalized phrases (e.g., "Mariana Trench")
      matches = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b', snippet)
      if matches:
          return matches[0]
      # Fallback: return first noun phrase if no capitalized match
      return re.search(r'\b[a-zA-Z]+(?:\s+[a-zA-Z]+){0,2}\b', snippet).group()
  ```

---

### 4. Final Answer Formatting

- **Output Format:** A short phrase (1–3 words) that is the correct answer.
- **Example Output:**

  ```
  Mariana Trench
  ```

---

## Verification Checklist

Before outputting the final answer, the agent should verify:

1. ✅ The clue is fully understood and the intent is clear.
2. ✅ At least one snippet is clearly relevant to the clue.
3. ✅ The extracted answer is present in the relevant snippet.
4. ✅ The answer is a short phrase (1–3 words) and unambiguous.
5. ✅ The answer is not a common proper name unless uniquely justified by the snippet context.
6. ✅ The answer does not appear in multiple unrelated snippets.

---

## Notes

- Trivia clues should be obscure and not based on common knowledge unless the snippet provides a unique context.
- Snippets are intentionally mostly irrelevant to simulate real-world search results.
- The correct answer must appear verbatim in one of the snippets.

---
