# Missing-training-data teaser draft

Created with the built-in imagegen tool from the user-supplied teaser screenshot. This is a layout draft, not a replacement for the original scientific plot. For the final paper, apply the input callout and data-flow labeling to the editable figure and retain the original chart asset; generative rendering does not preserve precise bar geometry.

## Visual change

- Add an empty dashed dataset at the P2S input, labeled `No user-supplied training set`.
- Label the available input `Task description only`.
- Label the Data Agent's output `Task-matched proxy data` and emphasize its connection to skill optimization.
- Keep the missing-data cue within the P2S input, since direct prompting does not require optimization data.

## Initial edit prompt

Use case: precise-object-edit / infographic-diagram.
Asset type: visual draft of an academic paper teaser figure.
Edit target: the supplied screenshot of "Figure 1: Prompt2Skill vs. Direct Prompting."
Primary request: make the absence of user-supplied optimization data visually explicit in panel (b), while preserving the figure's cute cartoon style, white background, compact horizontal layout, left direct-prompting comparison, and right empirical bar chart.

Make one coherent localized enhancement to panel (b):
- Beside the user's task-description speech bubble, add a small dashed-outline EMPTY dataset cylinder with a subtle red minus / absence marker, labeled exactly "No user-supplied training set" (two or three compact readable lines).
- Above or beside that speech bubble, add the concise label "Task description only".
- This empty dataset represents the user's initial resources, BEFORE the Data Agent acts. Do not put a missing-data symbol on the generated data or on the Skill Agent, and do not suggest that direct prompting requires training data.
- Retain the Data Agent -> Retrieve / Synthesize pathway, and relabel the resulting filled dataset icon exactly "Task-matched proxy data" (compact multiline).
- Make the arrow from that filled proxy-data icon into the Skill Agent / Reflective Optimization visually clear. A restrained blue-green arrow can distinguish the acquired-data pathway. Keep the original generated skill output and the successful solver result.
- Provide enough white space for the new input callout. You may modestly increase the canvas height and reorganize only panel (b) to prevent text overlap; keep it clean and publication-like, not crowded.

Invariants:
Preserve the original left panel "(a) Direct Prompting", user/llama characters, "Prove this theorem." and "Proof: ..." speech bubbles, and the red failure mark.
Preserve the right-hand bar chart, all bar heights, axes, legend and numerical labels. In particular preserve the legend "Direct prompting" and "Prompt2Skill"; the improvement annotations "+10.5%", "+19.7%", "+10.0%"; and the categories "QA (SearchQA)", "Reading (SQuAD)", "Math (AIME)". Do not invent or recompute any results.
Keep panel label "(b) Prompt2Skill" and the bottom caption "Figure 1: Prompt2Skill vs. Direct Prompting."
All added text must be legible and spelled exactly. Do not add a new results panel or a new method. Do not use the label "No data", because the method does acquire labeled proxy data.
This is a careful figure edit, not a new aesthetic redesign. Render at high resolution with sharp readable text.

## Targeted correction prompt

Edit this image with exactly one targeted numerical correction in the right-hand bar chart. In the Math (AIME) group, the gray Direct prompting bar currently has a label "0.3". Replace that label with the correct original value "0.35", and set that gray bar's top to 0.35 on the existing y axis. Keep the blue Math bar labeled "0.45" at height 0.45, and preserve the annotation "+10.0%". Do not change any other numerical labels, annotations, categories, bars, legends, axes, diagrams, arrows, icons, callouts, characters, panels, or the caption. In particular preserve the new "Task description only", "No user-supplied training set", and "Task-matched proxy data" additions exactly. Preserve canvas dimensions, overall positions, type sizes, white background, and all other image contents. This is a correction of one chart number and its gray bar height, not a redesign.

## Suggested caption

Prompt2Skill constructs proxy data from a task description and uses it to optimize a reusable skill, without requiring a user-supplied training set.

