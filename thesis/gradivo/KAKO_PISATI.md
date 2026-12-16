# How to start writing (and keep going)

You do not need to "write a chapter". You need to answer a list of small questions, one at a time. The first section of Chapter 3
(§3.4.7, managed vs device memory) has been turned into exactly that: eight prompts in `poglavja/03_pogon.tex`.

## The method (25 minutes per paragraph at most)
1. **Answer the prompt in rough bullets**, in any language and any order. No full sentences yet. Use the numbers printed in the prompt
   (all verified in `03_pogon_dejstva.md`).
2. **One paragraph per prompt**: *claim → evidence → so what.*
   Toy example (not your content): "After the update the script started more slowly. (claim) Timing it ten times gave
   2.1 s before and 3.4 s after. (evidence) So the slowdown is real and not noise. (so what)"
3. **Every number gets a unit and a source**: a figure, a table, or the measurement you took it from.
4. **Do not polish while drafting.** Ugly and complete beats elegant and empty. Re-read aloud once, then fix what sounds wrong.
5. **Write what you did and measured**, not what you assume about the hardware or driver.
6. Replace the grey prompt (`\opomba{...}`) with your paragraph once you are happy with it; hide all notes at the end with
   `\opombefalse`.

## Order that works for a first draft
§3.4.7 (memory) → the other §3.4 steps from the fact-sheet table (one short paragraph each: problem, change, effect) →
§3.1 design → §3.2 correctness → §3.3 baseline → §3.5 INT8 → chapter 3 intro last. Then chapter 5 (the numbers are generated),
then 4, then 2, and the introduction and conclusion at the very end, when you know what the thesis says.

## If you get stuck
* Say the paragraph out loud as if explaining to a friend, then type what you said.
* Start from the figure: write two sentences describing what it shows. The rest usually follows.
* A one-sentence paragraph is fine in a draft.
* Paste a paragraph into the chat and ask for feedback on **content** (is it correct, is a number wrong, is a step missing).
  Check with your mentor how AI-assisted editing has to be disclosed before you let anyone rewrite your sentences.
