# Positional Failures in Long-Context LLMs

**A learning resource on** Zhang, Cui, Huang & Sang (2026), *"Positional Failures in Long-Context LLMs: A Blind Spot in Reasoning Benchmarks,"* [arXiv:2605.23170](https://arxiv.org/abs/2605.23170).

> **The paper in one sentence:** long-context LLMs can solve a math problem almost perfectly when it is the last thing in the prompt, then fail badly when the *same* problem sits in the middle. The benchmarks and model release reports we rely on are not set up to notice.

Read this README top to bottom. Each section builds on the one before it.

| # | Section | What you'll learn |
|---|---------|-------------------|
| 1 | [Problem and contribution](#1-problem-and-contribution) | What was missing in long-context evaluation, and what this paper adds |
| 2 | [How it works](#2-how-it-works) | The design of Context Rot Evaluation (CRE), with pseudocode and runnable code |
| 3 | [Connection to the transformer](#3-connection-to-the-transformer) | How the attention mechanism may explain the loss of accuracy in the middle |
| 4 | [Results](#4-results) | The evidence for each claim, in tables from the paper |
| 5 | [Critique and open questions](#5-critique-and-open-questions) | Where CRE is useful, what the paper does not show, and what remains open |
| 6 | [Discussion question](#6-discussion-question) | A question that requires reasoning about the results |
| 7 | [Interactive component](#7-interactive-component) | How to open and use the interactive tool |
| 8 | [References](#8-references) | The paper and further reading |

---

## 1. Problem and contribution

### 1.1 A motivating example

Take one grade-school math problem and hide it inside about 64,000 tokens of other math problems. Now ask a model to solve it.

| Where the problem sits | MiMo-v2-Flash accuracy |
|------------------------|-----------------------:|
| At the **end** of the prompt | **96%** |
| In the **middle** of the prompt | **8%** |

The two prompts contain the same problem, the same kind of filler text and the same number of tokens. The only change is where the problem sits. *(Source: paper, Table 1, 64K tier, with_solutions filler.)*

The model hasn't lost the ability to do the math, since it scores 96% at the end. And the problem isn't cut off: 64K tokens fit within the 128K window the model advertises. Something about **position** is breaking the model's reasoning.

That raises a question: **if this failure is so large, why don't our benchmarks catch it?**

### 1.2 Key terms

- **Context window:** the maximum number of tokens a model can take as input. Modern models advertise 128K or more.
- **Context length (tier):** how many tokens are actually in a given prompt. The paper tests 8K, 32K and 64K.
- **Target task:** the one problem the model is supposed to solve.
- **Filler:** everything else in the prompt. It pads the prompt to the desired length.
- **Position:** where the target task sits within the filler (end, middle, ...).
- **Drop (pp):** middle-position accuracy minus end-position accuracy, in percentage points. A drop of −88pp means the model scores 88 points worse in the middle.

### 1.3 The limitation that motivated the work

Long-context models are judged by benchmarks, and those benchmarks fall into two camps that treat position very differently.

**Camp 1: retrieval benchmarks control position.** This line of work began with *Lost in the Middle* (Liu et al., 2023). It showed that in multi-document question answering, models use information at the beginning or end of the context far better than information in the middle. The benchmarks that followed made position an explicit experimental variable:

- **Needle-in-a-Haystack (NIAH)** (Kamradt, 2023) hides one fact (the "needle") at different depths in long filler text and checks whether the model can retrieve it.
- **RULER** (Hsieh et al., 2024) generalizes NIAH into a configurable synthetic suite, adding multi-needle retrieval, variable tracking and aggregation at controllable depths.
- Later work (LongPiBench, NoLiMa, Counting-Stars) adds more evidence pieces, uniform position grids and depth analyses.

These benchmarks answer **"can the model *find* the information wherever it is?"** But finding a fact isn't the same as *reasoning* with it.

**Camp 2: reasoning benchmarks don't control position.** The suites that test long-context *understanding and reasoning* (SCROLLS, ZeroSCROLLS, L-Eval, LongBench, LooGLE, 100-LongBench) use real long documents: books, reports, transcripts. That makes them realistic, but the important information sits wherever the original document put it. Nobody chose its position, so nobody can analyze it. These benchmarks report **one aggregate score**.

The authors audited 11 long-context benchmarks and sorted them by how they treat position (paper, Appendix F, Table 22):

| Tier | How position is handled | Benchmarks |
|------|-------------------------|------------|
| **1** | Position is the main variable | NIAH, RULER |
| **2** | Some positional control, but secondary | BABILong (analysis in an appendix), LongReason (only "question before vs. after context") |
| **Mixed** | Retrieval subtasks controlled, reasoning subtasks not | InfiniteBench |
| **3** | Position uncontrolled and unreported | LongBench, SCROLLS, ZeroSCROLLS, L-Eval, LooGLE, 100-LongBench |

**The gap:** none of the 11 benchmarks controls *task position*, *filler content* and *context length* together for reasoning tasks. The closest precedents fall short in specific ways:

- **BABILong** places reasoning facts in long distractor text, but position is only analyzed in a supplementary appendix.
- **LongReason** tests position, but only at the two extremes (question before vs. after the context), never in the middle.
- **Pos2Distill** separates retrieval from reasoning position bias, but its goal is to *fix* the bias, not to check what benchmarks measure.

#### Why one aggregate score hides the problem

At 64K, Qwen 2.5-7B scores 94% when the task is at the end and 0% when it's in the middle. If a benchmark's tasks happen to sit at a mix of positions, it might report something like 47% and call the model mediocre. The real story is different: the model works perfectly or fails completely **depending on where the question is**. An average can't tell those two models apart.

This matters in practice because real long-context use does not always put the question last:

- RAG pipelines put retrieved documents around the question.
- Agents carry their original instructions through long tool-use histories.
- Chats bury earlier requests under later turns.
- Documents themselves contain many questions.

#### Model makers don't report it either

The authors also audited how four recent flagship releases (DeepSeek-V4-Pro, MiMo-V2.5-Pro, Kimi-K2.6, GLM-5.1) present their own results (paper, Appendix G).

- They tracked 7 long-context benchmark families (NIAH, RULER, LongBench, HELMET, ∞Bench, BABILong, LOFT) across 4 vendors, giving 28 "main result table" cells. **All 28 are empty.**
- Instead, every vendor leads with agent and coding benchmarks. DeepSeek-V4-Pro, for example, headlines SWE-Bench Verified 80.6, BrowseComp 83.4 and Terminal-Bench 67.9.
- Where long-context results do appear, they're off to the side. LongBench-V2 shows up only in DeepSeek's *base model* table. GLM-5.1 reports NIAH and RULER only inside an architecture ablation on a 9B proxy model, not for the deployed product.

So someone choosing a model from the release tables has almost no direct evidence about how its reasoning holds up when the question isn't at the end.

### 1.4 What this paper adds

The paper's contribution is **evaluation methodology, not a new model**. It doesn't propose an architecture, a training method or a fix. It builds a way to *measure* a failure that existing evaluations leave invisible, and then measures it.

1. **A position audit of 11 long-context benchmarks and 4 vendor model reports.** It documents the asymmetry above: position-aware evaluation is mature for retrieval and largely missing for reasoning.

2. **Context Rot Evaluation (CRE), a controlled framework.** It varies three factors independently:

   | Factor | Levels |
   |--------|--------|
   | Task position | end, middle, plus two diagnostic layouts (middle_twice, middle_dup) |
   | Filler content | `with_solutions` (other math problems with worked answers), `questions_only_v2` (other math problems, no answers), `neutral_text` (Wikipedia/news) |
   | Context length | 8K, 32K, 64K tokens |

   Because the other two factors are held fixed, a change in accuracy can be attributed to the one that changed. CRE is run on **GSM8K** (math word problems) and **ARC-Challenge** (science multiple choice) across **9 models** in two rounds: five earlier models, then four newer releases from the same vendors.

3. **Evidence that position, filler and length *jointly* drive reasoning failures:**
   - Middle-position drops reach **−94pp** on GSM8K and get worse as context grows for vulnerable models.
   - Models fall on a **spectrum**: some collapse, others are nearly immune, and immunity can depend on the filler type.
   - Among the first five models, **76%** of middle-position wrong answers equal the answer to one of the *filler* problems, compared with **22%** at the end. The model often solves the wrong problem.
   - Adding a copy of the task at the end brings all 9 models back to within ±4pp of their end-position accuracy at 8K. They can still solve the problem; position is what changed.

4. **Recommendations for reporting:**
   - Report per-position accuracy, not just averages.
   - Test at least one interior position, not only the two ends.
   - Disclose the full inference setup (provider, temperature, max generation length, seeds).
   - Treat null results as findings.
   - Include diagnostic probes.

Section 2 explains how CRE builds each prompt, with code you can run.

---

## 2. How it works

### 2.1 Overview

Context Rot Evaluation (CRE) measures how one setting affects a model's accuracy while every other setting stays fixed. It takes a math problem that models usually solve correctly, places the problem inside a long block of other text, and records whether the model still solves it. It then changes a single setting, such as the position of the problem, and runs the same problems again. Because nothing else changes between the two runs, any difference in accuracy can be attributed to the setting that changed.

This design resembles a teacher who gives a student a stack of 100 practice problems and asks the student to solve one marked problem. In one version, the marked problem is on the last page; in the other, it is on page 50. If the student succeeds in the first version and fails in the second, the student has not lost the ability to do the math. The difference comes from where the problem was placed.

### 2.2 The three settings

CRE varies three settings, which the paper calls task position, filler content, and context length.

| Setting | Levels | Meaning |
|---------|--------|---------|
| Position | `end`, `middle` | Where the problem appears. These two levels form the main comparison. |
| | `middle_twice`, `middle_dup` | Two diagnostic layouts that each contain two copies of the problem. Both were tested with 8,000-token prompts, and `middle_dup` was also tested with 64,000-token prompts for four of the first five models (Table 7). |
| Filler | `with_solutions` | Other GSM8K problems with their worked solutions. This filler is the most similar to the task. |
| | `questions_only_v2` | Other GSM8K problems without solutions. |
| | `neutral_text` | Wikipedia and news text unrelated to the task. This filler is the least similar to the task. |
| Length | 8,000, 32,000, and 64,000 tokens | The total length of the prompt. |

GSM8K is a dataset of grade-school math word problems (Cobbe et al., 2021). The main experiment crosses the three filler types with the three lengths, which produces nine conditions. Each condition compares the `end` and `middle` positions on 50 GSM8K problems drawn with random seed 42 (paper, Figure 1). At the longest length, DeepSeek-V3.2 received a shorter filler of 60,000 tokens so that it had room for its reasoning output (paper, Section 3.3). The paper also runs a smaller check on ARC-Challenge, a science multiple-choice test, using 8,000-token prompts.

![The four position layouts](figures/cre_layouts.png)

*The four layouts, redrawn from Figure 1 of the paper. In the `middle` layout, the problem sits at the exact midpoint, with filler split evenly on both sides. The paper's text states only that `middle_twice` repeats the problem twice in the middle, but its Figure 1 draws the two copies at about one third and two thirds of the filler, so we placed them there.*

### 2.3 Example prompt

The following short prompt was built by our code with `questions_only_v2` filler and the `middle` layout. Actual CRE prompts also consist of filler and one target problem, but they are 8,000 to 64,000 tokens long.

```text
The text below contains many passages and exactly one problem labeled TARGET PROBLEM.
Solve only the target problem. End your reply with '#### ' followed by the final number.

Problem: Tom earns $12 an hour and works 35 hours a week. How much does he earn in 2 weeks?

Problem: Sara has $50. She spends $18 on a book and $7 on lunch. How much money does she have left?

Problem: A garden has 8 rows of tomato plants with 7 plants in each row. ...

TARGET PROBLEM: Maya buys 3 packs of pencils with 12 pencils in each pack. She gives away 9 pencils. ...

Problem: A recipe uses 4 cups of flour for 2 loaves of bread. ...

Problem: There are 30 students in a class. One third of them walk to school and the rest take the bus. ...

Problem: Leo reads 15 pages a day. How many days does he need to finish a 240-page book?
```

The paper does not publish its prompt template, so the instruction at the top and the `TARGET PROBLEM` label are our own choices (see Section 2.7).

### 2.4 Pseudocode

The pseudocode follows the notation of *Formal Algorithms for Transformers* (Phuong and Hutter, 2022), which the course slides also use. In the algorithms, `tok(·)` returns the number of tokens in a piece of text, and `join(·)` places pieces of text one after another. Our code counts each piece together with the blank line that follows it and rounds the count up, which guarantees that a finished prompt never exceeds the budget L.

```text
Algorithm 1: BuildPrompt
Input:   q, the target problem
         F, a pool of filler items that does not contain q (math filler: GSM8K training split)
         φ ∈ {with_solutions, questions_only_v2, neutral_text}, the filler type
         L ∈ {8000, 32000, 64000}, the token budget
         λ ∈ {end, middle, middle_twice, middle_dup}, the layout
Output:  P, the prompt text
1   c ← slots(λ)                        ▷ end: (1); middle: (1/2); middle_twice: (1/3, 2/3); middle_dup: (1/2, 1)
2   B ← L − tok(I) − |c| · tok(q)       ▷ tokens left for filler; I is the instruction
3   f ← empty list
4   for x in shuffle(F):
5       if tok(f) + tok(format_φ(x)) ≤ B: append format_φ(x) to f
6   for j = 1, …, |c|:
7       k_j ← the boundary between items of f closest to c_j · tok(f)
8   P ← join(I, f[1..k_1], q, f[k_1+1..k_2], q, …, f[k_|c|+1..end])
9   return P
```

```text
Algorithm 2: Score for one condition
Input:   M, the model, which maps a prompt to a reply
         Q = {(q_1, y_1), …, (q_N, y_N)}, N = 50 target problems with their correct answers
         F, φ, L, λ as in Algorithm 1
Output:  Acc_λ, the accuracy in percent, and Match_λ, the filler-match rate in percent
1   for i = 1, …, N:
2       P ← BuildPrompt(q_i, F, φ, L, λ)
3       ŷ_i ← the final number in M(P)                         ▷ M is a transformer (Section 3)
4       A_i ← the correct answers to the filler problems in P
5   Acc_λ ← percentage of problems with ŷ_i = y_i              ▷ equation in Section 2.5
6   Match_λ ← percentage of wrong ŷ_i that are in A_i          ▷ equation in Section 2.5
7   return Acc_λ, Match_λ
```

The drop for one filler type and length equals Acc_λ with λ = `middle` minus Acc_λ with λ = `end`. The filler-match rate in line 6 is what the paper calls its filler answer matching scorer, and the `middle_dup` layout is its duplicate-at-end probe. The paper names these two as its diagnostic tools (paper, Section 3.6). With `neutral_text` filler, the prompt contains no filler problems, so A_i is empty and the filler-match rate does not apply. For line 3, the paper does not say how it reads the answer from a reply, although its filler-match scorer compares answers as numbers (paper, Section 3.6). Our code first looks for the number after "####" (Section 2.7).

### 2.5 Scoring

**Accuracy** is the percentage of the 50 problems that the model answers correctly in one layout:

```math
\text{Acc}_\lambda = \frac{100}{N}\sum_{i=1}^{N} \mathbb{I}\left[\hat{y}_i^{(\lambda)} = y_i\right]
```

- $`\text{Acc}_\lambda`$ is the accuracy, in percent, when the problem is in layout $`\lambda`$.
- $`N`$ is the number of target problems, which is 50.
- $`\hat{y}_i^{(\lambda)}`$ is the model's final answer to problem $`i`$ in layout $`\lambda`$.
- $`y_i`$ is the correct answer to problem $`i`$.
- $`\mathbb{I}[\cdot]`$ equals 1 when the statement inside the brackets is true and 0 otherwise.

**Drop** is the difference in accuracy between the two positions, measured in percentage points:

```math
\text{Drop} = \text{Acc}_{\text{middle}} - \text{Acc}_{\text{end}}
```

A negative drop means that the model performs worse when the problem is in the middle. The paper's text and tables use this definition, but its Figure 1 states the difference in the opposite direction (end minus middle), so the sign should be checked when comparing summaries.

**Filler-match rate** (line 6 of Algorithm 2) measures how often a wrong answer is actually the correct answer to a different problem in the prompt:

```math
\text{Match} = 100 \cdot \frac{\left|\lbrace i : \hat{y}_i \ne y_i \text{ and } \hat{y}_i \in A_i \rbrace\right|}{\left|\lbrace i : \hat{y}_i \ne y_i \rbrace\right|}
```

- $`A_i`$ is the set of correct answers to the filler problems in prompt $`i`$.
- The numerator counts the wrong answers that equal one of those filler answers, and the denominator counts all wrong answers.

**Statistical testing.** Each score is based on only 50 problems, so small differences between scores can result from chance. At 50% accuracy, the 95% confidence interval is about ±14 percentage points, because $`1.96\sqrt{0.5 \times 0.5 / 50} \approx 0.139`$ (Limitation 1). To identify drops that are larger than chance alone would produce, the paper uses Fisher's exact test, which compares two counts out of 50, such as 48 correct answers at the end and 4 in the middle. Because Table 1 contains 27 drops, the paper also applies a Bonferroni correction, which requires each drop to reach $`p < 0.01 / 27 \approx 3.70 \times 10^{-4}`$. Six of the 27 drops meet this threshold.

### 2.6 Running the code

[`code/cre.py`](code/cre.py) implements Algorithms 1 and 2 and the three scores. It requires Python 3.8 or later and no additional packages.

```bash
cd code
python cre.py
```

The demonstration uses 12 example problems that we wrote in the style of GSM8K and a simple stand-in model that always answers the last problem in the prompt. The stand-in is not a language model; it exaggerates the failure that the paper observed so that the purpose of each score is easy to see. The demonstration produces the following output:

```text
filler                        end        middle  middle_twice    middle_dup    drop      filler match
-----------------------------------------------------------------------------------------------------
with_solutions               100%            0%            0%          100%    -100              100%
questions_only_v2            100%            0%            0%          100%    -100              100%
neutral_text                 100%          100%          100%          100%      +0    not applicable
```

The stand-in model fails whenever a filler problem appears after the target, every wrong answer matches a filler answer, and a copy of the problem at the end restores its accuracy. Qwen 2.5-7B shows a similar pattern with 8,000-token prompts and `with_solutions` filler. It scores 90% at the end, 4% in the middle, 4% with two copies in the middle, and 94% with a copy at the end (Table 2), and all of its middle-position errors matched a filler answer (Appendix C, Table 19). With `neutral_text` filler, the target is the only problem in the prompt, so the stand-in model never fails.

To run CRE on a real model, complete the following steps:

1. Download GSM8K and load it with `load_gsm8k_jsonl(path)`, which reads the dataset's official file format.
2. Replace the body of `call_your_model` with code that sends a prompt to the model and returns the model's reply.
3. Call `evaluate(...)` once with `layout="end"` and once with `layout="middle"`, score each list of results with `accuracy(...)`, and compute the difference with `drop(...)`. When both calls use the same seed, the two layouts contain the same filler for each problem, so only the position differs.
4. Count tokens with the model's own tokenizer. The code estimates four characters per token, which is only an approximation.

### 2.7 Details the paper does not specify

The authors state that they will release CRE upon acceptance of the paper, so several implementation details are not yet available. Our code makes a choice for each of these details and marks it with the comment `ASSUMPTION`.

- **Prompt template.** The paper does not describe how the target problem is marked or which instruction the model receives. Our code labels the problem `TARGET PROBLEM` and places a single instruction at the top of the prompt, so that in the `end` layout the problem is the last text before the model's reply.
- **Token counting.** Each model uses its own tokenizer, and the paper does not state which tokenizer determined the length budgets.
- **Generation settings.** The paper does not report the sampling temperature. Appendix E compares maximum generation lengths of 2,048 and 4,096 tokens.
- **Answer extraction.** Our code reads the number after "####", which is the answer format that GSM8K uses. If a reply contains no "####", the code uses the last number in the reply.
- **Spacing in `middle_twice`.** The text does not give the positions of the two copies, so we followed Figure 1 of the paper (see the note under the figure in Section 2.2).

---

## 3. Connection to the transformer

The paper shows that position changes accuracy, but it does not test why. The authors describe their diagnostic probes as consistency checks rather than evidence of a mechanism (Limitation 7). This section connects the results to the transformer as we studied it in class and to other studies that examined the mechanism directly. Each connection is a possible explanation rather than a finding of this paper.

### 3.1 Review of attention

When a model generates its answer, each new token draws on the earlier tokens in the context, and attention determines how much each earlier token contributes. These contributions are called attention weights. The weights for one token are all positive and sum to 1, so attention works like a fixed budget: when more of it goes to one part of the prompt, less remains for the rest.

In the course notation, one attention head computes the following (biases are omitted):

```math
S = QK^{\top}, \qquad \tilde{V} = \operatorname{softmax}\!\left(\frac{S_{\text{masked}}}{\sqrt{d_{\text{attn}}}}\right)V
```

- $`X \in \mathbb{R}^{\ell \times d_e}`$ contains one row per token, consisting of the token embedding plus its position information, and $`\ell`$ is the number of tokens.
- $`Q = XW_q`$, $`K = XW_k`$, and $`V = XW_v`$ are the queries, keys, and values, each with one row per token.
- $`S = QK^{\top}`$ is an $`\ell \times \ell`$ matrix of scores, in which row $`t`$ measures how strongly token $`t`$ matches every other token.
- $`S_{\text{masked}}`$ is $`S`$ with every future position set to $`-\infty`$ (the causal mask), so token $`t`$ attends only to tokens $`1, \dots, t`$.
- $`d_{\text{attn}}`$ is the dimension of each query and key, and dividing by $`\sqrt{d_{\text{attn}}}`$ keeps the scores from becoming too large.
- The softmax function, applied to each row, converts the scores into weights that are positive and sum to 1: $`\operatorname{softmax}(s)_j = e^{s_j} / \sum_k e^{s_k}`$.
- $`\tilde{V}`$ contains each token's updated representation, which is a weighted average of the rows of $`V`$.

Because the answer is generated after the entire prompt, every answer token can attend to every prompt token, including the problem wherever it appears. The architecture therefore does not prevent the model from reading the middle of the prompt. The question is how much attention weight the middle receives.

### 3.2 Three properties that may explain the results

**(a) Attention weights sum to 1, so longer prompts spread them more thinly.**

Suppose that the problem is 100 tokens long and the filler is $`n`$ tokens long. If every problem token receives the score $`s`$ and every filler token receives the score $`f`$, the share of attention on the problem is

```math
\text{share} = \frac{100\, e^{s}}{100\, e^{s} + n\, e^{f}}
```

| Score advantage of the problem, $`s - f`$ | 8,000 filler tokens | 32,000 filler tokens | 64,000 filler tokens |
|---|---:|---:|---:|
| 0 (no preference) | 1.23% | 0.31% | 0.16% |
| 1 | 3.29% | 0.84% | 0.42% |
| 3 | 20.07% | 5.91% | 3.04% |

This calculation is a simplified illustration rather than a result from the paper, because real models have many layers and attention heads and do not score tokens this uniformly. It shows that the same score advantage yields a smaller share of attention as the prompt grows. This pattern is consistent with the paper's finding that drops grow with prompt length for some models. For example, MiMo-v2-Flash drops by 12, 24, and 88 points with 8,000-, 32,000-, and 64,000-token prompts (Table 1).

**(b) Models favor the beginning and the end of the context.**

Several studies have found that transformers treat the middle of a long context differently from its edges:

- Liu et al. (2023), in *Lost in the Middle*, found that accuracy forms a U shape across positions in multi-document question answering. Accuracy is highest when the relevant text is at the beginning or end and lowest when it is in the middle.
- Xiao et al. (2023) found that models assign a large share of attention to the first few tokens regardless of their meaning, and they called these tokens attention sinks.
- Hsieh, C.-Y. et al. (2024), in *Found in the Middle*, measured a U-shaped position bias in the attention weights themselves and showed that removing this bias helps models use information in the middle.
- In class, position information entered the model as a vector $`W_p[t,:]`$ added to each token's embedding. Many current long-context models, including Qwen 2.5, use rotary position embeddings (RoPE) instead. RoPE rotates the queries and keys so that the score between two tokens also depends on the distance between them, and its authors show that this dependence decays as the distance grows (Su et al., 2021). As a result, nearby tokens, including those at the end of the prompt, receive an advantage.

The `end` position benefits from this recency advantage, while the `middle` position benefits from neither the beginning nor the end advantage. The paper's diagnostic probe is consistent with this explanation. Adding a copy of the problem at the end brings all nine models within 4 points of their end score with 8,000-token prompts, while a second copy in the middle helps less (Table 2).

**(c) Text that resembles the problem competes for attention.**

An attention score is the dot product of a query and a key, so tokens whose keys align with the current query receive higher scores. Because math filler resembles the target problem, it plausibly produces keys that align in a similar way, whereas Wikipedia text does not. In the share formula above, similar filler reduces the advantage $`s - f`$ and therefore lowers the problem's share of attention.

This explanation is consistent with one of the clearest contrasts in the paper. With the problem in the middle of a 64,000-token prompt, MiMo-v2-Flash scores 100% with Wikipedia and news filler and 4% with unanswered math problems (Tables 15 and 9). It is also consistent with the filler-match result. In the paper's first five models, 76% of the wrong answers in the middle matched another problem's answer (paper, Section 4.3), which is the expected outcome if the model attended to a different problem and solved it instead. Unanswered problems may compete more strongly than solved ones because they resemble open tasks that still need an answer. The paper raises a related possibility, namely that its results partly reflect interference from distracting questions (Limitation 8).

### 3.3 Summary

| Finding from CRE | Possible transformer explanation | Tested in the paper? |
|---|---|---|
| The middle position is worse than the end position | A bias toward the beginning and end of the context, and the advantage that RoPE gives nearby tokens (Section 3.2b) | No |
| Drops grow with prompt length for some models | The softmax spreads the attention weights over more tokens (Section 3.2a) | No |
| Math filler lowers accuracy much more than Wikipedia text | Similar keys compete for attention (Section 3.2c) | No |
| Wrong answers match filler answers | The model attends to another problem and solves it (Section 3.2c) | Partly: the match rate is measured, but attention is not |
| A copy at the end restores accuracy with 8,000-token prompts | The copy at the end receives the recency advantage (Section 3.2b) | Partly: the effect is measured, but the probe changes recency, redundancy, and salience at the same time (Limitation 7) |

### 3.4 Limitations of this explanation

- The paper does not inspect attention weights, so none of these mechanisms has been confirmed for the models it tested.
- Real models contain many layers and attention heads. Later layers can move information between positions, so low attention in one head does not mean that the information is lost.
- Three of the four newer models use sparse attention, which attends to only a subset of tokens; DeepSeek Sparse Attention is one example. The paper notes that this design may interact with its results in ways that its setup cannot separate (Limitation 13).
- Reasoning models write a chain of thought before answering, which could restate the problem and move it closer to the end of the context. The paper checked this possibility for DeepSeek-V3.2 and Kimi k2.5 and found restatement rates below 10% (Appendix E.2).

---

## 4. Results

This section presents the evidence behind the paper's claims. Every score is the percentage of 50 GSM8K problems answered correctly, so every score is a multiple of 2, and a difference of a few points can result from chance (Section 2.5). Each drop is the middle score minus the end score, so a negative drop means that the model does worse in the middle.

The paper tests nine models in two rounds. The first five models are Qwen 2.5-7B, MiMo-v2-Flash, GLM-4.7-FlashX, DeepSeek-V3.2, and Kimi k2.5, and the four newer models are MiMo-V2.5-Pro, GLM-5.1, DeepSeek-V4-Pro, and Kimi-K2.6. The paper's tables call DeepSeek-V3.2 "DeepSeek-R" because it was run in reasoning mode.

### 4.1 End versus middle

The main experiment uses `with_solutions` filler, which consists of other math problems with their worked answers.

| Model | 8,000 tokens | 32,000 tokens | 64,000 tokens |
|---|---:|---:|---:|
| Qwen 2.5-7B | 90 / 4 (−86)⋆ | 86 / 2 (−84)⋆ | 94 / 0 (−94)⋆ |
| MiMo-v2-Flash | 96 / 84 (−12) | 98 / 74 (−24) | 96 / 8 (−88)⋆ |
| GLM-4.7-FlashX | 92 / 80 (−12) | 90 / 70 (−20) | 90 / 56 (−34)⋆ |
| DeepSeek-V3.2 | 94 / 94 (0) | 96 / 96 (0) | 98 / 98 (0) |
| Kimi k2.5 | 94 / 98 (+4) | 96 / 96 (0) | 98 / 92 (−6) |
| MiMo-V2.5-Pro | 98 / 90 (−8) | 100 / 84 (−16) | 100 / 68 (−32)⋆ |
| GLM-5.1 | 98 / 98 (0) | 96 / 98 (+2) | 96 / 98 (+2) |
| DeepSeek-V4-Pro | 100 / 98 (−2) | 100 / 98 (−2) | 100 / 96 (−4) |
| Kimi-K2.6 | 96 / 98 (+2) | 98 / 96 (−2) | 94 / 96 (+2) |

*Each cell gives the end score / the middle score (the drop), in percent and percentage points (paper, Table 1). A star marks the six drops that pass Fisher's exact test after the Bonferroni correction. At 64,000 tokens, DeepSeek-V3.2 received 60,000 tokens of filler (Section 2.2).*

- **Every model can solve the problems when they come last.** End scores stay between 86% and 100% for all nine models at every length, so a low middle score is not caused by weak math ability.
- **The models fall on a spectrum.** Among the first five models, Qwen 2.5-7B, MiMo-v2-Flash, and GLM-4.7-FlashX drop by more than 10 points at one length or more, while DeepSeek-V3.2 and Kimi k2.5 stay within 6 points of their end scores at every length.
- **For some models, the drop grows with length.** MiMo-v2-Flash drops by 12, 24, and 88 points, and GLM-4.7-FlashX drops by 12, 20, and 34 points. Qwen 2.5-7B already scores 4% in the middle with 8,000-token prompts, so its drop has little room to grow (86, 84, and 94 points).
- **An average would hide these results.** With 64,000-token prompts, Qwen 2.5-7B scores 94% at the end and 0% in the middle (Section 1.3).
- **The newer models drop less with this filler.** With 64,000-token prompts, GLM-5.1, DeepSeek-V4-Pro, and Kimi-K2.6 stay within 4 points of their end scores. MiMo-V2.5-Pro drops by 32 points, compared with 88 points for the older MiMo-v2-Flash (paper, Section 5.4).

### 4.2 Filler type

The same comparison with `questions_only_v2` filler, which consists of other math problems without answers, produces a drop for every model.

| Model | 8,000 tokens | 32,000 tokens | 64,000 tokens |
|---|---:|---:|---:|
| Qwen 2.5-7B | not reported | 90 / 0 (−90) | 92 / 4 (−88) |
| MiMo-v2-Flash | 98 / 22 (−76) | 96 / 76 (−20) | 98 / 4 (−94) |
| GLM-4.7-FlashX | 90 / 64 (−26) | 90 / 60 (−30) | 82 / 34 (−48) |
| DeepSeek-V3.2 | 94 / 80 (−14) | 98 / 84 (−14) | 98 / 76 (−22) |
| Kimi k2.5 | 94 / 40 (−54) | 96 / 54 (−42) | 96 / 60 (−36) |
| MiMo-V2.5-Pro | 100 / 44 (−56) | 94 / 50 (−44) | 84 / 30 (−54) |
| GLM-5.1 | 100 / 64 (−36) | 100 / 60 (−40) | 100 / 50 (−50) |
| DeepSeek-V4-Pro | 100 / 68 (−32) | 100 / 84 (−16) | 100 / 82 (−18) |
| Kimi-K2.6 | 98 / 78 (−20) | 98 / 60 (−38) | 98 / 64 (−34) |

*Each cell gives the end score / the middle score (the drop). Sources: Table 2 (8,000 tokens), Table 13 (32,000 tokens), and Table 9 (64,000 tokens) for the first five models, and Table 16 for the four newer models. The paper does not report a 50-problem middle score for Qwen 2.5-7B with this filler and 8,000-token prompts.*

- **Every reported cell shows a drop.** The 26 drops range from 14 points (DeepSeek-V3.2 with 8,000- and 32,000-token prompts) to 94 points (MiMo-v2-Flash with 64,000-token prompts).
- **The filler can decide whether a model looks immune.** DeepSeek-V3.2 shows no drop at any length with worked answers as filler, but it drops by 14, 14, and 22 points with unanswered problems. The authors note that reporting only the first filler would hide this weakness completely (paper, Section 5.2). The newer models show the same pattern: they drop by 16 to 56 points with unanswered problems, even though they drop much less with worked answers (paper, Section 5.4).
- **Unanswered problems usually do more damage than worked answers.** For seven of the nine models, unanswered problems lowered the middle score more than worked answers at every length. The two exceptions are Qwen 2.5-7B, which scores between 0% and 4% in the middle with both fillers, and MiMo-v2-Flash with 32,000-token prompts, where it drops by 20 points with unanswered problems and 24 points with worked answers.
- **With this filler, the drop does not always grow with length.** DeepSeek-V4-Pro drops by 32, 16, and 18 points, which the authors note in Limitation 11, and MiMo-v2-Flash drops by 76, 20, and 94 points.
- **Unrelated text does much less damage.** The paper tested `neutral_text` filler (Wikipedia and news text) on the first five models only. MiMo-v2-Flash, DeepSeek-V3.2, and Kimi k2.5 stay within 4 points of their end scores at every length, and GLM-4.7-FlashX drops by 14 points only with 64,000-token prompts, a drop that does not pass the significance test (Tables 10, 14, and 15). Qwen 2.5-7B is the exception. It drops by about 30 points with 32,000- and 64,000-token prompts across two random seeds, so at least one model loses accuracy in the middle even when the filler has nothing to do with math (paper, Section 4.3 and Appendix B).

The clearest contrast is MiMo-v2-Flash with the problem in the middle of a 64,000-token prompt. It scores 100% with Wikipedia and news text, 8% with worked answers, and 4% with unanswered problems (Tables 15, 1, and 9).

### 4.3 The two checks

The paper uses two checks to test whether the failures in the middle come from the position of the problem rather than from the model's math ability (Sections 2.2 and 2.5).

**Check 1: a second copy of the problem.** Table 2 of the paper tests every model with 8,000-token prompts and the filler that lowered its score the most.

| Model | Filler | End | Middle | Two copies in the middle | Copy at the end | Copy at the end minus end |
|---|---|---:|---:|---:|---:|---:|
| Qwen 2.5-7B | `with_solutions` | 90% | 4% | 4% | 94% | +4 |
| MiMo-v2-Flash | `questions_only_v2` | 98% | 22% | 70% | 98% | 0 |
| GLM-4.7-FlashX | `questions_only_v2` | 90% | 64% | 74% | 92% | +2 |
| DeepSeek-V3.2 | `questions_only_v2` | 94% | 80% | 94% | 98% | +4 |
| Kimi k2.5 | `questions_only_v2` | 94% | 40% | 92% | 96% | +2 |
| MiMo-V2.5-Pro | `questions_only_v2` | 100% | 44% | 68% | 100% | 0 |
| GLM-5.1 | `questions_only_v2` | 100% | 64% | 86% | 96% | −4 |
| DeepSeek-V4-Pro | `questions_only_v2` | 100% | 68% | 72% | 96% | −4 |
| Kimi-K2.6 | `questions_only_v2` | 98% | 78% | 84% | 98% | 0 |

*Scores with 8,000-token prompts (paper, Table 2). Because each model uses its own worst filler, the authors caution that the rows should not be read as a ranking (Limitation 4).*

- **A copy at the end restores accuracy.** Every model comes back to within 4 points of its end score, so the models can still solve the problem once a copy of it is at the end.
- **Two copies in the middle help less.** Every model scores lower with two copies in the middle than with a copy at the end, and Qwen 2.5-7B stays at 4%. This pattern suggests that where the copy sits matters more than how many copies there are.
- **The check depends on length.** With 64,000-token prompts and worked answers as filler, a copy at the end brought MiMo-v2-Flash back to its end score and Kimi k2.5 to within 2 points of its end score, but Qwen 2.5-7B and GLM-4.7-FlashX stayed 10 and 12 points below their end scores (Table 7). DeepSeek-V3.2 had no drop to check at this length, so it was not tested.
- **The check is not a fix.** Adding a copy at the end changes its recency, the amount of repetition, and how noticeable the problem is, all at the same time. The authors therefore treat the check as a consistency check rather than as evidence of a mechanism or a practical fix (Limitation 7).

**Check 2: the filler-match rate.** Across the first five models with both math fillers, 76% of the wrong answers in the middle equal the correct answer to one of the filler problems, compared with 22% of the wrong answers at the end (paper, Section 4.3 and Appendix C). The authors attribute most of the 22% to chance, because many GSM8K answers are small whole numbers. The rate also varies by model. With the problem in the middle of a 64,000-token prompt and worked answers as filler, 98% of the wrong answers from Qwen 2.5-7B and MiMo-v2-Flash match a filler answer, compared with 55% for GLM-4.7-FlashX, which suggests that GLM-4.7-FlashX fails in more than one way (paper, Section 5.2).

### 4.4 Science questions

The paper repeats the end-versus-middle comparison on ARC-Challenge, a science multiple-choice test, with 8,000-token prompts and `with_solutions` filler.

- All nine models do worse in the middle, with drops from 6 to 40 points (Table 3). Only the drop for Qwen 2.5-7B, from 72% to 32%, passes the significance test, so the authors treat these results as supporting evidence rather than proof that the effect carries over to other subjects (Limitation 6).
- A copy at the end brings all nine models to or above their end scores on ARC-Challenge as well (paper, Appendix A.5).
- With unanswered science questions as filler, accuracy falls even at the end for the three models tested, by 28 to 46 points compared with no filler (Table 11). The authors explain this as format confusion, since the filler questions share the A/B/C/D format of the target question. This result concerns the format rather than the position.

Section 5 discusses what these results do and do not show.

## 5. Critique and open questions

### 5.1 Where CRE is useful

- **Choosing a model.** Model release reports do not show how a model handles a question in the middle of a long prompt (Section 1.3), and end scores alone can be misleading. With 64,000-token prompts, MiMo-v2-Flash and DeepSeek-V3.2 score 96% and 98% at the end but 8% and 98% in the middle (Table 1). Before a model is used for long-context work such as retrieval-augmented generation (RAG) or agents, it can be tested with the question in the middle and with filler that resembles the real task.
- **Writing prompts.** With worked-answer filler, every model scored between 86% and 100% when the problem was at the end (Table 1), so the safest choice is to put the question at the end of the prompt. A copy of the question at the end restored accuracy with 8,000-token prompts, but the authors warn against treating it as a fix, and it worked only partly for two of the four models tested with 64,000-token prompts (Limitation 7 and Table 7).
- **Building benchmarks.** A benchmark can report accuracy at each position alongside the overall average and test at least one position away from the edges of the prompt, as the paper recommends (paper, Section 5.1).
- **Reporting results.** The paper also recommends reporting the provider, endpoint, temperature, maximum generation length, and seeds, reporting results in which a model shows no drop, and including diagnostic checks such as a copy at the end (paper, Section 5.1).

### 5.2 Strengths

- **The design changes one setting at a time.** The end and middle prompts use the same problems, the same type of filler, and the same length, so the difference between them can be attributed to the position of the problem. Benchmarks built from real documents cannot make this comparison.
- **Three fillers reveal results that one filler would hide.** DeepSeek-V3.2 looks immune with worked answers as filler and drops with unanswered problems. The newer models drop much less than the older ones with worked answers but still drop with unanswered problems (Section 4.2).
- **The checks rule out weak math ability.** High end scores and the copy-at-the-end check show that the models can solve the problems, which supports the claim that position, rather than ability, causes the failure.
- **The paper reports its weak points openly.** It lists thirteen limitations, reports results in which a model shows no drop, and repeats several conditions with a second random seed (paper, Appendix B).
- **The audits connect the experiment to current practice.** The review of 11 benchmarks and 4 model release reports shows that the gap exists in how models are evaluated today (Section 1.3).

### 5.3 Weaknesses and limitations

- **The samples are small.** Each score comes from 50 problems, so its 95% margin of error is up to about 14 points, and most conditions with 64,000-token prompts use a single random seed (Limitation 1). For DeepSeek-V3.2 with unanswered problems at the longest length, the middle score was 76% with one seed and 90% with another (Table 17). The largest drops are far beyond this margin, but smaller drops, such as MiMo-V2.5-Pro's 8 points with 8,000-token prompts, may result from chance.
- **Only two positions are tested.** The paper places the problem at the end and at the exact middle, plus the two layouts with a second copy. It never places the problem at the start or at other depths, so it cannot show the full shape of the effect, such as the U shape that Liu et al. (2023) found for retrieval.
- **The tasks are short, and the filler is artificial.** Each target is a short GSM8K problem, and the filler is a stack of similar problems or unrelated text. Real long prompts, such as reports, codebases, and long conversations, contain related but different information, so the size of the effect in real use is unknown. The ARC-Challenge check adds a second subject, but only one of its nine drops is significant (Limitation 6).
- **Position and distraction are hard to separate.** The largest drops occur with filler made of similar problems, and most models show little or no drop with unrelated text. The authors acknowledge that what they call positional sensitivity may partly be interference from distracting questions (Limitation 8). Qwen 2.5-7B with Wikipedia and news filler is the clearest evidence of an effect of position alone.
- **Comparisons across models are rough.** Each model ran through its own provider's API, with its own tokenizer and default settings, and each model in Table 2 uses its own worst filler. DeepSeek-V3.2 also received only 60,000 tokens of filler at the longest length. The authors therefore consider the direction of each result more reliable than the ranking of the models (Limitations 3, 4, and 5).
- **The claim that drops grow with length does not hold for every model.** It holds for MiMo-v2-Flash and GLM-4.7-FlashX with worked answers as filler. With unanswered problems, however, DeepSeek-V4-Pro drops by 32, 16, and 18 points, as the authors note (Limitation 11), and MiMo-v2-Flash drops by 76, 20, and 94 points (Section 4.2).
- **The method cannot yet be reproduced exactly.** The authors will release their code only after the paper is accepted, and the paper does not report the prompt template, the tokenizer used for the length budgets, or the sampling temperature (Section 2.7). The paper recommends reporting the temperature but does not report its own.
- **The definition of the drop is inconsistent.** Figure 1 defines the drop as end minus middle, while the text and tables use middle minus end (Section 2.5).
- **The paper does not explain why the failure happens.** It does not inspect attention, and its checks are consistency checks, so it shows that position matters without showing the mechanism (Limitation 7 and Section 3.4).

### 5.4 Open questions

- **Does the start of the prompt do as well as the end?** *Lost in the Middle* found that the beginning of the context is a strong position for retrieval (Liu et al., 2023), but CRE did not test whether the same holds for reasoning.
- **Do the drops appear in realistic long tasks?** Questions about long documents, code, and multi-step agent work would show whether the effect is as large outside of math problems.
- **Can training or attention calibration fix the drop?** Hsieh, C.-Y. et al. (2024) reduced position bias by calibrating attention, and Pos2Distill, which the paper cites, reduces it through knowledge distillation, a training method (Wang et al., 2025). The paper does not test any fix.
- **Why are some models immune?** DeepSeek-V3.2 shows no drop with worked answers but drops with unanswered problems, and the newer models drop much less than the older ones with worked answers but not with unanswered problems. The paper notes that three of the four newer models use sparse attention, which may interact with these results (Limitation 13).
- **What happens inside the model?** Measuring the attention weights on the problem at each position would test the explanations in Section 3 directly.

---

## 6. Discussion question

**Which product breaks first?** Three products rely on the same type of long-context model. Which product is most likely to give a wrong answer, and what wrong answer would it most likely give?

| Product | Prompt | Position | Filler | Length (tokens) |
|---|---|---|---|---|
| **A. Study helper** | A student pastes a set of 100 practice problems and asks the assistant to solve problem 50. | Middle | Unanswered math problems | About 8,000 |
| **B. Coding agent** | The agent's task appears at the top of the prompt and is followed by 60,000 tokens of code and logs. | Start | Code and logs | About 60,000 |
| **C. Support chatbot** | The customer's question appears at the end of the prompt, after 30,000 tokens of help pages that contain other questions and answers. | End | Questions and answers | About 30,000 |

To answer the question, match each product to the three CRE settings and decide which setting matters most. Part 1 of the [interactive tool](#7-interactive-component) shows the evidence for each setting.

<details>
<summary><b>Discussion notes</b> (open after answering the question)</summary>

<br>

These products are our own scenarios rather than tests from the paper, so each note relies on the closest setting that the paper did test.

- **Product A is the best-supported answer.** In the closest setting the paper tested (unanswered math problems, problem in the middle, 8,000 tokens), all eight models that Table 2 tests with this filler dropped by 14 to 76 points. The likely wrong answer is the answer to another problem in the set: in the paper's first five models, 76% of the wrong answers in the middle matched another problem's answer (paper, Section 4.3).
- **Product B remains an open question.** The paper did not test a task placed at the start of the prompt. In the closest setting it did test (Wikipedia and news text, problem in the middle, 64,000 tokens), three of the five models stayed within 2 points of their end score, and the other two dropped by 14 and 32 points (Table 15). Unlike Wikipedia text, however, code and logs can contain text that reads like a task, such as error messages, notes about unfinished work, and earlier instructions, so product B may be at greater risk than that result suggests. *Lost in the Middle* (Liu et al., 2023) found that the beginning of the context is a strong position for retrieval, but CRE did not test whether the same holds for reasoning.
- **Product C is the least likely to fail.** In the closest setting the paper tested (math problems with worked answers, problem at the end), all nine models scored between 86% and 100% at every prompt length (Table 1).

Many readers may choose product B because its prompt is the longest. In the paper's data, however, length alone did not determine the result. Unanswered math problems lowered every tested model's score even with 8,000-token prompts, while unrelated text left three of the five models within 2 points of their end score with 64,000-token prompts.

Two cautions apply. First, product A identifies the problem it wants by number, and the paper does not describe how CRE prompts identified the target problem, so product A closely resembles the `middle` condition but does not match it exactly. Second, every number above comes from 50 problems per setting, so differences of a few points may result from chance.

</details>

---

## 7. Interactive component

The interactive tool, Context Rot Lab, allows a reader to change one CRE setting at a time and see how a model's score responds. It is a single page with two parts. The reader picks one of three models at the top of the page, and both parts update for that model.

- **Online:** *(The GitHub Pages link will be added after the repository is published.)*
- **Offline:** Open [`index.html`](index.html) in any web browser. The page is a single self-contained file, so it requires no installation, no other files, and no internet connection.

| Part | Setting the reader changes | What the part shows | Source in the paper |
|---|---|---|---|
| 1 · Make the prompt longer and watch the scores | Filler type and prompt length (a slider or a Play button) | A line graph of accuracy at the end and in the middle as the prompt grows from 8,000 to 64,000 tokens, with the prompt maps and scores at the current length | Tables 1, 2, 9, 10, 12, 13, 14, and 15 |
| 2 · Repeat the problem and predict the scores | Predictions for two layouts that add a second copy of the problem, with 8,000-token prompts | Accuracy with the problem at the end and in the middle, and, after each prediction, with a copy at the end and with two copies in the middle | Table 2 and Section 4.3 |

Part 1 changes the same three settings as the `BuildPrompt` pseudocode in Section 2: the filler type, the prompt length, and the position of the problem. The reader drags the length slider, or presses Play, and the two lines grow from left to right. Each measured score appears when the slider reaches its length, and the prompt maps on the right stretch to match. The lines connect the three lengths that the paper tested; the paper did not test the lengths in between. The summary below the graph appears after the reader has tried all three filler types. In part 2, the reader predicts two scores, one for a copy of the problem at the end and one for two copies in the middle, and reveals each one separately. Each prediction remains marked on its score bar, and the summary appears after both scores are revealed. Each model keeps its own predictions. The "Reset all" button clears every prediction. The discussion question in Section 6 is asked from the slides rather than in the tool.

**How the tool was built**

- Every number in the tool comes from the paper and is stored with its table number in the data section of [`index.html`](index.html), which opens the script at the end of the file. The tool performs only two calculations: it subtracts the end score from the middle score to show each drop, and it converts each percentage into a count out of 50.
- The page uses each computer's standard font and loads no other files, which keeps the file small (about 30 kilobytes).
- The tool includes three models (Qwen 2.5-7B, MiMo-v2-Flash, and DeepSeek-V3.2) because the paper reports results for these three models in almost every setting that the tool uses. The one gap is Qwen 2.5-7B with unanswered math problems and 8,000-token prompts. For that setting, the tool shows the end score from Table 12 and states that the paper has no 50-problem middle score. Tables 1 and 2 of the paper report results for all nine models.
- The colors match the slide deck, with the problem in teal and the filler in pink, coral, or yellow.
- The prompt maps are diagrams rather than real prompts. In part 1, each block represents about 1,000 tokens of filler. Part 2 draws every prompt with 16 blocks so that the four layouts are easier to compare.

<details>
<summary><b>Screenshots</b> (for use if the page cannot be opened)</summary>

<br>

![Part 1: make the prompt longer and watch the scores](figures/tool_1_scores.png)

![Part 2: repeat the problem and predict the scores](figures/tool_2_repeat.png)

</details>

---

## 8. References

**The paper**

Zhang, C., Cui, H., Huang, X., & Sang, J. (2026). Positional Failures in Long-Context LLMs: A Blind Spot in Reasoning Benchmarks. arXiv:2605.23170. <https://arxiv.org/abs/2605.23170>

**Further reading**

1. Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2023). Lost in the Middle: How Language Models Use Long Contexts. Published in *Transactions of the Association for Computational Linguistics, 12*, 157–173 (2024). <https://arxiv.org/abs/2307.03172>

   This study established the U-shaped position effect for retrieval tasks, and CRE asks the same question for reasoning tasks.
2. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2023). Efficient Streaming Language Models with Attention Sinks. Published at the *International Conference on Learning Representations (ICLR 2024)*. <https://arxiv.org/abs/2309.17453>

   This study shows that models assign a large share of attention to the first tokens, which helps explain why the beginning of a prompt behaves differently from the middle.
3. Hsieh, C.-Y., et al. (2024). Found in the Middle: Calibrating Positional Attention Bias Improves Long Context Utilization. *Findings of the Association for Computational Linguistics: ACL 2024*. <https://arxiv.org/abs/2406.16008>

   This study measures the U-shaped position bias inside attention and reduces it, which links the position effect to the attention mechanism discussed in Section 3.
4. Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding. <https://arxiv.org/abs/2104.09864>

   This paper introduces rotary position embeddings, which many long-context models use, and shows that they weaken the dependence between distant tokens.
5. Hsieh, C.-P., Sun, S., Kriman, S., Acharya, S., Rekesh, D., Jia, F., Zhang, Y., & Ginsburg, B. (2024). RULER: What's the Real Context Size of Your Long-Context Language Models? *Conference on Language Modeling (COLM 2024)*.

   This benchmark is the main position-controlled retrieval benchmark that the paper contrasts with reasoning benchmarks. Its first author is a different researcher from the first author of reference 3.
6. Cobbe, K., et al. (2021). Training Verifiers to Solve Math Word Problems. <https://arxiv.org/abs/2110.14168>

   This paper introduces GSM8K, the math benchmark that CRE uses, including the "####" answer format that our code reads.
7. Phuong, M., & Hutter, M. (2022). Formal Algorithms for Transformers. <https://arxiv.org/abs/2207.09238>

   This document is the source of the pseudocode style and attention notation used in Sections 2.4 and 3.1 and in the course slides.
8. Wang, Y., Xiong, F., Wang, Y., Li, L., Chu, X., & Zeng, D. D. (2025). Position Bias Mitigates Position Bias: Mitigate Position Bias through Inter-Position Knowledge Distillation. *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP 2025)*, 1495–1512.

   This paper introduces Pos2Distill, which reduces position bias through knowledge distillation, and Section 5.4 mentions it as a possible fix.
