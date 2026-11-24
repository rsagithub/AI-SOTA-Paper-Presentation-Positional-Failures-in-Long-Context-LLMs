# Positional Failures in Long-Context LLMs

**A learning resource on** Zhang, Cui, Huang & Sang (2026), *"Positional Failures in Long-Context LLMs: A Blind Spot in Reasoning Benchmarks,"* [arXiv:2605.23170](https://arxiv.org/abs/2605.23170).

> **The paper in one sentence:** long-context LLMs can solve a math problem almost perfectly when it is the last thing in the prompt, then fail badly when the *same* problem sits in the middle. The benchmarks and model release reports we rely on are not set up to notice.

Read this README top to bottom. Each section builds on the one before it.

| # | Section | What you'll learn |
|---|---------|-------------------|
| 1 | [Problem and contribution](#1-problem-and-contribution) | What was missing in long-context evaluation, and what this paper adds |
| 2 | How it works *(coming next)* | The Context Rot Evaluation (CRE) design, with code and pseudocode |
| 3 | Connection to the transformer *(coming next)* | Why attention might lose the question in the middle |
| 4 | Results *(coming next)* | The evidence, with figures |
| 5 | Critique and open questions *(coming next)* | What the paper does and doesn't show |
| 6 | Discussion question *(coming next)* | A question to reason through |
| 7 | Interactive component *(coming next)* | Link to the hands-on demo |
| 8 | References *(coming next)* | The paper and further reading |

---

## 1. Problem and contribution

### 1.1 A motivating example

Take one grade-school math problem and hide it inside about 64,000 tokens of other math problems. Now ask a model to solve it.

| Where the problem sits | MiMo-v2-Flash accuracy |
|------------------------|-----------------------:|
| At the **end** of the prompt | **96%** |
| In the **middle** of the prompt | **8%** |

The two prompts contain the same problem, the same filler text and the same number of tokens. The only change is where the problem sits. *(Source: paper, Table 1, 64K tier, with_solutions filler.)*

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

This matters in practice because real long-context use rarely puts the question neatly last:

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
   - **76%** of middle-position wrong answers equal the answer to one of the *filler* problems, compared with **22%** at the end. The model often solves the wrong problem.
   - Adding a copy of the task at the end brings all 9 models back to within ±4pp of their end-position accuracy at 8K. They can still solve the problem; position is what changed.

4. **Recommendations for reporting:**
   - Report per-position accuracy, not just averages.
   - Test at least one interior position, not only the two ends.
   - Disclose the full inference setup (provider, temperature, max generation length, seeds).
   - Treat null results as findings.
   - Include diagnostic probes.

Section 2 explains how CRE builds each prompt, with code you can run.
