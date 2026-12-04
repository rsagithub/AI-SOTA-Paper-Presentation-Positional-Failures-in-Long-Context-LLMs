# Positional Failures in Long-Context LLMs

This repository explains Zhang, Cui, Huang, and Sang (2026), *"Positional Failures in Long-Context LLMs: A Blind Spot in Reasoning Benchmarks,"* [arXiv:2605.23170](https://arxiv.org/abs/2605.23170). The paper shows that some long-context large language models (LLMs) solve a math problem almost every time when it is the last part of the prompt but often fail when the same problem sits in the middle, and that current benchmarks and model release reports do not measure this failure.

**Interactive tool:** [Context Rot Lab](https://rsagithub.github.io/AI-SOTA-Paper-Presentation-Positional-Failures-in-Long-Context-LLMs/) shows the paper's scores for three of its models: Qwen 2.5-7B, MiMo-v2-Flash, and DeepSeek-V3.2. In part 1, the reader picks a filler and watches the accuracy at the end and in the middle change as the prompt grows. In part 2, the reader predicts what happens when a second copy of the problem is added. Every number comes from the paper and is stored with its table number in [`index.html`](index.html), a single file that also works offline.

1. [Problem and contribution](#1-problem-and-contribution)
2. [How it works](#2-how-it-works)
3. [Connection to the transformer](#3-connection-to-the-transformer)
4. [Results](#4-results)
5. [Critique and open questions](#5-critique-and-open-questions)
6. [Discussion question](#6-discussion-question)
7. [References](#7-references)

---

## 1. Problem and contribution

### 1.1 An example

In one experiment, each prompt hides one grade-school math problem among about 64,000 tokens of other math problems with worked answers, and the model is asked to solve that problem. Only the position of the problem differs between the two versions (Table 1).

| Where the problem sits | MiMo-v2-Flash accuracy |
|---|---:|
| At the end of the prompt | 96% |
| In the middle of the prompt | 8% |

The drop is not caused by weak math ability, because the model scores 96% when the problem is at the end. It is also not caused by a prompt that is too long, because 64,000 tokens fit within the model's 128,000-token context window. This result suggests that the position of the problem causes the drop.

### 1.2 Key terms

- The **context window** is the maximum number of tokens that a model accepts as input.
- The **context length** is the number of tokens in a prompt. The paper tests lengths of 8,000, 32,000, and 64,000 tokens.
- The **target task** is the one problem that the model must solve.
- The **filler** is all other text in the prompt, which pads the prompt to the chosen length.
- The **position** is where the target task sits within the filler, such as at the end or in the middle.
- The **drop** is the middle-position accuracy minus the end-position accuracy, in percentage points. For example, a drop of −88 points means that the model scores 88 points lower when the task is in the middle.

### 1.3 What earlier work did

Long-context benchmarks fall into two groups that treat position differently.

**Retrieval benchmarks control position.** *Lost in the Middle* (Liu et al., 2023) found that in multi-document question answering, models use information at the beginning or end of the context far better than information in the middle. Needle-in-a-Haystack (NIAH; Kamradt, 2023) and RULER (Hsieh, C.-P. et al., 2024) made position an experimental variable by hiding a fact at different depths and checking whether the model retrieves it, and later benchmarks such as LongPiBench, NoLiMa, and Counting-Stars extended this design. However, these benchmarks mainly test whether a model can find information rather than whether it can reason with it.

**Reasoning benchmarks do not control position.** SCROLLS, ZeroSCROLLS, L-Eval, LongBench, LooGLE, and 100-LongBench use real long documents, so the key information sits wherever the original document put it. As a result, these benchmarks report one average score and cannot separate the effect of position.

The authors sorted 11 long-context benchmarks by how they treat position (Appendix F, Table 22):

| Tier | How position is handled | Benchmarks |
|---|---|---|
| 1 | Position is the main variable | NIAH, RULER |
| 2 | Some control, but secondary | BABILong (analysis only in an appendix), LongReason (question only before or after the context) |
| Mixed | Retrieval subtasks controlled, reasoning subtasks not | InfiniteBench |
| 3 | Position neither controlled nor reported | LongBench, SCROLLS, ZeroSCROLLS, L-Eval, LooGLE, 100-LongBench |

None of the 11 benchmarks controls task position, filler content, and context length together for reasoning. A closely related method, Pos2Distill (Wang et al., 2025), separates position bias in retrieval from position bias in reasoning, but it aims to reduce the bias rather than to measure what benchmarks miss.

**An average can hide a large failure.** With 64,000-token prompts, Qwen 2.5-7B scores 94% with the problem at the end and 0% with it in the middle. A benchmark whose tasks fell evenly at these two positions would report about 47%, which would make a model that is nearly perfect or always wrong, depending on where the question is, look mediocre. This gap matters because real applications do not always put the question last. For example, retrieval-augmented generation (RAG) places retrieved documents around the question, agents carry their instructions through long histories of tool use, and chats bury earlier requests under later turns.

**Model release reports also leave out position.** The authors checked how four recent flagship releases (DeepSeek-V4-Pro, MiMo-V2.5-Pro, Kimi-K2.6, and GLM-5.1) present their results (Appendix G). None of the seven long-context benchmark families they tracked (NIAH, RULER, LongBench, HELMET, ∞Bench, BABILong, and LOFT) appears in any vendor's main results table, so all 28 combinations of benchmark and vendor are missing from those tables. Instead, every vendor leads its main table with agent and coding benchmarks. For example, DeepSeek-V4-Pro reports 80.6 on SWE-Bench Verified, 83.4 on BrowseComp, and 67.9 on Terminal-Bench. The few long-context results that do appear are outside the main table. DeepSeek reports LongBench-V2 only for its base model, and GLM-5.1 reports NIAH, RULER, and HELMET only in an architecture ablation on a smaller proxy model with 9 billion parameters. As a result, someone who chooses a model from its release report has little direct evidence about how its reasoning holds up when the question is not at the end.

### 1.4 What this paper adds

The paper contributes an evaluation method rather than a new model, training method, or fix. Its contributions fall into four parts.

1. The authors audit 11 long-context benchmarks and four model release reports and find that position-aware evaluation is mature for retrieval but largely missing for reasoning (Section 1.3).
2. They introduce **Context Rot Evaluation (CRE)**, a framework that varies task position, filler content, and context length one at a time (Section 2). They run CRE on GSM8K math problems and ARC-Challenge science questions with nine models, which include five earlier models and four newer releases from the same vendors.
3. They show that position, filler, and length together drive reasoning failures. Drops in the middle reach 94 points, some models fail badly while others are nearly immune, and a copy of the problem at the end restores accuracy with 8,000-token prompts (Section 4).
4. They recommend changes to how long-context reasoning is evaluated and reported (Section 5.1).

---

## 2. How it works

### 2.1 Overview

CRE measures how one setting affects accuracy while every other setting stays fixed. It hides a math problem that models usually solve inside a long block of other text, records whether the model still solves it, and then changes one setting, such as the position of the problem, and runs the same problems again. Any difference in accuracy can then be attributed to that setting. This design is similar to a teacher who gives a student a stack of 100 practice problems and asks the student to solve one marked problem. If the student solves the problem when it is on the last page but not when it is on page 50, the student has not forgotten the math, and the placement of the problem made the difference.

### 2.2 The three settings

| Setting | Levels | Meaning |
|---|---|---|
| Position | `end`, `middle` | Where the problem appears. These two levels form the main comparison. |
| | `middle_twice`, `middle_dup` | Diagnostic layouts with two copies of the problem, tested with 8,000-token prompts. `middle_dup` was also tested with 64,000-token prompts for four models (Table 7). |
| Filler | `with_solutions` | Other GSM8K problems with their worked solutions, the filler most similar to the task. |
| | `questions_only_v2` | Other GSM8K problems without solutions. |
| | `neutral_text` | Wikipedia and news text, the filler least similar to the task. |
| Length | 8,000, 32,000, and 64,000 tokens | The total length of the prompt. |

GSM8K is a set of grade-school math word problems (Cobbe et al., 2021), and the math filler comes from its training split (paper, Section 3.2). The main experiment crosses the three fillers with the three lengths, and each of the nine conditions compares `end` with `middle` on 50 problems drawn with random seed 42 (paper, Figure 1). At 64,000 tokens, DeepSeek-V3.2 received 60,000 tokens of filler to leave room for its reasoning output (paper, Section 3.3).

The diagram below shows the four layouts, where `[Q]` marks the target problem and each dash stands for filler.

```text
end            --------------------------------------- [Q]
middle         ------------------- [Q] -------------------
middle_twice   ----------- [Q] ----------- [Q] -----------
middle_dup     ----------------- [Q] ----------------- [Q]
```

Because every layout has the same token budget, the layouts with two copies have slightly less filler. In `middle`, the problem sits at the exact midpoint. The paper's text says only that `middle_twice` repeats the problem in the middle, but its Figure 1 draws the two copies at about one third and two thirds of the filler, so the diagram and the pseudocode follow the figure.

### 2.3 Pseudocode

The authors have not released an implementation, so these two algorithms are our pseudocode for the method in the paper's Section 3, written in the notation of *Formal Algorithms for Transformers* (Phuong and Hutter, 2022), which the course uses. The paper does not give its prompt template, the tokenizer behind the length budgets, its sampling temperature, or how it reads the answer from a reply, so the pseudocode uses a generic instruction I and takes the final number in the reply. In the algorithms, `tok(·)` counts the tokens in a piece of text, and `join(·)` places pieces of text one after another. The closest published code that we found is the Needle-in-a-Haystack repository (Kamradt, 2023), which places one target at a chosen depth of a filler context, the step that lines 6 and 7 of Algorithm 1 perform.

```text
Algorithm 1: BuildPrompt(q, F, φ, L, λ)
Input:   q, the target problem
         F, a pool of filler items that does not contain q (math filler: GSM8K training split)
         φ ∈ {with_solutions, questions_only_v2, neutral_text}, the filler type
         L ∈ {8000, 32000, 64000}, the token budget
         λ ∈ {end, middle, middle_twice, middle_dup}, the layout
Output:  P, the prompt text
1   c ← slots(λ)                      # end: (1), middle: (1/2)
                                      # middle_twice: (1/3, 2/3), middle_dup: (1/2, 1)
2   B ← L − tok(I) − |c| · tok(q)     # room left for filler; I is the instruction
3   f ← empty list
4   for x in shuffle(F):              # same seed for every λ
5       if tok(f) + tok(format_φ(x)) ≤ B: append format_φ(x) to f
6   for each c_j: k_j ← the item boundary nearest c_j · tok(f)
7   return join(I, f[1..k_1], q, f[k_1+1..k_2], q, …, f[k_|c|+1..end])
```

```text
Algorithm 2: Score(M, Q, F, φ, L, λ)
Input:   M, the model, which maps a prompt to a reply
         Q = {(q_1, y_1), …, (q_N, y_N)}, N = 50 target problems with their correct answers
         F, φ, L, λ as in Algorithm 1
Output:  Acc_λ, the accuracy in percent, and Match_λ, the filler-match rate in percent
1   for i = 1, …, N:
2       P ← BuildPrompt(q_i, F, φ, L, λ)
3       ŷ_i ← the final number in M(P)
            # M = DInference (Phuong and Hutter, 2022, Algorithm 14)
            # attention in M: softmax(S_masked / √d_attn) V
4       A_i ← the correct answers to the filler problems in P
5   Acc_λ ← percentage of problems with ŷ_i = y_i              # equation in Section 2.4
6   Match_λ ← percentage of wrong ŷ_i that are in A_i          # equation in Section 2.4
7   return Acc_λ, Match_λ
# Run once with λ = end and once with λ = middle.
```

The drop for one filler and length is Acc_λ with λ = `middle` minus Acc_λ with λ = `end`. The filler-match rate in line 6 is the paper's filler answer matching scorer, and the `middle_dup` layout is its duplicate-at-end probe; these are the paper's two diagnostic tools (paper, Section 3.6). With `neutral_text` filler, the prompt contains no filler problems, so A_i is empty and the filler-match rate does not apply. The two comments under line 3 connect the model to the transformer (Section 3.1).

### 2.4 Scoring

**Accuracy** is the percentage of the 50 problems that the model answers correctly in one layout:

```math
\text{Acc}_\lambda = \frac{100}{N}\sum_{i=1}^{N} \mathbb{I}\left[\hat{y}_i^{(\lambda)} = y_i\right]
```

- $`\text{Acc}_\lambda`$ is the accuracy, in percent, when the problem is in layout $`\lambda`$.
- $`N`$ is the number of target problems, which is 50.
- $`\hat{y}_i^{(\lambda)}`$ is the model's final answer to problem $`i`$ in layout $`\lambda`$.
- $`y_i`$ is the correct answer to problem $`i`$.
- $`\mathbb{I}[\cdot]`$ equals 1 when the statement inside the brackets is true and 0 otherwise.

**Drop** is the difference in accuracy between the two positions, in percentage points:

```math
\text{Drop} = \text{Acc}_{\text{middle}} - \text{Acc}_{\text{end}}
```

A negative drop means that the model does worse when the problem is in the middle. The paper's text and tables use this definition, but its Figure 1 states the difference the other way (end minus middle).

**Filler-match rate** measures how often a wrong answer is the correct answer to a different problem in the prompt:

```math
\text{Match} = 100 \cdot \frac{\left|\lbrace i : \hat{y}_i \ne y_i \text{ and } \hat{y}_i \in A_i \rbrace\right|}{\left|\lbrace i : \hat{y}_i \ne y_i \rbrace\right|}
```

- $`A_i`$ is the set of correct answers to the filler problems in prompt $`i`$.
- The numerator counts the wrong answers that equal one of those filler answers, and the denominator counts all wrong answers.

**Statistical testing.** Each score comes from only 50 problems, so at 50% accuracy the 95% confidence interval is about ±14 points, because $`1.96\sqrt{0.5 \times 0.5 / 50} \approx 0.139`$ (Limitation 1). To find drops larger than chance would produce, the paper uses Fisher's exact test, which compares two counts out of 50, such as 48 correct answers at the end and 4 in the middle. Because Table 1 contains 27 drops, the paper also applies a Bonferroni correction, so each drop must reach $`p < 0.01 / 27 \approx 3.70 \times 10^{-4}`$. Six of the 27 drops pass.

---

## 3. Connection to the transformer

The paper shows that position changes accuracy, but it does not test why. The authors describe their diagnostic probes as consistency checks rather than evidence of a mechanism (Limitation 7). This section connects the results to the transformer as we studied it in class and to other studies of the mechanism. Each connection is a possible explanation, not a finding of this paper.

### 3.1 Where the transformer fits

In Algorithm 2, the model M is a decoder-only transformer. M(P) is DInference (Phuong and Hutter, 2022, Algorithm 14), which runs the forward pass DTransformer (their Algorithm 10) once for each new token and samples that token from the predicted probabilities. CRE never changes the transformer, only the prompt P, so any change in accuracy comes from how the transformer processes that prompt.

Each new token draws on the earlier tokens through attention. The attention weights for one token are positive and sum to 1, so attention works like a fixed budget: more weight on one part of the prompt leaves less for the rest. In the course notation, one attention head computes the following (biases are omitted):

```math
S = QK^{\top}, \qquad \tilde{V} = \operatorname{softmax}\!\left(\frac{S_{\text{masked}}}{\sqrt{d_{\text{attn}}}}\right)V
```

- $`X \in \mathbb{R}^{\ell \times d_e}`$ has one row per token (the token embedding plus its position information), and $`\ell`$ is the number of tokens.
- $`Q = XW_q`$, $`K = XW_k`$, and $`V = XW_v`$ are the queries, keys, and values, each with one row per token.
- $`S = QK^{\top}`$ is an $`\ell \times \ell`$ matrix of scores, in which row $`t`$ measures how strongly token $`t`$ matches every other token.
- $`S_{\text{masked}}`$ is $`S`$ with every future position set to $`-\infty`$ (the causal mask), so token $`t`$ attends only to tokens $`1, \dots, t`$.
- $`d_{\text{attn}}`$ is the dimension of each query and key, and dividing by $`\sqrt{d_{\text{attn}}}`$ keeps the scores from becoming too large.
- The softmax, applied to each row, turns the scores into weights that are positive and sum to 1: $`\operatorname{softmax}(s)_j = e^{s_j} / \sum_k e^{s_k}`$.
- $`\tilde{V}`$ holds each token's updated representation, a weighted average of the rows of $`V`$.

Because the answer comes after the whole prompt, every answer token can attend to every prompt token, wherever the problem is. Therefore, the architecture does not prevent the model from reading the middle, and the real question is how much attention weight the middle receives.

### 3.2 Three properties that may explain the results

**(a) Longer prompts spread attention more thinly.** Suppose that the problem is 100 tokens long, the filler is $`n`$ tokens long, every problem token gets the score $`s`$, and every filler token gets the score $`f`$. The problem's share of attention is

```math
\text{share} = \frac{100\, e^{s}}{100\, e^{s} + n\, e^{f}}
```

| Score advantage of the problem, $`s - f`$ | 8,000 filler tokens | 32,000 filler tokens | 64,000 filler tokens |
|---|---:|---:|---:|
| 0 (no preference) | 1.23% | 0.31% | 0.16% |
| 1 | 3.29% | 0.84% | 0.42% |
| 3 | 20.07% | 5.91% | 3.04% |

This calculation is our own illustration rather than a result from the paper, and it is simplified, since real models have many layers and heads and do not score tokens this uniformly. Even so, it shows that the same score advantage yields a smaller share as the prompt grows, which fits the paper's finding that drops grow with length for some models, such as MiMo-v2-Flash (12, 24, and 88 points; Table 1).

**(b) Models favor the beginning and the end of the context.**

- *Lost in the Middle* (Liu et al., 2023) found that accuracy forms a U shape across positions in multi-document question answering, with the lowest accuracy in the middle.
- Xiao et al. (2023) found that models give a large share of attention to the first few tokens regardless of their meaning, and called these tokens attention sinks.
- *Found in the Middle* (Hsieh, C.-Y. et al., 2024) measured a U-shaped position bias in the attention weights themselves and showed that removing it helps models use information in the middle.
- In class, position entered the model as a vector $`W_p[t,:]`$ added to each token embedding. Many long-context models, including Qwen 2.5, use rotary position embeddings (RoPE) instead, which make the score between two tokens depend on their distance, and this dependence decays as the distance grows (Su et al., 2021). Nearby tokens, including those at the end of the prompt, therefore get an advantage.

The `end` position benefits from this recency advantage, and the `middle` position benefits from neither edge. The paper's diagnostic check fits this explanation: a copy of the problem at the end brings all nine models within 4 points of their end score with 8,000-token prompts, while a second copy in the middle helps less (Table 2).

**(c) Text that resembles the problem competes for attention.** An attention score is the dot product of a query and a key, so tokens whose keys align with the current query score higher. Math filler plausibly produces keys similar to those of the problem, and Wikipedia text does not, so similar filler lowers the advantage $`s - f`$ in the share formula above. Two results fit this explanation. With the problem in the middle of a 64,000-token prompt, MiMo-v2-Flash scores 100% with Wikipedia and news filler, 8% with worked answers, and 4% with unanswered math problems (Tables 15, 1, and 9). In the first five models, 76% of the wrong answers in the middle matched another problem's answer (paper, Section 4.3), which is what would happen if the model attended to a different problem and solved it instead. The paper notes that its results may partly reflect interference from distracting questions (Limitation 8).

### 3.3 Summary and limits

| Finding from CRE | Possible transformer explanation | Tested in the paper? |
|---|---|---|
| The middle position is worse than the end | A bias toward the beginning and end, and the advantage RoPE gives nearby tokens (3.2b) | No |
| Drops grow with prompt length for some models | The softmax spreads attention over more tokens (3.2a) | No |
| Unanswered math problems lower accuracy in the middle much more than Wikipedia text | Similar keys compete for attention (3.2c) | No |
| Wrong answers match filler answers | The model attends to another problem and solves it (3.2c) | Partly: the match rate is measured, but attention is not |
| A copy at the end restores accuracy with 8,000-token prompts | The copy gets the recency advantage (3.2b) | Partly: the probe changes recency, repetition, and salience at once (Limitation 7) |

These explanations also have several limits.

- The paper does not inspect attention weights, so none of these mechanisms is confirmed for the models it tested.
- Real models have many layers and heads, and later layers can move information between positions, so low attention in one head does not mean that the information is lost.
- Three of the four newer models use sparse attention, such as DeepSeek Sparse Attention, which attends to only a subset of tokens and may interact with the results in ways the paper cannot separate (Limitation 13).
- Reasoning models could restate the problem in their chain of thought, which would move it closer to the end. The paper checked DeepSeek-V3.2 and Kimi k2.5 and found restatement rates below 10% (Appendix E.2).

---

## 4. Results

Every score is the percentage of 50 GSM8K problems answered correctly, so every score is a multiple of 2, and a difference of a few points can be chance (Section 2.4). Each drop is the middle score minus the end score. The first five models are Qwen 2.5-7B, MiMo-v2-Flash, GLM-4.7-FlashX, DeepSeek-V3.2 (run in reasoning mode and called "DeepSeek-R" in the paper's tables), and Kimi k2.5. The four newer models are MiMo-V2.5-Pro, GLM-5.1, DeepSeek-V4-Pro, and Kimi-K2.6. [Context Rot Lab](https://rsagithub.github.io/AI-SOTA-Paper-Presentation-Positional-Failures-in-Long-Context-LLMs/) shows these results for three of the models: part 1 covers Sections 4.1 and 4.2, and part 2 covers Section 4.3.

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

*Each cell gives the end score / the middle score (the drop), from Table 1. A star marks the six drops that pass Fisher's exact test after the Bonferroni correction. At 64,000 tokens, DeepSeek-V3.2 received 60,000 tokens of filler.*

- **Every model solves the problems when they come last.** End scores are between 86% and 100% for all nine models at every length, so a low middle score is not caused by weak math ability.
- **The models fall on a spectrum.** Among the first five models, Qwen 2.5-7B, MiMo-v2-Flash, and GLM-4.7-FlashX drop by more than 10 points at one length or more, while DeepSeek-V3.2 and Kimi k2.5 stay within 6 points at every length.
- **For some models, the drop grows with length.** MiMo-v2-Flash drops by 12, 24, and 88 points, and GLM-4.7-FlashX drops by 12, 20, and 34 points. Qwen 2.5-7B already scores 4% in the middle with 8,000-token prompts, so its drop has little room to grow.
- **The newer models drop less with this filler.** With 64,000-token prompts, GLM-5.1, DeepSeek-V4-Pro, and Kimi-K2.6 stay within 4 points of their end scores, and MiMo-V2.5-Pro drops by 32 points, compared with 88 points for the older MiMo-v2-Flash (paper, Section 5.4).

### 4.2 Filler type

With `questions_only_v2` filler, which consists of other math problems without answers, every model drops.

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

*Each cell gives the end score / the middle score (the drop). Sources: Tables 2, 13, and 9 for the first five models at 8,000, 32,000, and 64,000 tokens, and Table 16 for the four newer models. The paper does not report a 50-problem middle score for Qwen 2.5-7B with this filler and 8,000-token prompts.*

- **Every reported cell shows a drop.** The 26 drops range from 14 points (DeepSeek-V3.2 at 8,000 and 32,000 tokens) to 94 points (MiMo-v2-Flash at 64,000 tokens).
- **The filler can decide whether a model looks immune.** DeepSeek-V3.2 shows no drop at any length with worked answers but drops by 14, 14, and 22 points with unanswered problems, and the authors note that reporting only the first filler would hide this weakness (paper, Section 5.2). The newer models also drop much less with worked answers than with unanswered problems, where they drop by 16 to 56 points (paper, Section 5.4).
- **Unanswered problems usually do more damage than worked answers.** Seven of the nine models score lower in the middle with unanswered problems at every length. The exceptions are Qwen 2.5-7B, which scores between 0% and 4% in the middle with both fillers, and MiMo-v2-Flash with 32,000-token prompts (76% with unanswered problems and 74% with worked answers).
- **With this filler, the drop does not always grow with length.** DeepSeek-V4-Pro drops by 32, 16, and 18 points (Limitation 11), and MiMo-v2-Flash drops by 76, 20, and 94 points.
- **Unrelated text does much less damage.** The paper tested `neutral_text` filler on the first five models only. MiMo-v2-Flash, DeepSeek-V3.2, and Kimi k2.5 stay within 4 points of their end scores at every length, and GLM-4.7-FlashX drops by 14 points only with 64,000-token prompts, which is not significant (Tables 10, 14, and 15). Qwen 2.5-7B is the exception: it drops by about 30 points with 32,000- and 64,000-token prompts across two random seeds, so at least one model loses accuracy in the middle even when the filler has nothing to do with math (paper, Section 4.3 and Appendix B).

### 4.3 The two checks

The paper uses two checks to test whether the failures in the middle come from the position of the problem rather than from the model's math ability (Sections 2.3 and 2.4).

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

*Scores with 8,000-token prompts (Table 2). Because each model uses its own worst filler, the authors caution that the rows should not be read as a ranking (Limitation 4).*

- **A copy at the end restores accuracy.** Every model comes back to within 4 points of its end score, so the models can still solve the problem once a copy of it is at the end.
- **Two copies in the middle help less.** Every model scores lower with two copies in the middle than with a copy at the end, and Qwen 2.5-7B stays at 4%, so where the copy sits matters more than how many copies there are.
- **The check depends on length.** With 64,000-token prompts and worked answers as filler, a copy at the end brought MiMo-v2-Flash back to its end score and Kimi k2.5 to within 2 points, but Qwen 2.5-7B and GLM-4.7-FlashX stayed 10 and 12 points below their end scores (Table 7). DeepSeek-V3.2 had no drop to check at this length.
- **The check is not a fix.** A copy at the end changes recency, repetition, and how noticeable the problem is, all at once, so the authors treat it as a consistency check rather than as evidence of a mechanism or a practical fix (Limitation 7).

**Check 2: the filler-match rate.** Across the first five models with both math fillers, 76% of the wrong answers in the middle equal the correct answer to one of the filler problems, compared with 22% at the end (paper, Section 4.3 and Appendix C). The authors attribute most of the 22% to chance, because many GSM8K answers are small whole numbers. The rate varies by model. With the problem in the middle of a 64,000-token prompt and worked answers as filler, 98% of the wrong answers from Qwen 2.5-7B and MiMo-v2-Flash match a filler answer, compared with 55% for GLM-4.7-FlashX, which suggests that GLM-4.7-FlashX fails in more than one way (paper, Section 5.2).

### 4.4 Science questions

The paper repeats the end-versus-middle comparison on ARC-Challenge, a science multiple-choice test, with 8,000-token prompts and `with_solutions` filler.

- All nine models do worse in the middle, with drops from 6 to 40 points (Table 3). Only the drop for Qwen 2.5-7B, from 72% to 32%, passes the significance test, so the authors treat these results as supporting evidence rather than proof that the effect carries over to other subjects (Limitation 6).
- A copy at the end brings all nine models to or above their end scores on ARC-Challenge as well (Appendix A.5).
- With unanswered science questions as filler, accuracy falls even at the end, by 28 to 46 points compared with no filler, for the three models tested (Table 11). The authors attribute this drop to format confusion, because the filler questions share the A/B/C/D format of the target question. This result therefore concerns format rather than position.

---

## 5. Critique and open questions

### 5.1 Where CRE is useful

- **CRE can guide the choice of a model.** Release reports do not show how a model handles a question in the middle of a long prompt (Section 1.3), and end scores alone can be misleading. For example, with 64,000-token prompts, MiMo-v2-Flash and DeepSeek-V3.2 score 96% and 98% at the end but 8% and 98% in the middle (Table 1). Before a model is used for RAG or agents, it can be tested with the question in the middle and with filler that resembles the real task.
- **CRE results show where to put the question in a prompt.** With worked-answer filler, every model scored between 86% and 100% with the problem at the end (Table 1), so the safest choice is to put the question at the end. A copy of the question at the end restored accuracy with 8,000-token prompts, but it worked only partly for two of the four models tested with 64,000-token prompts, and the authors warn against treating it as a fix (Table 7 and Limitation 7).
- **CRE can improve how benchmarks are built.** The paper recommends reporting accuracy at each position alongside the average and testing at least one position away from the edges of the prompt (paper, Section 5.1).
- **CRE can improve how results are reported.** The paper also recommends disclosing the provider, endpoint, temperature, maximum generation length, and seeds, reporting results in which a model shows no drop, and including diagnostic checks such as a copy at the end (paper, Section 5.1).

### 5.2 Strengths

- **The design changes one setting at a time.** The end and middle prompts use 50 problems drawn with the same random seed, the same type of filler, and the same length, so the difference can be attributed to position. Benchmarks built from real documents cannot make this comparison.
- **Three fillers reveal results that one filler would hide.** DeepSeek-V3.2 looks immune with worked answers but drops with unanswered problems, and the newer models show a similar pattern (Section 4.2).
- **The checks make weak math ability an unlikely explanation.** High end scores and the copy-at-the-end check show that the models can solve the problems.
- **The paper reports its weak points openly.** It lists 13 limitations, reports results in which a model shows no drop, and repeats several conditions with a second random seed (Appendix B).
- **The audits connect the experiment to current practice.** The review of 11 benchmarks and four model release reports shows that the gap exists in how models are evaluated today (Section 1.3).

### 5.3 Weaknesses and limitations

- **The samples are small.** Each score comes from 50 problems, so its 95% margin of error is up to about 14 points, and most conditions with 64,000-token prompts use a single random seed (Limitation 1). For DeepSeek-V3.2 with unanswered problems at the longest length, the middle score was 76% with one seed and 90% with another (Table 17). The largest drops are far beyond this margin, but smaller drops, such as MiMo-V2.5-Pro's 8 points with 8,000-token prompts, may be chance.
- **Only two positions are tested.** A single copy of the problem is placed only at the end or at the exact middle (the two diagnostic layouts add a second copy), never at the start or at other depths, so the full shape of the effect, such as the U shape that Liu et al. (2023) found for retrieval, is unknown.
- **The tasks are short, and the filler is artificial.** Each target is a short math or science question, and the filler is a stack of similar questions or unrelated text. Real long prompts, such as reports, codebases, and long conversations, contain related but different information, so the size of the effect in real use is unknown.
- **Position and distraction are hard to separate.** The largest drops occur with filler made of similar problems, and most models show little or no drop with unrelated text, so what the paper calls positional sensitivity may partly be interference from distracting questions (Limitation 8). Qwen 2.5-7B with Wikipedia and news filler is the clearest evidence of an effect of position alone.
- **Comparisons across models are rough.** Each model was run through its own provider's online service, with its own tokenizer and default settings. In addition, each model in Table 2 uses its own worst filler, and DeepSeek-V3.2 had less filler at the longest length. The authors therefore consider the direction of each result more reliable than the ranking of the models (Limitations 3, 4, and 5).
- **Drops do not always grow with length.** The claim holds for MiMo-v2-Flash and GLM-4.7-FlashX with worked answers as filler, but not for DeepSeek-V4-Pro or MiMo-v2-Flash with unanswered problems (Limitation 11 and Section 4.2).
- **The method cannot yet be reproduced exactly.** The code will be released only after the paper is accepted, and the paper does not report the prompt template, the tokenizer used for the length budgets, or the sampling temperature (Section 2.3), even though it recommends reporting the temperature.
- **The sign of the drop is inconsistent.** Figure 1 defines the drop as end minus middle, while the text and tables use middle minus end (Section 2.4).
- **The paper does not explain why the failure happens.** It does not inspect attention, and its checks are consistency checks, so it shows that position matters without showing the mechanism (Limitation 7 and Section 3.3).

### 5.4 Open questions

- **Does the start of the prompt do as well as the end?** *Lost in the Middle* found that the beginning of the context is a strong position for retrieval (Liu et al., 2023), but CRE did not test whether the same holds for reasoning.
- **Do the drops appear in realistic long tasks?** Questions about long documents, code, and multi-step agent work would show whether the effect is as large outside of short math problems.
- **Can training or attention calibration fix the drop?** *Found in the Middle* (Hsieh, C.-Y. et al., 2024) reduced position bias by calibrating attention, and Pos2Distill (Wang et al., 2025) reduces it through knowledge distillation, but the paper does not test any fix.
- **Why do some models look immune with one filler but not another?** The paper notes that three of the four newer models use sparse attention, which may interact with these results (Limitation 13).
- **What happens inside the model?** Measuring the attention weights on the problem at each position would test the explanations in Section 3 directly.

---

## 6. Discussion question

Three products rely on the same type of long-context model. **Which product is most likely to give a wrong answer?**

| Product | Prompt | Position | Filler | Length (tokens) |
|---|---|---|---|---|
| **A. Study helper** | A student pastes a set of 100 practice problems and asks the assistant to solve problem 50. | Middle | Unanswered math problems | About 8,000 |
| **B. Coding agent** | The agent's task appears at the top of the prompt and is followed by 60,000 tokens of code and logs. | Start | Code and logs | About 60,000 |
| **C. Support chatbot** | The customer's question appears at the end of the prompt, after 30,000 tokens of help pages that contain other questions and answers. | End | Questions and answers | About 30,000 |

To answer the question, match each product to the three CRE settings and decide which setting matters most. Part 1 of [Context Rot Lab](https://rsagithub.github.io/AI-SOTA-Paper-Presentation-Positional-Failures-in-Long-Context-LLMs/) shows the evidence for each setting.

<details>
<summary><b>Discussion notes</b> (open after answering the question)</summary>

<br>

These products are our own scenarios rather than tests from the paper, so each note relies on the closest setting that the paper tested.

- **Product A is the best-supported answer.** In the closest tested setting (unanswered math problems, problem in the middle, 8,000 tokens), all eight models that Table 2 tests with this filler dropped by 14 to 76 points. Its most likely wrong answer is the answer to another problem in the set: in the first five models, 76% of the wrong answers in the middle matched another problem's answer (paper, Section 4.3).
- **Product B remains an open question.** The paper never placed the task at the start of the prompt. In the closest setting it tested (Wikipedia and news text, problem in the middle, 64,000 tokens), three of the five models stayed within 2 points of their end score, and the other two dropped by 14 and 32 points (Table 15). Code and logs, however, can contain text that reads like a task, such as error messages and earlier instructions, so product B may be at greater risk than that result suggests.
- **Product C is the least likely to fail.** In the closest tested setting (math problems with worked answers, problem at the end), all nine models scored between 86% and 100% at every length (Table 1).

Many readers may choose product B because its prompt is the longest, but in the paper's data, length alone did not decide the result. Unanswered math problems lowered every tested model's middle score even with 8,000-token prompts, while unrelated text left three of the five models within 2 points of their end score with 64,000-token prompts.

Two cautions apply. Product A asks for its problem by number, and the paper does not describe how CRE marked the target problem, so product A resembles the `middle` condition without matching it exactly. Every number above also comes from 50 problems per setting, so differences of a few points may be chance.

</details>

---

## 7. References

**The paper**

Zhang, C., Cui, H., Huang, X., & Sang, J. (2026). Positional Failures in Long-Context LLMs: A Blind Spot in Reasoning Benchmarks. arXiv:2605.23170. <https://arxiv.org/abs/2605.23170>

**Further reading**

1. Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2023). Lost in the Middle: How Language Models Use Long Contexts. Published in *Transactions of the Association for Computational Linguistics, 12*, 157–173 (2024). <https://arxiv.org/abs/2307.03172>

   This study established the U-shaped position effect for retrieval, and CRE asks the same question for reasoning.
2. Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2023). Efficient Streaming Language Models with Attention Sinks. Published at the *International Conference on Learning Representations (ICLR 2024)*. <https://arxiv.org/abs/2309.17453>

   This study shows that models give a large share of attention to the first tokens, which helps explain why the beginning of a prompt behaves differently from the middle.
3. Hsieh, C.-Y., et al. (2024). Found in the Middle: Calibrating Positional Attention Bias Improves Long Context Utilization. *Findings of the Association for Computational Linguistics: ACL 2024*. <https://arxiv.org/abs/2406.16008>

   This study measures the U-shaped position bias inside attention and reduces it, which links the position effect to the attention mechanism in Section 3.
4. Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding. <https://arxiv.org/abs/2104.09864>

   This paper introduces rotary position embeddings, which many long-context models use, and shows that they weaken the dependence between distant tokens.
5. Hsieh, C.-P., Sun, S., Kriman, S., Acharya, S., Rekesh, D., Jia, F., Zhang, Y., & Ginsburg, B. (2024). RULER: What's the Real Context Size of Your Long-Context Language Models? *Conference on Language Modeling (COLM 2024)*. <https://arxiv.org/abs/2404.06654>

   RULER and NIAH are the two benchmarks in the paper's audit that make position the main variable (Section 1.3), which is the practice CRE brings to reasoning. RULER's first author is a different researcher from the first author of reference 3.
6. Cobbe, K., et al. (2021). Training Verifiers to Solve Math Word Problems. <https://arxiv.org/abs/2110.14168>

   This paper introduces GSM8K, the math benchmark that supplies CRE's target problems and math filler.
7. Phuong, M., & Hutter, M. (2022). Formal Algorithms for Transformers. <https://arxiv.org/abs/2207.09238>

   This document is the source of the pseudocode notation in Section 2.3, which the course slides also use, and of DInference (its Algorithm 14), the model M in Algorithm 2.
8. Wang, Y., Xiong, F., Wang, Y., Li, L., Chu, X., & Zeng, D. D. (2025). Position Bias Mitigates Position Bias: Mitigate Position Bias through Inter-Position Knowledge Distillation. *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing (EMNLP 2025)*, 1495–1512.

   This paper introduces Pos2Distill, which reduces position bias through knowledge distillation and is one possible fix (Section 5.4).
9. Kamradt, G. (2023). Needle in a Haystack. GitHub repository. <https://github.com/gkamradt/needle-in-a-haystack>

   The paper cites this repository as the retrieval-side precedent for CRE, and its code places one target fact at a chosen depth of a long filler context, the same step that Algorithm 1 performs for a math problem.
