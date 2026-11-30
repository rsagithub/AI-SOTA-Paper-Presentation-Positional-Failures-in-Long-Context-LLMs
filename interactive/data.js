/*
 * Every number below comes from:
 *   Zhang, Cui, Huang & Sang (2026). "Positional Failures in Long-Context LLMs:
 *   A Blind Spot in Reasoning Benchmarks." arXiv:2605.23170.
 *
 * Task: GSM8K math word problems. Each score is the percentage of 50 problems
 * answered correctly (random seed 42), so every value is a multiple of 2
 * (one problem equals 2 percentage points).
 *
 * Filler keys (the text around the problem):
 *   ws      = "with_solutions"     -> other math problems with worked answers
 *   qo      = "questions_only_v2"  -> other math problems, no answers
 *   neutral = "neutral_text"       -> Wikipedia and news text
 *
 * "DeepSeek-V3.2" is DeepSeek-V3.2 in reasoning mode ("DeepSeek-R" in the
 * paper's tables). At the 64,000-token length it received 60,000 tokens of
 * filler rather than 65,000, which left room for its reasoning output (paper,
 * Section 3.3 and Limitation 5).
 */
window.CRE = {
  models: [
    { id: "qwen", name: "Qwen 2.5-7B" },
    { id: "mimo", name: "MiMo-v2-Flash" },
    { id: "deepseek", name: "DeepSeek-V3.2" }
  ],

  fillers: {
    // Each map block represents a portion of filler, not one problem.
    ws:      { name: "Math problems with worked answers", tip: "Other math problems with their worked answers" },
    qo:      { name: "Unanswered math problems",          tip: "Other math problems without answers" },
    neutral: { name: "Wikipedia and news text",           tip: "Wikipedia and news text" }
  },

  // Tab 1 "Position and length": filler = ws. Source: Table 1 (End and Drop columns;
  // middle = end + drop). The 64,000-token middle values also appear in Table 7.
  // The keys "8K", "32K", and "64K" are the paper's names for the three prompt lengths.
  move: {
    qwen:     { "8K": { end: 90, middle: 4 },  "32K": { end: 86, middle: 2 },  "64K": { end: 94, middle: 0 } },
    mimo:     { "8K": { end: 96, middle: 84 }, "32K": { end: 98, middle: 74 }, "64K": { end: 96, middle: 8 } },
    deepseek: { "8K": { end: 94, middle: 94 }, "32K": { end: 96, middle: 96 }, "64K": { end: 98, middle: 98 } }
  },

  // Tab 2 "Filler text": 64,000-token prompts.
  // ws: Table 1. qo: Table 9. neutral: Table 15.
  filler: {
    qwen:     { ws: { end: 94, middle: 0 },  qo: { end: 92, middle: 4 },  neutral: { end: 90, middle: 58 } },
    mimo:     { ws: { end: 96, middle: 8 },  qo: { end: 98, middle: 4 },  neutral: { end: 98, middle: 100 } },
    deepseek: { ws: { end: 98, middle: 98 }, qo: { end: 98, middle: 76 }, neutral: { end: 98, middle: 96 } }
  },

  // Tab 3 "Repeating the problem": 8,000-token prompts, each model with the filler
  // that lowered its score the most.
  // Source: Table 2 (End, Mid, Mid x2, Mid+End).
  probe: {
    qwen:     { filler: "ws", end: 90, middle: 4,  twice: 4,  dup: 94 },
    mimo:     { filler: "qo", end: 98, middle: 22, twice: 70, dup: 98 },
    deepseek: { filler: "qo", end: 94, middle: 80, twice: 94, dup: 98 }
  },

  // Facts quoted in the takeaways.
  facts: {
    // Section 4.2 and Table 2: with a copy at the end (middle_dup), all nine
    // models score within 4 points of their end score with 8,000-token prompts.
    dupWithin: 4,
    // Section 4.3 and Appendix C: share of wrong answers that equal the correct
    // answer of a filler problem (first five models, with_solutions and
    // questions_only_v2 fillers).
    fillerMatchMiddle: 76,
    fillerMatchEnd: 22
  },

  // Tab 4 "Discussion question" (which product breaks first?). The products are hypothetical scenarios;
  // the evidence lines cite the closest settings the paper tested.
  products: [
    {
      id: "A",
      name: "Study helper",
      desc: "A student pastes a set of 100 practice problems and asks the assistant to solve problem 50.",
      tokens: 8, filler: "qo", layout: "middle",
      chips: ["Position: middle", "Filler: unanswered math problems", "Length: about 8,000 tokens"],
      verdict: "Most likely to fail",
      tone: "bad",
      evidence: [
        "In the closest setting the paper tested (unanswered math problems, problem in the middle, 8,000 tokens), all eight models in Table 2 dropped by 14 to 76 points.",
        "The likely wrong answer is the answer to another problem in the set. In the paper's first five models, 76% of the wrong answers in the middle matched another problem's answer <span class=\"nw\">(Section 4.3)</span>."
      ]
    },
    {
      id: "B",
      name: "Coding agent",
      desc: "The agent's task appears at the top of the prompt and is followed by 60,000 tokens of code and logs.",
      tokens: 60, filler: "neutral", layout: "start",
      chips: ["Position: start", "Filler: code and logs", "Length: about 60,000 tokens"],
      verdict: "Not tested in the paper",
      tone: "open",
      evidence: [
        "The paper did not test a task placed at the start of the prompt.",
        "In the closest setting it did test (Wikipedia and news text, problem in the middle, 64,000 tokens), three of the five models stayed within 2 points of their end score, and the other two dropped by 14 and 32 points <span class=\"nw\">(Table 15)</span>.",
        "Unlike Wikipedia text, code and logs can contain text that reads like a task, such as error messages, notes about unfinished work, and earlier instructions."
      ]
    },
    {
      id: "C",
      name: "Support chatbot",
      desc: "The customer's question appears at the end of the prompt, after 30,000 tokens of help pages that contain other questions and answers.",
      tokens: 30, filler: "ws", layout: "end",
      chips: ["Position: end", "Filler: questions and answers", "Length: about 30,000 tokens"],
      verdict: "Least likely to fail",
      tone: "good",
      evidence: [
        "In the closest setting the paper tested (math problems with worked answers, problem at the end), all nine models scored between 86% and 100% at every prompt length <span class=\"nw\">(Table 1)</span>."
      ]
    }
  ]
};
