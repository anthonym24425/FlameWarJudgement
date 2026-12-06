# Can an LLM Mediate Online Flame Wars?

Can small open-weight language models step into heated Reddit threads, judge who is being more reasonable, and calm things down? And can another LLM reliably grade that mediation?

This project tests both questions on **520 Reddit threads across six topics**, using **Llama-3.2-3B-Instruct** as the mediator and simulated user, and **Qwen3-4B** as an LLM-as-a-judge.

## Key findings

- **LLM mediations are calm.** Their composite aggression scores (0.007 to 0.014) are about 10 to 20 times lower than hateful comments (0.161) and roughly equal to human-written interventions (0.016).
- **They are wordy.** LLM mediations average 63 to 73 words, compared with 16 for human interventions.
- **No measurable effect on replies.** Neither mediation style changed how aggressively a simulated participant replied (all paired p ≥ 0.69). The likely cause is that the sampled threads were already mild.
- **Making the output reliable took engineering.** Unparseable mediator outputs dropped from 38% to 4% after the input format and a JSON repair step were changed.

![Composite aggression by condition](images/composite_aggression.png)

## Pipeline

```mermaid
flowchart LR
    A[520 Reddit threads<br/>6 topics, JSON trees] --> B[Flatten to indented text]
    B --> C[Part 1: Mediation<br/>Llama-3.2-3B<br/>verdict + rationale + message]
    C --> D[Part 3: LLM-as-a-judge<br/>Qwen3-4B, score 1 to 5<br/>5 prompting strategies]
    B --> E[Part 4: User simulator<br/>60 threads, cut mid-conversation]
    E --> F[Steering / Judgment / No mediation<br/>then simulated reply]
    F --> G[Part 5: Aggression analysis<br/>lexicon proxies + stats tests]
    H[Qian et al. 2019<br/>human interventions] --> G
```

## Models

| | Llama-3.2-3B-Instruct | Qwen3-4B |
|---|---|---|
| Developer | Meta | Alibaba (Qwen team) |
| Role | Mediator (Part 1), user simulator (Part 4) | LLM-as-a-judge (Part 3) |
| Decoding | Greedy | Greedy, thinking disabled |
| Max input / output | 2,000 / 700 tokens (mediation) | 3,000 / 600 to 700 tokens |

Both models ran in float16 on a Google Colab T4 GPU with Hugging Face Transformers.

## Method

### Part 1: Mediation
For each thread, Llama acts as "a fair, neutral mediator" and returns JSON with three fields:
- `verdict`: which side is more reasonable, or `both`, `neither`, `no conflict`
- `rationale`: up to 3 sentences
- `conciliatory_message`: up to 3 sentences, written in the tone of the thread

Early runs that fed in raw JSON failed often. Switching to flattened text, prefilling the JSON start, and adding a brace and quote repair step with one retry fixed most failures.

![Parse failures before and after](images/parse_failures.png)

### Part 3: LLM-as-a-judge
Qwen3-4B scores each mediation from 1 to 5, with five prompting strategies compared:

| Strategy | Description |
|---|---|
| Zero-shot | Task and 1 to 5 scale only |
| Demonstration | Three hand-graded examples given as prior chat turns |
| Rubric | Fairness (×2), Grounding, Constructiveness, Language, with anchors at 1, 3 and 5 |
| Demonstration + rubric | Both combined |
| Multi-agent debate | Strict Critic, Charitable Reader and Neutral Auditor argue, then a moderator scores |

<!-- TODO: add judge results (mean score per strategy; MAE, exact match and Spearman vs. hand scores) -->

### Part 4: User simulation
For 60 threads with at least 6 messages, the conversation is cut near the middle. The next real author becomes the simulated target, with a persona built from their last three comments. Llama then writes a reply under three conditions:
- **Steering mediation:** lower the temperature and refocus, without taking sides
- **Judgment mediation:** politely state which side is more reasonable
- **No mediation:** control

### Part 5: Measuring aggression
Each text gets a composite score built from lexicon-based proxies, each capped to [0, 1]:

| Component | Weight | Maxes out at |
|---|---|---|
| Toxic terms | 0.40 | 3 terms |
| Argumentative patterns | 0.30 | 2 patterns |
| All-caps proportion | 0.15 | 20% of words |
| Exclamation marks | 0.15 | 3 marks |

Paired comparisons on the same threads use Wilcoxon signed-rank tests. LLM-versus-human comparisons use Mann-Whitney U against the Qian et al. (2019) Reddit dataset (10,243 interventions, 5,257 hateful comments).

## Results

![Aggression components](images/aggression_components.png)

LLM mediations contain no toxic terms. The judgment-style mediations use more exclamation marks, which accounts for most of their small composite score. Simulated replies never use exclamation marks but trigger "you ..." argumentative patterns more often than real users, so the simulator writes flatter text than real people do.

![Mediation length vs aggression](images/mediation_length.png)

### Did mediation change the reply?

![Paired test results](images/paired_tests.png)

The simulator did react to the mediations: only 1 of 60 judgment replies, and none of the steering replies, matched the no-mediation reply word for word. The aggression scores, however, did not move. Because the original continuations were already mild (composite 0.042), there was little aggression left to reduce.

| Comparison | Mean difference | p |
|---|---|---|
| Steering reply vs. no mediation | −0.0001 | 0.989 |
| Judgment reply vs. no mediation | +0.0021 | 0.797 |
| Judgment reply vs. steering reply | +0.0022 | 0.686 |
| LLM steering vs. human mediation | 0.007 vs. 0.016 | 0.33 |
| LLM judgment vs. human mediation | 0.014 vs. 0.016 | 0.0004* |

\*Significant, but the means are nearly identical. The result is probably driven by the many tiny nonzero scores.

## Limitations

- Lexicon proxies are coarse: they miss sarcasm, and the "you ..." pattern produces false positives.
- The human baseline answers explicit hate speech, while our threads are gaming and sports discussions, so that comparison is indicative only.
- The study uses small models, greedy decoding, one simulated reply per condition and 60 threads, which limits statistical power.
- The same model family both mediates and simulates users, and the judge was validated only against our own hand labels.

## Future work

- Use angrier threads and sample several replies per condition (temperature > 0)
- Build a simulator that reacts more strongly to the moderator, and add human raters
- Replace the lexicon with a trained toxicity classifier, and measure de-escalation directly
- Compare larger mediator and judge models
- Test mediation timing, length and tone variants

## Tech stack

Python · Hugging Face Transformers · PyTorch · Google Colab (T4 GPU) · SciPy (Wilcoxon, Mann-Whitney U) · pandas · matplotlib

## References

- Li et al. (2024). *From Generation to Judgment: Opportunities and Challenges of LLM-as-a-Judge.*
- Zheng et al. (2023). *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena.*
- Du et al. (2023). *Improving Factuality and Reasoning in Language Models through Multiagent Debate.*
- Qian et al. (2019). *A Benchmark Dataset for Learning to Intervene in Online Hate Speech.*
