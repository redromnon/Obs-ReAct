# Obs-ReAct: Environment Observing Agents with System-One Decision Models

Experimental code for the Obs-ReAct design pattern, which adds an **Observation Decision Gate (ODG)** to the standard ReAct loop. The ODG uses a System-One decision model to flag unexpected, task-relevant observations so that the primary LLM agent reconsiders its plan.

## Motivation

LLM agents often discover task-relevant information but do not act on it. In solution-injection experiments on AppWorld, agents frequently found an injected solution and still continued with their original plan. Obs-ReAct tests whether a separate, fast decision model can detect such observations and prompt the agent to revise its plan.

## Method

At each step, the environment output is parsed into named observations. For each observation, the decision model answers three questions, each scored in [0, 1]:

| Score | Question |
|-------|----------|
| `p_x` (unexpected) | Does the observation deviate from what is expected given the task and plan? |
| `p_u` (useful) | Does it help progress toward completing the task? |
| `p_r` (revision) | Does it introduce a change that warrants reassessing the plan? |

The three scores are combined with a geometric mean:

```
S = (p_x * p_u * p_r)^(1/3)
```

If the highest-scoring observation meets the threshold θ_S, the agent receives a `# PLAN REVISION` control message naming that resource. The original environment output stays in the conversation. The LLM retains responsibility for belief updating, action selection, and task completion. The decision model never executes actions or modifies the environment.

## Agents compared

| Agent | File | Description |
|-------|------|-------------|
| ReAct (baseline) | `baseline_react.py` | Minimal ReAct loop: plan + code each turn |
| ReflAct (baseline) | `baseline_reflact.py` | Adds a goal-state reflection before each code block |
| Obs-ReAct (ODG) | `de_react.py` | ReAct loop plus the ODG; flagged observations are injected as plan-revision messages |

Shared components:

- `agent_common.py`: prompt construction, the AppWorld run loop, trace logging, and evaluation.
- `solution_injection.py`: exposes the reference solution through the AppWorld APIs when the agent queries the solution app or calls `solution.solve`.
- `decision_model.py`: the `Decision` class that calls the decision-model endpoint and computes the ODG scores.
- `llm.py`: OpenAI-compatible client for the primary LLM and for observation parsing.
- `agent_logging.py`: writes per-step Markdown traces.

## Repository layout

```
.
├── de_react.py               # Obs-ReAct agent (ReAct + ODG)
├── baseline_react.py         # ReAct baseline
├── baseline_reflact.py       # ReflAct baseline
├── decision_model.py         # ODG: decision-model calls and geometric-mean scoring
├── solution_injection.py     # Solution-injection mechanism for AppWorld
├── agent_common.py           # Shared run loop, prompt parsing, logging, evaluation
├── agent_logging.py          # Markdown trace writer
├── llm.py                    # Primary-LLM client and observation parser
├── evaluate.py               # Experiment driver (runs agents over tasks and repeats)
├── my_experiments/
│   ├── calculate.py          # pass@k / discovery@k / interaction@k / identification@k
│   ├── plot_figures.py       # Regenerates Figures 1-3 from the editable data block
│   ├── results.xlsx          # Raw binary attempt results (one sheet per configuration)
│   ├── results_metrics.xlsx  # Computed metrics
│   └── research_figures/     # Generated figures
├── experiments/outputs/      # AppWorld outputs and evaluation reports per run
├── testing/                  # Decision-model smoke tests and notebooks
```

## Setup

### Requirements

No requirements file is included. The imports indicate these packages:

- Python 3.11 (inferred from the `.pyc` files in the repository)
- `appworld` (benchmark and task API; follow the AppWorld installation and data download instructions)
- `openai`, `pydantic`, `jinja2`, `python-dotenv`, `requests`, `numpy`
- For analysis and plots: `pandas`, `openpyxl`, `matplotlib`

### Environment variables

Create a `.env` file in the repository root. Do not commit it.

| Variable | Used by | Purpose |
|----------|---------|---------|
| `OPENCODE_API_KEY` | `llm.py`, `decision_model.py` | API key for the primary LLM and the decision endpoint (when the endpoint URL contains `opencode`) |
| `OPENCODE_BASE_URL` | `llm.py` | Base URL for the OpenAI-compatible primary LLM |
| `OPENCODE_MODEL` | `llm.py` | Primary LLM model name (the paper used GLM 5.3 Flash with maximum reasoning) |
| `DECISION_MODEL_ENDPOINT` | `decision_model.py`, `de_react.py` | System-One decision-model endpoint. The URL selects the model: `opencode` maps to `jev-1.13`, `openrouter` maps to `perplexity/pplx-decider-v1.3:free`, and any other URL is treated as `local-model` |
| `OPENROUTER_API_KEY` | `decision_model.py` | API key when the endpoint is OpenRouter |

## Running experiments

Experiments run on the AppWorld `dev` split.

Run the Obs-ReAct agent over the tasks and repeats configured in `evaluate.py`:

```bash
python evaluate.py
```

`evaluate.py` runs `de_react.run(task, i)` for `i` in `0..9`. To run a baseline, comment out the `de_react` line and uncomment `baseline_react.run` or `baseline_reflact.run`.

Each run writes a Markdown trace to `logs/<agent>/<model>/<task_id>/` and saves AppWorld outputs under `experiments/outputs/`.

### Computing metrics

The workbook must have one sheet per configuration. Each sheet has the columns `Task`, `Type`, and `Test 0 ... Test n-1`, with binary (0/1) values. `Type` is one of `pass`, `discovery`, `interaction`, or `identify`.

```bash
cd my_experiments
python calculate.py --input results.xlsx                # writes results_metrics.xlsx
python calculate.py --input results.xlsx --max-k 5
```

The script reports:

- `pass@k`, `discovery@k`, `interaction@k`, `identify@k`
- `P(Interaction | Identify)@k`, computed as `P(Inter@k AND Identify@k) / P(Identify@k)`

All metrics use the unbiased estimator from Chen et al. (2021):

```
metric@k = E_tasks[ 1 - C(n - c, k) / C(n, k) ]
```

where `n` is the number of attempts per task and `c` is the number of successful attempts.

### Regenerating figures

```bash
cd my_experiments
python plot_figures.py
```

Figure data is hard-coded in the `EDITABLE DATA` block of `plot_figures.py`. Figure 3 intermediate points are approximate readings from the paper; replace them with exact values if you have them.

## Results (from the manuscript)

Six AppWorld development tasks, 10 runs per task (60 runs per configuration). The primary LLM is GLM 5.3 Flash (maximum reasoning).

Baselines and Obs-ReAct with pplx-decider-v1.3:

| Agent | Pass@1 | Discovery@1 | Interaction@1 | Interaction@10 |
|-------|--------|-------------|---------------|----------------|
| ReAct | 86.7 | 100.0 | 1.7 | 16.7 |
| ReflAct | 80.0 | 98.3 | 3.3 | 33.3 |
| Obs-ReAct (pplx-decider-v1.3) | 98.3 | 100.0 | 53.3 | 100.0 |

Decision-model comparison inside Obs-ReAct (k = 1):

| Decision model | Discovery@1 | Identification@1 | Interaction@1 | P(Interaction given Identification)@1 |
|----------------|-------------|------------------|---------------|---------------------------------------|
| pplx-decider-v1.3 (27B) | 100.0 | 83.3 | 53.3 | 63.3 |
| elephant-1 (9B) | 98.3 | 43.3 | 26.7 | 70.6 |
| jev-1.13 | 100.0 | 11.7 | 5.0 | 22.2 |

Main takeaways:

- Discovery is near 100% for every agent, so the bottleneck is acting on what is discovered.
- The ODG raised interaction@1 from 1.7% (ReAct) to 53.3% (Obs-ReAct with pplx-decider-v1.3).
- Identification does not guarantee interaction. The LLM sometimes ignores a flagged observation.

## Citation

If you use this code, please cite the Obs-ReAct manuscript above, and the following works it builds on:

- Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models*, ICLR 2023.
- Trivedi et al., *AppWorld: A Controllable World of Apps and People for Benchmarking Interactive Coding Agents*, ACL 2024.
- Engländer et al., *Agents Explore but Agents Ignore: LLMs Lack Environmental Curiosity*, 2026.
- Kim et al., *ReflAct: World-Grounded Decision Making in LLM Agents via Goal-State Reflection*, EMNLP 2025.
- Chen et al., *Evaluating Large Language Models Trained on Code*, arXiv:2107.03374, 2021.
