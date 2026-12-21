# Agent tools

Agents take a task in words, decide what to do, use tools, and report. SurgKit
integrates two, and gives both the means to drive SurgKit itself.

- [What is supported](#what-is-supported)
- [The interface](#the-interface)
- [pi](#pi)
  - [The SurgKit skill](#the-surgkit-skill)
- [Biomni](#biomni)
- [Safety](#safety)
- [What an agent's answer is worth](#what-an-agents-answer-is-worth)

## What is supported

| Agent | What it is | How SurgKit runs it | SurgKit support |
|---|---|---|---|
| [pi](https://pi.dev) | open-source terminal agent harness: a language model with read / write / edit / shell tools, extensible with skills | one `pi --mode json` process per task; event stream parsed into answer and log | **verified** against the real `pi` program (v1.10.0) with a scripted model; not yet run with a real language model |
| [Biomni](https://biomni.stanford.edu/) | Stanford's general-purpose biomedical research agent with a large biomedical tool set | in-process `A1` agent, in its own environment | adapter written from source (v0.0.8), tested against a stand-in |

Both need a language-model provider and your credentials for it. SurgKit
neither stores nor forwards credentials: you configure the agent the way its
own documentation describes.

## The interface

```python
agent = surgkit.load("pi")                        # or "biomni"
result = agent.run("Which SurRoL tasks does the scripted expert fail on under an action delay of 2 steps?")

result.answer        # the final answer
result.log           # one line per step: each tool call and what it returned
result.extras        # model, token usage and cost, number of tool calls, ...
```

```bash
surgkit agent pi "List the Open-H sub-datasets recorded with a Versius robot and their total hours."
surgkit agent pi "..." --load-kwargs '{"model": "sonnet", "tools": ["read", "bash"]}' --json
```

## pi

[github.com/earendil-works/pi](https://github.com/earendil-works/pi) · adapter written against pi 1.10.0.

pi is a small, general agent loop, not a medical system. It is useful here
for one reason: it can run commands, so with SurgKit's skill it can run
SurgKit: list tasks, start benchmarks, inspect Open-H, call the vision
models, read the result files, and write up what it found.

```bash
npm install -g --ignore-scripts @earendil-works/pi-coding-agent    # Node.js 22.19 or newer
pi auth login <provider>            # or set the provider's API-key variable; see pi's docs
pi --version
```

SurgKit finds `pi` on the `PATH`, or where `$SURGKIT_PI_BIN` points.

```python
agent = surgkit.load(
    "pi",
    model="sonnet",                   # pi's --model; default: whatever pi is configured with
    thinking="high",                  # pi's --thinking
    tools=["read", "bash", "grep"],   # allow-list; default: pi's own (read, bash, edit, write)
    cwd="~/experiments/run-01",       # the agent works, reads and writes here
    timeout=1800,                     # seconds per task
)
result = agent.run("Evaluate the oracle and random policies on toy/PickLift-v0, 50 episodes each, "
                   "and tell me whether the difference is significant.",
                   files=["notes.md"],              # text files or images to attach
                   on_event=print)                  # every event of pi's stream, live
```

What the adapter does:

- runs `pi --mode json --no-session ... -- <task>` and reads the JSONL event
  stream until pi exits;
- returns the last assistant message as the answer, and a log with one line
  per tool call and one per result (`bash: {"command": ...}` / `  -> ...`);
- reports in `extras` the model and provider, token usage and cost as pi
  states them, the numbers of tool calls and failed tool calls, turns, wall
  time and exit status;
- **loads only what you pass.** By default pi's own discovery of extensions,
  skills, prompt templates and context files is switched off, so a run does
  not depend on what happens to be configured on the machine. `discover=True`
  restores pi's behaviour;
- turns failures into errors that say why: pi missing, no credentials
  (pi's own message is passed on), the model call failing, the time limit.

Other options: `provider`, `skills`, `system_prompt` (appended to pi's),
`agent_dir` (pi's config directory), `env`, `extra_args`.

### The SurgKit skill

SurgKit ships an [Agent Skill](https://agentskills.io/specification),
[`src/surgkit/skills/surgkit/SKILL.md`](../src/surgkit/skills/surgkit/SKILL.md),
and passes it to pi by default. A skill is a page of instructions the agent
reads when a task calls for it. This one tells the agent:

- to run `surgkit doctor` first and work with what is installed, rather than
  trying to install simulators or download weights on its own;
- the commands for simulators, benchmarks, datasets, Open-H, open-loop
  evaluation and the vision models;
- the reporting rules: numbers come with their sample size and interval,
  `mean-action` goes next to every open-loop result, open-loop error is not
  task success, a model's text about a medical image is not a diagnosis;
- not to download models or accept licences on your behalf.

The skill follows the open Agent Skills format, so other agents that support
it can use the same directory. A test checks that every command the skill
teaches exists.

To give pi more, add your own skills next to it:
`surgkit.load("pi", skills=["surgkit", "~/skills/my-lab-protocols"])`.

## Biomni

[biomni.stanford.edu](https://biomni.stanford.edu/) · adapter written against `7748868` (v0.0.8).

Biomni is a biomedical research agent: it plans, writes and executes code,
and has a large set of biomedical tools and databases. In SurgKit it can also
be given SurgKit's functions as tools.

```bash
python3.11 -m venv ~/envs/biomni && ~/envs/biomni/bin/pip install biomni
# and an API key for its language model: ANTHROPIC_API_KEY, OPENAI_API_KEY, ...
```

```python
agent = surgkit.load("biomni", tools="surgkit")       # llm=..., source=... choose the model
result = agent.run("Which SurRoL tasks does the scripted expert fail on under action delay?")
```

- `tools="surgkit"` registers two functions with the agent: list the task
  catalogue, and run an evaluation. Any Python function with a docstring and
  type hints can be added with `agent.add_tool(fn)`.
- By default the adapter skips Biomni's ~11 GB data-lake download
  (`download_data_lake=False`), which robotics tasks do not need; the tools
  that depend on it are then unavailable.
- Biomni's bundled datasets have mixed licences, some non-commercial; see its
  `commercial_mode`.

Status: tested against a stand-in for Biomni's `A1` class; not run against a
real installation.

### pi or Biomni?

| | pi | Biomni |
|---|---|---|
| Built for | general command-line work | biomedical research questions |
| Brings | four tools and your skills | a large biomedical tool and data collection |
| Reaches SurgKit through | the `surgkit` command (via the bundled skill) | two registered Python functions |
| Runs as | a separate program (Node.js) | Python code in its own environment |

For running and summarising SurgKit experiments, pi with the skill is the
lighter choice. For questions that need biomedical databases or literature,
Biomni is the one that has them.

## Safety

**Both agents execute what a language model writes, with the permissions of
the process they run in. Neither asks first, and neither is sandboxed.**

- Run them in a container or a throwaway virtual machine, or at least in a
  working directory (`cwd`) that holds nothing you would mind losing. pi's
  documentation has a page on containers.
- Do not run them on a machine that holds credentials, patient data, or
  anything else that must not leave it. What the agent reads goes to the
  model provider.
- Restrict the tools when the task allows:
  `surgkit.load("pi", tools=["read", "grep", "find", "ls"])` is a read-only agent.
- For Biomni, prefer reaching it by address
  (`[frameworks.biomni] address = "sandbox:7000"`, with `surgkit serve`
  running in the container) over loading it into your own process.
- Skills are instructions the agent will follow. Read a skill before you
  pass it.

## What an agent's answer is worth

An agent's report is a draft by a language model that had access to tools.
The tool calls in `result.log` are real; the summary on top of them may not
be faithful to them.

- Check the numbers in the answer against the files the commands wrote
  (`results.jsonl`, `summary.csv`), not against the agent's prose.
- Keep the log with the result. It is the only record of what was run.
- For a study, treat agents as a **subject** (how well does an agent operate
  a surgical-robotics toolkit?) or as a convenience, never as the source of
  a reported number.
