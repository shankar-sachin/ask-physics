<p align="center">
  <img src="docs/images/banner.png" alt="Ask Physics: physics answers you can check" width="100%">
</p>

<p align="center">
  <a href="https://github.com/shankar-sachin/ask-physics/actions/workflows/ci.yml"><img src="https://github.com/shankar-sachin/ask-physics/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License: MIT"></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/version-0.3.0-orange.svg" alt="Version"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
  <a href="https://mypy-lang.org/"><img src="https://www.mypy-lang.org/static/mypy_badge.svg" alt="Checked with mypy"></a>
  <a href="docs/ROADMAP.md"><img src="https://img.shields.io/badge/status-pre--alpha-red.svg" alt="Status: pre-alpha"></a>
</p>

<p align="center">🔗 <a href="https://askphysics.vercel.app"><b>askphysics.vercel.app</b></a></p>

<p align="center"><b><em>100% free, forever. That's why it's the best way to go.</em></b></p>

<p align="center">
  <a href="https://askphysics.vercel.app"><img src="docs/images/demo.webp" alt="Demo: askphysics answers how fast a rock dropped from 45 m lands, shows the six pipeline stages, solves v² = v₀² + 2ad with units checked to 29.7 m/s, then refuses &quot;How much does the color blue weigh?&quot; with the reason and a question it can answer instead" width="820"></a>
</p>

<p align="center"><sub>40 seconds of the demo. The full two-minute video is on <a href="https://askphysics.vercel.app">askphysics.vercel.app</a>.</sub></p>

Ask any physics question, from a textbook problem to "how many rubber ducks
would it take to stop a freight train?", and get an answer you can check: the
equations it used (with ids and sources), every assumption spelled out, units
verified end to end, and an honest confidence score. Both halves are built here, run on your
machine, and call no external APIs:

- **The Fermi models**, our own language models trained from scratch:
  `fermi-tellus-1` (~3M params), `fermi-solem-1` (~30M), and
  `fermi-celeste-1` (~120M). They read the question, pick the right
  equations, copy the values, and write the explanation. They never do math.
- **Noether**, our math engine (named for Emmy Noether), built on SymPy and Pint, which solves the
  equations and checks every unit.

## Meet the Fermi models

<table>
  <tr>
    <td width="50%"><img src="docs/images/fermi-luna-1.jpg" alt="fermi-luna-1: a crescent Moon with physics equations"></td>
    <td width="50%"><img src="docs/images/fermi-tellus-1.jpg" alt="fermi-tellus-1: the Earth at night and day, with physics equations"></td>
  </tr>
  <tr>
    <td align="center"><b>fermi-luna-1</b> · ~0.14M params<br>runs the test suite, never ships</td>
    <td align="center"><b>fermi-tellus-1</b> · ~3.2M params<br>reads every question</td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/images/fermi-solem-1.jpg" alt="fermi-solem-1: the Sun, with physics equations"></td>
    <td width="50%"><img src="docs/images/fermi-celeste-1.jpg" alt="fermi-celeste-1: a black hole quasar with its accretion disk and jets"></td>
  </tr>
  <tr>
    <td align="center"><b>fermi-solem-1</b> · ~29.9M params<br>plans the solution, explains the answer</td>
    <td align="center"><b>fermi-celeste-1</b> · ~119.6M params<br>the last resort when solem gets stuck</td>
  </tr>
</table>

The artwork is rendered, not drawn: `make brand` runs
[`scripts/brand.py`](scripts/brand.py), which ray-traces the black hole
through Schwarzschild geodesics and lights the Moon, Earth, and Sun with
numpy. Earth imagery: NASA Blue Marble Next Generation and NOAA ETOPO1
(public domain). Moon map: [Solar System Scope](https://www.solarsystemscope.com/textures/),
from NASA LRO data ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
More in [`docs/MODELS.md`](docs/MODELS.md).

## Screenshots

<p align="center">
  <img src="docs/images/ask-answered.png" alt="askphysics ask: a falling-object question answered with the equation, inputs, assumptions, and confidence" width="820">
</p>

<p align="center">
  <img src="docs/images/ask-refused.png" alt="A nonsense question refused, with a reason and an answerable alternative" width="820">
  <img src="docs/images/ask-partial.png" alt="An absurd Fermi question that the v0.2 fake model can't plan yet, reported honestly" width="820">
</p>

Every screenshot is real CLI output, regenerated with `make screenshots`.

## Install

**macOS and Linux**

```bash
curl -fsSL https://askphysics.vercel.app/install.sh | bash
```

**Windows** (PowerShell)

```powershell
irm https://askphysics.vercel.app/install.ps1 | iex
```

**WinGet** (Windows)

```powershell
winget install shankars.askphysics
```

This becomes available once the package is accepted into the Windows Package Manager
community repository (`microsoft/winget-pkgs`); until then use the PowerShell line above, or
download
[`AskPhysicsSetup.exe`](https://github.com/shankar-sachin/ask-physics/releases/latest/download/AskPhysicsSetup.exe)
from the latest release (each release also has a versioned `AskPhysicsSetup-X.Y.Z.exe` and a
`.sha256`). WinGet matches ids case-insensitively, so `winget install ShankarS.AskPhysics` works too. The installer needs
no administrator rights and runs the same steps as the PowerShell script, pinned to that release.

**Homebrew** (macOS and Linux)

```bash
brew install shankar-sachin/tap/askphysics
```

**pip** (Python 3.11+, from v0.4.0)

```bash
pip install askphysics
```

The scripts install `askphysics` into its own isolated environment with
[uv](https://docs.astral.sh/uv/), installing uv first if needed; they never
touch your system Python. Every channel downloads the Fermi models (about 66 MB, once) when it
installs; if that can't happen, the first question downloads them. Pin a version with `ASKPHYSICS_REF=v0.3.0`.
All the ways to install, with copy buttons: [askphysics.vercel.app/installers](https://askphysics.vercel.app/installers)
(and [/more-installers](https://askphysics.vercel.app/more-installers) for developers: every version,
pinning, source installs).
Uninstall with `uv tool uninstall askphysics` (or `brew uninstall askphysics`, or
`winget uninstall shankars.askphysics`).
The installer URLs serve the scripts in this repo's `main` branch
([`install.sh`](install.sh), [`install.ps1`](install.ps1)); read them first if you like.
No API keys, no accounts: everything runs on your machine.

## How it works

```
                 "How fast does a falling object hit the ground if dropped from 20 m?"
                                              |
                                              v
  +-----------+   +-----------+   +--------+   +-----------+   +--------------+   +---------+
  | 1 classify|-->| 2 retrieve|-->| 3 plan |-->| 4 compute |-->| 5 sanity     |-->| 6 explain|
  |  (tellus) |   | equation  |   |(solem:|   | symbolic  |   |   check      |   |(solem:  |
  | standard/ |   | database  |   | ids +  |   | algebra   |   | units, order |   |  prose   |
  | fermi/    |   | search    |   | values |   | machine:  |   | of magnitude |   |  only)   |
  | nonsense  |   |           |   | only)  |   | SymPy+Pint|   |              |   |          |
  +-----------+   +-----------+   +--------+   +-----------+   +--------------+   +---------+
                                                                                        |
                        19.8057 m/s  [kin_v_squared]  confidence: high (0.85)  <--------+
                        assumptions: released from rest, no air resistance, standard g
```

The planner can only cite equations that retrieval actually found, and it
copies numbers and units out of the question without computing anything.
Constrained decoding makes anything else impossible, not just unlikely. If
solem can't produce a valid plan, celeste gets one shot (ADR-010). The
machine does the algebra, and Pint rejects any calculation whose units don't
add up. Confidence comes from a documented formula, never from the LLM grading
itself. Full details: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## Quickstart

This is the from-source setup for working on the project. To just use Ask Physics, install
it as above. Requires Python 3.11 or newer. No API keys, ever. Once the Fermi models' weights
are published (v0.4), the first `askphysics ask` downloads any that are missing (set
`ASKPHYSICS_AUTO_PULL=0` to stop that); until then, or without a download, the default
language model is a deterministic fake.

```bash
git clone https://github.com/shankar-sachin/ask-physics.git
cd ask-physics
python -m venv .venv && source .venv/bin/activate
make install            # pip install -e ".[dev]"

make test               # pytest with coverage
make lint typecheck     # ruff + mypy --strict

askphysics version
askphysics-dev validate-data
askphysics ask "How fast does a falling object hit the ground if it is dropped from 20 m?"
askphysics ask --json "A rock is dropped from 45 meters. How fast does it land?"
askphysics ask "How much does the color blue weigh?"     # refused, with a redirect
```

`pip install -e` also installs `askphysics-dev`, the maintainer commands (`validate-data` and
`model ...`). It runs only from a source checkout like this one; `askphysics` itself has just
`ask` and `version`.

Train a Fermi model yourself (the tiny `fermi-luna-1` takes a minute on CPU;
`fermi-solem-1` wants the GPU in an Apple Silicon Mac or similar):

```bash
askphysics-dev model build-data --examples 20000 --workers 4
askphysics-dev model train-tokenizer --vocab-size 512
askphysics-dev model train --model fermi-luna-1 --steps 1000
askphysics-dev model info
```

Once a model is trained, `askphysics ask` uses it automatically: tellus
classifies, solem plans and explains, a failed plan is retried up to 5 times,
and celeste gets one more try (ADR-010). The answer card says which model did
what. `--model fermi-tellus-1` forces one model for everything, and
`--llm fake` goes back to the fake client.

With no models installed, `ask` uses `FakeLLMClient`, which only has a canned
plan for "dropped from a height" questions, on purpose. Ask it anything else
and the pipeline tells you exactly which stage it couldn't complete, instead
of making something up.

## Project status: v0.3 released, v0.4 next

| Area | Status |
|------|--------|
| Six-stage pipeline with graceful degradation | Works |
| Noether: single-equation solve with units (SymPy + Pint) | Works |
| Dimensional consistency and order-of-magnitude sanity checks | Works |
| Keyword retrieval over the equation database | Works |
| Seed data with full validation: 1072 equations, 20 worked examples (each re-solved by a test), 16 constants, 8 Fermi assumptions | Works |
| CLI for users: `ask`, `version` | Works |
| Maintainer CLI, `askphysics-dev`: `validate-data`, `model build-data / train-tokenizer / train / info` | Works |
| Confidence scoring (crude, documented formula) | Works |
| Eval set (8 questions) with a validating loader | Works |
| Fermi models: tokenizer, transformer, constrained decoding, data factory, training | Works |
| Fermi models answering in the CLI (router: tellus, solem, celeste) | Works with locally trained weights |
| Checksum-pinned model downloads: installers, Homebrew, and the first question fetch the models | Works; weights publish with v0.4 |
| Multi-equation chaining, Celsius and Fahrenheit | Works |
| Eval scoring and runner | Stub until v0.5 |
| Vector and hybrid retrieval | Stub until v0.6 |
| Fermi range propagation | Stub until v0.7 |
| Limit-case checks | Stub until v0.8 |

Every stub raises `NotImplementedError` with a TODO describing the intended
implementation.

## Roadmap

v0.2 Fermi model foundations, v0.3 Fermi models wired in, v0.4 solem,
shipped weights, solver expansion, and the docs, v0.5 eval harness, v0.6 retrieval and data expansion, v0.7
Fermi engine, v0.8 self-verification, v0.9 hardening, v1.0 release. After
v1.0 comes the hosted API. The CLI is the main interface, and
[askphysics.vercel.app](https://askphysics.vercel.app) runs the same package in your browser (ADR-013). Details, deliverables, and exit criteria are in
[`docs/ROADMAP.md`](docs/ROADMAP.md); the near-term backlog is
[`TODO.md`](TODO.md).

## Documentation

- [Ask Physics Docs](https://askphysics.vercel.app/docs/): guides, FAQ, and a page for every equation
- [`PLAN.md`](PLAN.md): vision, pipeline, Fermi and refusal policies, confidence model
- [`docs/MODELS.md`](docs/MODELS.md): the Fermi model family, its architecture, data, training, and routing
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): modules, interfaces, one question traced through every stage
- [`docs/DATA_SCHEMA.md`](docs/DATA_SCHEMA.md) and [`docs/DATA_SOURCING.md`](docs/DATA_SOURCING.md): what data looks like and where it comes from
- [`docs/EVALS.md`](docs/EVALS.md): how answers are graded
- [`docs/DECISIONS.md`](docs/DECISIONS.md), [`docs/RISKS.md`](docs/RISKS.md), [`docs/OPEN_QUESTIONS.md`](docs/OPEN_QUESTIONS.md)
- [`docs/RELEASING.md`](docs/RELEASING.md): how a release is tagged (the tag creates the GitHub Release) and the Homebrew tap and WinGet package updated
- [`docs/TRAINING.md`](docs/TRAINING.md): the runbook for training the Fermi models

## Contributing

Read [`CONTRIBUTING.md`](CONTRIBUTING.md) first. The short version: the LLM
never does arithmetic, every number has units, every equation has a source
and a license, and data never enters the database without passing
`askphysics-dev validate-data`. Security reports go through
[`SECURITY.md`](SECURITY.md). Participation is covered by the
[`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md).

Not ready to send a pull request? Ask it something absurd and
[open an issue](https://github.com/shankar-sachin/ask-physics/issues/new) with what it got wrong,
or star the repository so more people find it.

## Limitations

Being straight about what this is right now:

- **It answers almost nothing yet.** With the fake LLM, only "dropped from a
  height" questions get a number. That is the point of a skeleton.
- **The equation database is tiny.** Twelve equations cover a slice of intro
  mechanics, E&M, and thermodynamics. Anything else hits a retrieval miss.
- **Keyword retrieval is brittle.** Phrasing that shares no words with an
  equation's tags won't find it. Vector search arrives in v0.6.
- **Short chains only.** Two-step problems work when the models recognize
  them; longer chains are rarer in the training data.
- **The Fermi models will be small.** Trained from scratch at 3M to 120M
  parameters, they'll understand phrasings close to their training data and
  stumble on weird ones. When they stumble, the answer degrades. It never
  makes shit up.
- **Scalars only.** No vectors and no numerical-only solutions yet
  (see [`docs/OPEN_QUESTIONS.md`](docs/OPEN_QUESTIONS.md)).
- **The confidence weights are invented.** They get fit to eval data in v0.8.
- **Not for research-level physics**, now or at v1.0.

## License

[MIT](LICENSE). Third-party software, fonts, and imagery keep their own
licenses: see [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md). Data entries carry their own `source` and `license` fields;
see [`docs/DATA_SOURCING.md`](docs/DATA_SOURCING.md).
