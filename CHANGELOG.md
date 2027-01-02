# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Noether knows 1072 equations, up from 111, across the same 11 domains: projectiles, statics and
  materials, orbits, pipes and wings, heat transfer and heat engines, sound and light, circuits,
  relativity, quantum and nuclear physics, and astronomy. Each has units, assumptions, and a
  source. There are five more constants: vacuum permittivity, and the Avogadro, Faraday, Wien, and
  Rydberg constants. The data factory writes practice questions only for the equations whose
  variable names have synonyms (163 of them so far).
- Retrieval orders equal matches by how much of the equation's name the question covers, then by
  how trusted the entry is, and reads a plain "100 m" as a distance. It still finds every equation
  needed for 49 of the 49 real OpenStax questions.
- Starting up no longer re-checks the units of every packaged equation; `askphysics-dev
  validate-data` and the tests do.
- The website is redesigned: every page (home, docs, install pages, 404) now looks like an
  engineering pad, always in light colours whatever the system setting. The question box is the first thing on the
  home page, with a real answer already worked out below it and the ball falling beside it, to scale
  and in real time, from whatever height was asked. The home page also shows what a refusal looks
  like, one question traced through the six stages, equations from every domain, and the Fermi models
  drawn to scale by parameter count. The demo video no longer autoplays, and Python loads only when
  someone goes to ask. The copy now says what isn't out yet: the model weights and the Windows installer
  come with v0.4.

### Added

- Two install pages on the website: `/installers` (every way to install, each with a copy button:
  curl, irm, Homebrew, WinGet, pip, the Windows installer, the raw scripts) and `/more-installers` (for
  developers: the `sh` and `wget` variants, pinning with `ASKPHYSICS_REF`, source installs,
  uninstalling, verifying a download, and a table of every release with its installers, fetched
  from the GitHub API in the browser).
- celeste asks before it downloads (ADR-022). It used to download by itself the first time a
  question reached its escalation try; now, when it is published but not installed, `askphysics
  ask` on a terminal asks `This question needs celeste-1 (about 240.1 MB, a one-time download)
  to try harder. Download it?` with `y`, `n`, `a` (always), and `never`. Yes downloads it with
  the usual verified pull and progress display and continues with it; no skips it, as if it
  weren't available, for the rest of that run. `a` and `never` are saved in `preferences.json` in
  the models folder (delete the file to reset), and `ASKPHYSICS_CELESTE_DOWNLOAD=ask|always|never`
  overrides it. With `--json`, no terminal, or on the website nothing is asked and celeste is
  skipped unless it is installed or the choice is `always`. tellus and solem still download by
  themselves. The pipeline takes the prompt as an optional callback and does no terminal I/O.
- Homebrew installs download the models. The formula wraps `askphysics` so the models live in
  Homebrew's `var/askphysics/models` (a place a formula can write; `ASKPHYSICS_MODEL_DIR` already chose
  the folder, and a value the user sets still wins) and runs a new hidden `askphysics
  install-models` in `post_install`, so the first brew-installed question needs no download.
  `install-models` is the checksum-verified download `ask` does on a first question, done at
  install time for tellus and solem; the curl and irm installers call it too, and when a
  download fails they say the models will download on the first question. It is not in `--help`
  and not for users to run (ADR-022; the Ruby snippet is in `docs/RELEASING.md`, not yet tested
  against Homebrew).
- `askphysics ask` downloads the published tellus and solem on the first question when they
  aren't installed (issue #66), so a pip or brew install, a skipped installer step, or models
  published later need no extra step. It is the same checksum-verified pull with the same
  display, after a one-line heads-up, and `ASKPHYSICS_AUTO_PULL=0` turns it off along with
  celeste's. With `--json` or no terminal the display goes to stderr, a failed download degrades
  the answer and retries on the next `ask`, a locally trained model is never replaced, and
  nothing touches the network while no weights are published.

- A numpy inference path for the Fermi models (ADR-021, issue #66; not yet used by the website).
  `lm/numpy_model.py` runs the same network from the same `model.safetensors` (bf16 or fp32) with
  a KV cache and imports no torch and no `safetensors` package, so it can run in the browser under
  Pyodide. The constrained decoder now sits on a small `Engine` seam (`lm/engine.py`) and produces
  the same text over torch or numpy; the rules are written once, and decoding is unchanged.
  Logits match torch to about 1e-5. The website's weights will be mirrored on a public Hugging
  Face Hub repository, because GitHub release assets send no CORS headers; the release assets
  stay the checksummed source for the CLI (ADR-021; the site wiring is phase 2).
- Plain questions with no numbers, and their look-alikes, are now trained and checked (issue
  #92; tellus needs retraining to learn them). The data gains one equation
  (`sound_speed_ideal_gas`, 111 in all) and four Fermi assumptions (`car_mass`,
  `air_temperature_room`, `air_adiabatic_index`, `air_molar_mass`), so "How fast is sound?" and
  "How heavy is a car?" are fermi estimates the tables answer, each trained next to an
  out-of-scope twin with the same frame ("How fast is sadness?"). The estimate share of
  classify examples rises from 6% to 10%. `askphysics model eval` also classifies the plain
  questions in `evals/real_phrasing.jsonl` (including "what is the speed of sound") and reports
  how many are answered and how many look-alikes are refused; `build-data` keeps them out of the
  training data.
- A 404 page for the website and the docs (`web/404.html`, served by Vercel for any missing path).
  It has a physics joke headline, links home, to the docs and to the ask box, and a small original
  mascot, Pip, drawn in inline SVG and animated in CSS: a dance on a 2.4 s loop with an electron
  orbiting it. It holds still under `prefers-reduced-motion`, has no JavaScript, fits a phone
  without sideways scroll, and follows light and dark system settings.
- A fluid, continuous display for every shell script (`docs/SCRIPTS.md`, ADR-020). Each script
  opens with a header and closes with a summary (total time, what to run next); each step is a
  spinner that settles into a tick and the time it took, with a long command's output folded into
  three dimmed lines, the full log saved, and a failure showing the command, the end of its
  output, and the log path. `check.sh` is one live line per gate (ruff, format, mypy,
  shellcheck, validate-data, pytest with live counts), carries on past a failed gate, and
  names what failed. `eval.sh` (and `askphysics model eval`) draws a bar with an ETA from the
  first example, a clock time to finish, the valid-plan rate and confidently-wrong count as they
  settle, a bar and ETA of its own for the `--rescue-with` pass, and a results panel.
  `setup.sh`, `update.sh`, `install.sh` and `install.ps1` show a step list and end on a panel of
  commands to try; `install.sh` and `lib.sh` fall back to a pure-sh renderer before anything is
  installed. `models.sh` and `release_weights.sh` list every file with its size and sha256
  verdict, backups copy under a bar with speed and ETA and are verified against their source, and
  `askphysics model pull` shows the same bars and verdicts. `corpus.sh` and `build_site.sh` show
  their stages with counts. Without a terminal, or with `NO_COLOR`, everything prints plain
  lines with no escape codes; `DRY_RUN=1` output is unchanged.
- A demo video on the website, under the hero (1:59, with an original soundtrack): a question
  typed into the CLI, the six stages, Noether's working with units, the answer card, a refused
  question, a training run, the website answering in the browser, the equation database, the
  four Fermi models, and how to install it, free in the browser or the terminal. It plays muted
  on a loop with controls to unmute, and holds on its poster for visitors who prefer reduced
  motion.
- A livelier training view for `model train` and `scripts/train.sh`. The bar advances every
  optimizer step and the ETA works (from recent steps per second, with a clock time to finish,
  and correct after `--resume`). A live panel under the bar shows the phase (prose warm-up, then
  tasks + prose), a loss sparkline, learning rate, tokens per second, backend and device, and
  memory; a summary panel closes the run with final and best losses, total time, average speed,
  and the weights directory. `train.sh` shows each phase with a spinner, a tick, and the time it
  took. Without a terminal, or with `NO_COLOR`, the output is plain lines. `metrics.jsonl` and
  the training math are unchanged.
- `model train --checkpoint-blocks` (and `scripts/train.sh --checkpoint-blocks`) works on
  the torch backend too. Each block's activations are recomputed in the backward pass instead of
  stored, for a model whose activations don't fit on the GPU; evaluation never recomputes.
- Training on Apple Silicon uses MLX (ADR-019). On an arm64 Mac, `askphysics model train`
  runs on MLX by default (`--backend auto`): it stays inside a memory limit (70% of RAM by
  default, `--mlx-memory-gb`) where torch's MPS backend grew past 40 GB and swapped. The
  options are `--backend torch|mlx`, `--mlx-cache-gb`, and `--checkpoint-blocks` (recompute each
  block's activations in the backward pass, for models whose activations don't fit). Weights,
  metrics, and checkpoints are the same format either way, so a model trained on MLX loads
  unchanged; a run resumes only on the backend that started it. `askphysics model backend`
  prints the choice, and `scripts/train.sh` takes `--backend` and `--checkpoint-blocks`. The
  `mlx` extra is Mac-only; Linux and Windows keep torch.
- `askphysics model train --grad-accum N` (and `scripts/train.sh --grad-accum N`)
  runs N micro-batches per optimizer step, so celeste can train at an effective
  batch of 32 when 32 at once doesn't fit in memory.
- `askphysics model eval --rescue-with MODEL` (and `scripts/eval.sh
  --rescue-with`) lets a bigger model re-plan the questions the first one
  misses, as `ask`'s escalation does, and reports the rescue rate against the
  v0.4 target of a third. `docs/TRAINING.md` walks through training celeste
  and deciding whether it ships.
- 16 more worked examples (20 in all) across mechanics, circuits, heat,
  waves, optics, fluids, and modern physics, including a two-step problem and
  two in Celsius. A test re-solves every example through Noether and checks it
  lands within 0.1% of the stated answer, and another keeps them from reading
  like an eval question.
- `askphysics model pull` downloads the published Fermi models (tellus and
  solem; `--all` adds celeste), checking every file's size and sha256
  against a manifest the package pins, and never leaving a half-installed
  model. The installers run it last. celeste downloads by itself the first
  time a question needs it (`ASKPHYSICS_AUTO_PULL=0` turns that off).
- `askphysics model package` (maintainers) turns a trained model into
  release assets: bf16 weights, a model card with its training curve, eval
  results, answering speed, and credit for the prose it learned from, all
  pinned in the manifest.
- Ask Physics Docs at askphysics.vercel.app/docs/: guides for using it,
  reading an answer, and asking good questions, an FAQ, the Fermi models and
  Noether explained, and a page for every equation (formula, variables and
  units, assumptions, look-alikes, source, license) generated from the
  database, with formulas typeset by KaTeX. It has a search box (press /),
  section tabs, a sidebar for each section, an "On this page" outline that
  follows you down the page, a "Copy page" button that copies its Markdown,
  callout boxes, and previous and next links, and each equation on an answer
  card links to its page. Pages live in `docs/pages/`; `scripts/build_pages.py`
  and `scripts/docs_site.py` build them with the site. Old /wiki/ links
  redirect. The header shows the Ask Physics wordmark from the banner art,
  with "Docs" beside it on the docs pages, and the site's notes about the
  stand-in model and its version are up to date.
- The nav on the site and the docs ends with a pair of rounded-square buttons: a
  gradient Install button with a download arrow, and a GitHub tile with GitHub's
  mark instead of the word "GitHub". On a phone both sit beside the logo as icons.
- The website works on a phone: the nav keeps every link (it used to hide
  all but GitHub, so the docs and the sections were unreachable), the model
  pictures sit two to a row, install commands wrap instead of being cut
  off, and links in the docs are finger-sized. The smoke test checks a
  phone-sized screen too.
- Workflow scripts for the jobs that used to be long command chains:
  `setup.sh`, `update.sh`, `check.sh` (with a merge-conflict check),
  `corpus.sh`, `train.sh` (back up, train, score old and new, compare),
  `eval.sh`, `models.sh` (backup and restore), and `release_weights.sh`, plus
  `compare_evals.py`. Each has `--help` and a `DRY_RUN=1` mode, and CI runs
  shellcheck on all of them. `make train MODEL=...` and friends call them.
- A 20-million-word prose corpus for the Fermi models (ADR-017):
  `scripts/build_corpus.py` builds it locally from 52 OpenStax textbooks
  under CC BY 4.0 (sciences, math, history, economics, social sciences,
  writing, and more), read at commits from before OpenStax relicensed them,
  and public-domain books from Project Gutenberg, explanatory non-fiction
  ahead of fiction. Every pinned commit's license
  is checked at build time, repeated paragraphs, citations, slurs, and swear words are
  removed, and each build writes its attribution and a lock file.
- Multi-equation answers: a plan can chain equations ("a 3 kg cart is pushed
  with 12 N for 4 s: how far does it go?" finds the acceleration first), and
  the answer shows each value found along the way. The training data now
  includes two-step problems.
- Celsius and Fahrenheit: "20 °C", "68 degrees Fahrenheit", and "100 degrees
  centigrade" all work, converted as a temperature or as a change in one by
  what the equation means, and a temperature asked in Celsius is answered in
  Celsius too.
- A real-question eval: 49 problems from OpenStax *Physics* (CC BY 4.0) with
  gold plans the project wrote, each checked against the book's own answer
  key. `askphysics model eval` asks them through the whole pipeline, exactly
  as `ask` would, and reports how many are classified, retrieved, and
  answered right, and where each miss stopped. The book's other 180
  calculation problems become classify examples in `model build-data`, so
  the models learn how real questions are phrased.
- Training data for real phrasings: speed changes stated "from A to B" (for `kin_v_at` and
  `impulse_momentum`), average acceleration over a velocity change, and rest cues ("starts
  at rest", "released from rest", "is dropped"). Pure arithmetic ("What is 48 times 6?", also
  with digits and as a homework line) is out of scope.
- Number-free questions the Fermi assumptions and constants tables answer are trained as
  Fermi questions, with varied phrasings: "How heavy is a freight train?", "How much energy is
  locked up in the mass of a rubber duck?", "How fast is an adult at takeoff in a standing
  jump?". Each one solves through Noether at build time. A speed of sound question needs a
  speed-of-sound entry in the tables first, so none is trained yet.
- Contrast pairs teach the out-of-scope boundary from both sides: "How fast is sadness?" and
  "How heavy is justice?" are out of scope, next to "How fast is an adult at takeoff in a
  standing jump?" and "How heavy is a freight train?", which are Fermi questions.
- A Windows installer and a WinGet package (ADR-023, reversing ADR-011's "not submitting").
  `packaging/windows/askphysics.iss` builds `AskPhysicsSetup-X.Y.Z.exe`, a per-user Inno Setup
  installer that runs `install.ps1` pinned to its own release and whose uninstaller runs
  `uv tool uninstall askphysics`; it is silent-capable and exits non-zero when the install fails.
  `packaging/winget/` holds the manifest templates for `winget install shankars.askphysics`
  (schema 1.12.0, x64) and `scripts/winget.sh` renders them. The package is submitted to
  `microsoft/winget-pkgs` by hand once per release (`docs/RELEASING.md`), so it becomes
  installable only after Microsoft accepts it.
- Pushing a tag `vX.Y.Z` now creates the GitHub Release (`.github/workflows/release.yml`): it
  builds and smoke-tests the installer on Windows, then publishes the Release with the notes from
  this changelog (`scripts/release_notes.py`), the installer, its SHA-256, an unversioned
  `AskPhysicsSetup.exe` for a stable download link, and the rendered WinGet manifests. Pull
  requests that touch the installer build and smoke-test it as well.

### Changed

- Shorter installer URLs: `curl -fsSL https://askphysics.vercel.app/install.sh | bash` and
  `irm https://askphysics.vercel.app/install.ps1 | iex`. The old `/installers/install.sh` and
  `/installers/install.ps1` paths still serve the same files. `install.sh` runs the same under
  `bash` and `sh`.
- The maintainer commands moved to a second command, `askphysics-dev`: `askphysics-dev
  validate-data` and `askphysics-dev model build-data / train-tokenizer / train / backend /
  bench / eval / pull / package / info`, with the same options as before. `askphysics` now has
  only `ask` and `version`, and none of the messages it prints tells a user to run a
  maintainer command (the stand-in hint says the models download on the next question).
  `askphysics-dev` refuses to run unless the package is imported from a source checkout, which
  `pip install -e` is, so contributors, CI, and the scripts work as before (ADR-022).
  `make`, the scripts, CI, and the docs use the new name.
- The rescue pass of `model eval --rescue-with` runs after scoring, over just the misses (it
  used to run inside the scoring loop), so it has a known length and its own progress. Results
  are the same.
- `scripts/check.sh` also runs shellcheck (when installed) and no longer stops at the first failed
  gate. `scripts/lib.sh`'s `info`, `warn` and `fail` use the project theme, and print `error:` and
  `warning:` lines without a terminal.
- `askphysics.ui` no longer imports sympy and Pint at load (0.06 s instead of 0.67 s).
- Removed the `askphysics model phase` command added with the training view; scripts call
  `python -m askphysics.shell_ui`.

### Fixed

- Noether drops a root that only solves the squared form of an equation, tries the other roots when
  one can't be evaluated, and says "no closed-form solution" where SymPy used to raise an error of
  its own.
- A question whose values only all fit an equation with an unstated efficiency or coefficient is
  now read as a two-step question when one fits.
- The CLI and website can now display `inf`, `-inf` and `nan` without crashing. The website
  uses `null` for these values in the raw answer, just like the CLI's JSON output (#117).
- A refusal no longer suggests a question the classifier would refuse too, or the question
  itself. The suggestion is checked with one extra classify call on the refusal path, and
  dropped when it fails (issue #92: two questions each redirected to the other).
- `scripts/train.sh` retrains an installed model when it is run by a relative path from another
  directory (the backup step used to look for `models.sh` after changing into the repo root) (#81).
- `make check` runs `validate-data` as well as lint, typecheck and tests, so it matches the
  commit gate in `CLAUDE.md` and `scripts/check.sh` (#73).
- An explanation is no longer cut off after 48 tokens. The Fermi model may use the whole context
  window left after its prompt, so the assumptions clause at the end survives. An explanation that
  still does not finish degrades to the template answer instead of showing a fragment (#83).
- Numbers in a question are read whole (#97). "4.00 x 10^14 Hz", "1.0*10^6", "6.30x10^5",
  and "3.56e-13 J" were split into pieces ("4" and "10") or read as the wrong number, and
  "1,530 kHz" was read as 530, so the decoder never offered the right value and the plan could
  not be written. `extract_numbers` and `stated_quantities` now read a times-ten power, an
  e-notation number, a thousands comma (never across a space, so "3, 4 and 5" stays three
  numbers), a leading minus (also set apart after "=" or "(", as in "Q = - 25 nC", but never a
  range dash, as in "10-20 m"), and a unit joined by a hyphen ("a 90.0-MHz station"). The
  mantissa is parsed from its digits as written, so "1.1 x 10^-5" is exactly `1.1e-05`; a power
  of ten never offers its base or exponent as numbers of their own. `labelled_quantities`
  reads the same spellings ("mu = 3 x 10^-3"). The gold plans of the 49 real OpenStax questions
  that the decoder can write (every known value among its options) went from 23 to 45 on the
  questions as printed, and a test pins that count; the factory's training examples are
  unchanged byte for byte.
- Free text can end a sentence on an allowed whole number and can spell scientific
  notation (#84). The number guard refused a period right after a whole number ("The answer
  is 10." with 10 allowed), and it could not write a number such as `5e-07`, which
  `format_number` produces for 0.0000005 and the explanation numbers include: the "e", the
  sign, and the exponent digits each closed a number that was not allowed. The guard now
  reads `5e-07` and `7.5e+19` as one number and checks each piece against the allowed
  spellings; a digit after a period is still checked on its own step.
- A plan can no longer fill a speed with the speed of light or zero a variable that was
  stated or asked for (#91). A table constant filled any slot with matching units, so
  `v = 299792458 m/s` showed up in "an average speed of 23.2 m/s" and "an angular velocity
  of 5 rad/s"; it now fills only its own slot (`c`, `g`, `G`...), plus `g` for a free
  acceleration when something falls, `c` for a speed when the question is about light, and
  `e` for a charge when it names an electron or proton. The assumed 0 filled momenta,
  accelerations, and times: it now fills only an initial speed with a rest cue ("from
  rest", "dropped", "released"), or an acceleration for steady motion. "From 0 to 20 m/s"
  gives a stated 0 and 20, and "from 20 m/s to 60 m/s" is `v0 = 20`, `v = 60` where the
  equation has one initial and one final value. One stated quantity is no longer written
  into two variables. These are decoder rules, so they apply to current weights without
  retraining.
- Out-of-scope redirects are answerable. Each redirect is now a standard question with its
  values stated (for example "How fast is a rock moving after falling 20 m from rest?"), and a
  test runs every redirect through the data factory's gold path: a standard label, retrieval
  of the equation, and a plan that Noether solves.
- Keyword retrieval reads quantities a question names by unit or by a word the equation tags
  don't use: "100 W", "10 N", "how long", "velocity". Real-question recall at top 5 rises from
  42 of 49 to 49 of 49 (`retrieval/aliases.py`). Equation data is unchanged.
- A standard plan can no longer write a value the question never states. When a
  variable such as a mass had no legal number (none stated, nothing to assume), the
  decoder fell back to a loose list that included the structural 1, so the model could
  write `m = 1 kg` and the answer was computed from it. That slot now fails the plan
  (`PlanValidationError`), and the router tries again or the answer degrades (#85). The
  structural 0 and 1 stay available in a plan's prose. `model eval` counts such a plan as
  a miss instead of stopping.

- The training progress bar shows its time remaining. Its speed was averaged over 30 s,
  shorter than the 45 s between log lines, so the ETA always read `-:--:--`.

- On a Mac, torch's MPS backend frees cached GPU buffers once they reach 70% of the
  GPU's working set, and stops at 50%, unless `PYTORCH_MPS_HIGH_WATERMARK_RATIO` or
  `PYTORCH_MPS_LOW_WATERMARK_RATIO` is set in your environment, which always wins. The
  defaults are set before torch is imported, so every `askphysics` command gets them.
  This stops training runs at many batch widths from filling memory until an allocation
  fails.

- `askphysics model bench` times the batch widths training really uses (64, 96, 128, ...
  up to the model's context, which is now its default `--width`, not 512) and runs an
  evaluation pass, so its memory reading covers training and evaluation.

- Torch training releases the GPU's cached buffers when an optimizer step's batch width
  differs from the previous step's and the unused cache is over a quarter of the device's
  memory, so widths that come and go don't pile up in the cache. CPU never flushes. The
  training math is unchanged: the same seed gives the same weights and metrics.

- Training no longer eats all the memory. solem's run on a 48 GB Mac grew to 58 GB,
  swapped 16 GB, and slowed from 4,800 to 250 tokens/s within 150 steps. Training data
  is now stored compactly (4 bytes a token instead of about 36), only the validation
  rows that get scored are tokenized, batches come in nine widths instead of sixteen,
  and the GPU cache is released every 100 steps. The log's tokens/s is now the current
  speed rather than the average since the start, and it records the process's peak
  memory (`mem_gb`), so a run going wrong shows within minutes.

- Training: `askphysics model bench` times a few training steps for each device and
  precision your machine has and says how long a run will take, and `train.sh` runs it
  before every training run; `model train --precision auto|bf16|fp32` picks the fastest.
  A resumed run now keeps decaying from its own learning rate: resuming with more
  `--steps` used to double the rate and undo hours of training.

- Real textbook phrasings that read wrong: "two points" was two typographic
  points, "10 m / s^2" was 10 m, "Q = - 25 nC" lost its sign, a value stated
  twice ("for 5.0 s ... during the 5.0 s") had to be used twice, and a "40
  percent" efficiency was flagged as 40. The OpenStax prose also wrote powers
  of ten as plain digits ("3.00 x 108 m/s"); it now says "3.00 x 10^8 m/s".

- `model train` refuses `--prose-steps` as large as `--steps`. Prose-only steps
  come first, so such a run reads prose all night and never trains on the
  tasks; `scripts/train.sh` defaulted to exactly that for solem and celeste
  (3000 and 3000) and now runs 5000 steps, 2000 of them prose.
- Every answer v0.3's eval caught confidently wrong is fixed by rules, for
  any model: a value labelled by a variable's name ("primary turns: 61000",
  "the speed at the end comes out to 160 mph") is locked to that variable;
  "how fast", "how far", "what height", and "how long does it take" pick the
  kind of quantity asked for; and an answer of exactly 0 that only an
  assumed 0 produced is rejected and retried instead of shown.
- A refusal's slot is filled only by the words in that slot's position of a
  matching template, so tellus can't write "a dropped ball take does not
  move", and every question a refusal suggests is trained as answerable.
- Spelled-out numbers before a unit are read as digits ("an eight kilogram
  ball" is "an 8 kilogram ball"), and the training data has arithmetic with
  digits too, so number words no longer mean "math question".
- Every confidently wrong answer in solem's 3,000-question eval is fixed.
  When a question doesn't say whether resistors are in series or parallel
  (or whether a speed is orbital or escape), the answer says so and its confidence is
  low; "in parallel" picks the parallel formula. A stated value the plan
  doesn't use ("the emissivity comes out to 0.017") is retried, and flagged
  if no plan uses it. Unlabelled pairs of values go in the order stated.
  "What speed did it start at" asks for the initial speed, and "after
  starting from rest" no longer does.
- An impossible result (a negative resistance, a 0 N braking force from an
  assumed 0) is never shown as the answer; the answer degrades and says why.
  "Stop" and "braking" questions now find the impulse equation.
- The last two confidently wrong answers in solem's 3,000-question eval:
  "how strongly do they attract?" asks for a force, not an energy, and a
  question that never mentions an emissivity no longer gets one borrowed
  from another number (and a borrowed unitless value is flagged).
- `askphysics ask ""` (and a whitespace-only question) prints a refusal that says the question
  is empty, instead of a pydantic traceback. `Pipeline.run` returns a refused answer for a
  blank question, and `Pipeline.solve` raises `EmptyQuestionError` for one (#76).
- `askphysics validate-data` now checks what `docs/DATA_SCHEMA.md` lists for worked examples:
  each example re-solves through Noether within 0.1% of its `final_answer`, and each
  `final_answer` unit has the unknown's dimension. Before, only pytest ran these, so a bad
  example passed the data gate (#78).
- A plan that takes the Boltzmann, Coulomb, or magnetic constant from the constants table now
  computes. The table calls them `k_B`, `k_e`, and `mu_0`, and the equations use `kB`, `k`, and
  `mu0`; `compute` and `sanity_check` rename the table symbol to the equation variable when the
  dimensions match, so a Coulomb constant never stands in for a spring constant. The table and
  equations are unchanged, and `validate-data` checks each alias (#74).
- The 404 page's electron now passes behind Pip on the top of its orbit instead of over him on
  both flybys.

## [0.3.0] - 2026-10-06

### Added

- Real prose for the Fermi models: about 118,000 words of OpenStax
  *Physics* (CC BY 4.0, attributed in `third_party/openstax-physics/`),
  extracted by `scripts/extract_openstax.py` (ADR-016). `model train
  --prose ... --prose-steps N --prose-share F` trains on it before and
  alongside the tasks, reporting `val_loss_prose`, and `model
  train-tokenizer --prose ...` learns its words.
- `askphysics model eval` reports what `ask` would answer: the share right
  after the router's retries, wrong but flagged, and confidently wrong
  (wrong with every check passing), which is the number that has to stay
  near zero. `--attempts` sets the retries.
- A result that can't be negative (a mass, a resistance, a frequency, an
  absolute temperature) but is fails the sanity check, caps confidence at
  low, and makes the router try another plan.
- `askphysics ask` answers with the Fermi models once any are installed
  (ADR-010). tellus classifies, solem plans and explains, a rejected plan is
  retried up to 5 times, and celeste gets one more try. Missing models are
  skipped, so tellus alone can do everything. The answer card and
  `Answer.models` say which model handled each stage, and
  `Answer.plan_attempts` counts the plans tried. `--model` forces one model,
  `--llm fake` brings back the fake client, and `ASKPHYSICS_PLAN_ATTEMPTS`,
  `ASKPHYSICS_ESCALATIONS`, and `ASKPHYSICS_DEVICE` tune the router.
- 12 more equations (98 → 110) with dimensionless quantities: kinetic and
  static friction, efficiency, Carnot efficiency, refractive index, the
  ideal transformer, magnification, the ideal gas law by molecule count,
  the Lorentz factor, emissivity, dielectric capacitors, and Faraday's law
  for a coil. Questions write these as bare numbers ("a friction
  coefficient of 0.3"), and the plan decoder now reads a number with no unit
  after it as a dimensionless quantity.
- 43 more equations (55 → 98) in thermodynamics (heat, latent heat,
  expansion, conduction, radiation, the first law, kinetic theory, heat
  engines), electromagnetism (Coulomb's law, fields, potential, electric
  power, resistivity, series and parallel resistors, capacitors, RC circuits,
  magnetic forces, the field of a wire and a solenoid, motional emf,
  inductors), optics (thin lens, lens power, magnification), and modern
  physics (photon energy and momentum, E = mc², de Broglie, photoelectric
  effect, time dilation, length contraction). Three new constants (CODATA
  2022): the Coulomb constant, the magnetic constant, and the
  Stefan-Boltzmann constant.
- The data factory samples a variable from its own typical range when the
  everyday range for its unit doesn't fit (a molecule's mass, a particle's
  charge).
- 43 new equations (12 → 55): average speed, vertical launches, centripetal
  acceleration and force, angular velocity, period and frequency, Hooke's law,
  impulse, torque, rotational dynamics and energy, moment of inertia, work,
  power, spring energy, the work-energy theorem, angular momentum, recoil,
  surface gravity, orbital and escape speed, Kepler's third law, density,
  pressure, hydrostatic pressure, buoyancy, continuity, flow rate, spring and
  pendulum periods, wave speed, string waves, intensity, and the Doppler
  effect. New domains: fluids, waves (plus optics and modern, used by the
  next batch). Every equation is checked to solve for each of its variables.
  Retrain models after this; the factory covers every new equation.
- Questions are normalized before anything reads them, so real-world
  spellings work: "2,000-kg", "3.00 × 10⁸ m/s", "m/s²", "kg·m/s", "55-kg",
  "20 meters per second", "25 °C", "2.5 µC", "220 Ω". Across the OpenStax
  *Physics* text, 12% more quantities are read, and accelerations written
  "m/s²" are no longer read as speeds.
- `askphysics model eval`: decodes held-out questions with the constrained
  decoder and reports category accuracy and the valid plan rate (plans that
  compute the right answer), with sample failures and an `eval.json` report.
- `THIRD_PARTY_LICENSES.md`: every library, font, and image source we use,
  with its license.
- A website at https://askphysics.vercel.app that runs the real `askphysics`
  package in your browser (Pyodide): ask a question, get the full answer card.
  No account, nothing runs on a server (ADR-013).
- `askphysics.web` (question in, display-ready JSON out) and
  `askphysics.pretty` (number, unit, and equation formatting shared by the CLI
  and the site).

### Changed

- The default provider is now `auto`: the Fermi models when installed, the
  fake client otherwise. `ASKPHYSICS_MODEL` now forces one model for every
  stage instead of naming the planner.
- The one-line installers now live at
  `https://askphysics.vercel.app/installers/install.sh` and `install.ps1`.
- The data factory composes questions from parts (44 frames, 12 ways to state
  a value, variable synonyms, spelled-out and converted units, openers,
  sign-offs, casual punctuation) and has 63 worded scenarios, 24 Fermi and 24
  out-of-scope templates, and more varied explanations. 20,000 examples now
  hold about 16,800 distinct question shapes, up from 3,000, so models stop
  memorizing phrasings. Rebuild the dataset and tokenizer before training.
- Every unknown is asked for about equally often: "find v0" went from 1 in
  13 kinematics questions to 1 in 4, with new scenarios for starting speeds,
  roofs, and cliffs. New look-alike questions pair "How much energy is in a
  rumor?" style category errors with real Fermi questions about batteries
  and lightning, so classification has to read the object, not the opening
  words. Rebuild the dataset.
- Training reports validation loss for each task (classify, plan, explain) as
  well as overall, on a fixed random sample of the validation split.

### Fixed

- Refusals are built from reviewed sentences. The classifier picks the
  reason, with its slot filled by words from the question, and a
  "try instead" written for that reason, so tellus can no longer answer
  "how do you find the slope of a curve?" with "a dream is an experience
  ... taste taste taste". Pure math questions have their own refusal ("Not
  a physics question; it is pure math.") in the training data.
- The plan decoder reads what a question states outright. A symbol written
  next to a value ("fs is 758 Hz", "di = 1.8 m") locks that value to it, and
  the words after "what is" or "find" pick the unknown and the equation
  ("What is its mass?" can't be answered with W = Fd). tellus had swapped
  labelled values and solved for the wrong unknown.
- No more word salad from the models. Plans pick assumptions from each
  equation's reviewed list instead of writing their own ("The mass or
  spherically symmetric bodies"), free text can't loop ("roughly roughly
  roughly..."), and a refusal's reason or suggested question is replaced
  or dropped when it is unreadable or about something else.
- `askphysics ask` no longer needs quotes around the question.
- The plan decoder no longer picks an equation that has nowhere to put a
  quantity the question states. tellus answered "a thing at 4.1 m/s carries
  620 J, what is its mass?" with KE = p²/2m and an assumed p = 0.
- A number in e-notation with no unit after it ("6.3e+20,") was split into
  6.3 and the unit "e" (Pint's elementary charge).
- Quantities with negative exponents in their unit ("5 s^-1", "230 m^-1",
  including "s⁻¹" after normalization) weren't read, and the 1 in "m^-1" was
  read as a number.
- A reciprocal result unit was written "1 / meter", whose 1 an explanation
  isn't allowed to copy; it is now "meter ** -1".
- The dimensional check set every variable to 1, so an equation like
  `f = fs*v/(v - vs)` crashed validation with a division by zero.
- More unit strings crashed Pint's parser ("K^0", "m^^2"); any string it
  can't parse is now simply not a unit. A number too large for a float
  ("1e999") no longer crashes number extraction.
- A question containing a dangling unit operator ("5 N/", "3 m*") crashed
  the unit parser instead of ignoring the fragment.
- Our docs said OpenStax *University Physics* is CC BY 4.0; it is CC BY-NC-SA
  4.0. Equation entries only cite it as a reference and copy no text, so
  nothing changes in the data. Real-phrasing data will come from OpenStax
  *Physics* (2020), which is CC BY 4.0 (ADR-016).
- Plans can no longer put a value with the wrong dimensions into a variable
  (a speed as a momentum), change the unit written after a number (570
  pounds into 570 kilograms), solve for something the question already
  gives, use one stated quantity twice, or fill a slot with 0 while a stated
  value goes unused (ADR-015). They also can no longer invent a 1 as a
  filler ("m = 1 kg"), assume 0 for something that can't be zero (g = 0),
  or solve for g when the question asks for a mass and g can come from the
  constants table.
- The data factory sometimes wrote a spelled-out unit one way in the
  question and another in the plan ("115 ohms" but `ohm`), and dropped
  examples that spelled meters as metres. Rebuild the dataset.
- Training on Apple GPUs no longer runs out of memory after a few hundred
  steps.
- Validation loss was measured on the first rows of the first shard only; it
  now uses a shuffled sample, so runs are comparable.
- A fresh training run starts a fresh `metrics.jsonl` instead of appending to
  the last run's log (`--resume` still appends).

## [0.2.0] - 2026-10-04

### Added

- Fermi model code in `src/askphysics/lm/`: configs, byte-level BPE
  tokenizer, transformer with KV cache, safetensors checkpoints, canonical
  task formats, constrained decoding, the data factory, and the training loop.
- `askphysics model build-data`, `train-tokenizer`, `train`, and `info`.
- A redesigned CLI: answer cards with one-line math, the inputs behind every
  number, a confidence meter, a "try instead" redirect for refusals, and a
  live training progress bar. `Answer` gains `inputs` and `redirect`.
- README screenshots, regenerated with `make screenshots`.
- One-line installers: `install.sh` (curl, macOS and Linux) and `install.ps1`
  (irm, Windows), tested on all three platforms in CI, plus a Homebrew tap
  (ADR-011).
- Plan for Ask Physics API keys on the future hosted API (PLAN.md, Q18).
- An Ask Physics logo, a README banner, and artwork for each Fermi model,
  rendered by `make brand`: a ray-traced black hole quasar, a cratered
  crescent Moon from LRO data, the Earth from NASA's Blue Marble, and the Sun.

### Fixed

- The solver raised a raw `ZeroDivisionError` on a zero in a division; it is
  now a `SolverError`, so answers degrade instead of crashing.
- Output piped or redirected on Windows (cp1252) crashed on symbols like ◉;
  unencodable glyphs now print as `?`.

### Changed

- The language side is now the Fermi model family, built and trained from
  scratch in this repo: `fermi-tellus-1` (~3M params), `fermi-solem-1`
  (~30M), `fermi-celeste-1` (~120M). Design in `docs/MODELS.md`; ADR-009
  and ADR-010.
- Roadmap rebuilt around the Fermi models (v0.2 foundations, v0.3 trained
  and wired in); later milestones renumbered.

### Removed

- `AnthropicClient`, the `[anthropic]` extra, and API keys. Ask Physics makes
  no external API calls.

## [0.1.0] - 2026-10-03

The skeleton release: architecture, planning documents, and stubs. No real
LLM calls or vector search yet.

### Added

- Repository foundation: README with badges, MIT license, security policy,
  contributing guide, code of conduct, pull request template.
- Planning documents: `PLAN.md`, `CLAUDE.md`, `TODO.md`, and `docs/`
  (roadmap, architecture, data schema, data sourcing, evals, prompts, risks,
  decisions, open questions, glossary).
- Project configuration: `pyproject.toml`, `Makefile`, CI workflow.
- `askphysics` package skeleton with the six-stage pipeline, pydantic models,
  error taxonomy, `FakeLLMClient`, working keyword retriever, Pint and SymPy
  wrappers, and seed JSON data.
- Typer CLI: `askphysics ask`, `askphysics version`, `askphysics validate-data`.
- Test suite (156 tests, 96% coverage) and an eval question set with a stub
  harness.
- ADR-008: the CLI is the interface through v1.0; a website follows after.
