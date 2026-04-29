# jd-coach

CLI-first job description analyzer powered by LangGraph + Pydantic. Match scores, stack alignment, talking points.

[![Status](https://img.shields.io/badge/status-alpha-orange)](#)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-green)](#)

## What it does

`jd-coach` ingests a job description (file, URL, or stdin), runs it through a multi-step LLM pipeline, and produces an actionable report tuned to your own profile:

- **Match score** — how well the role fits your stack and preferences
- **Stack alignment** — which required skills you have, which you do not
- **Comp / location / remote signal** — quick check against your filters
- **Talking points** — specific framings to use in your application or interview prep

It is the tool I want every time I read a job posting.

## Status

Early alpha (v0.0.1). The skeleton is in place; the LLM pipeline is being wired up. Not yet useful for analysis.

## Quick start

```bash
git clone https://github.com/tl212/jd-coach.git
cd jd-coach
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
jd-coach --help
```

## Roadmap (v0.1)

- [ ] LangGraph pipeline: routing -> extracting -> scoring
- [ ] Profile loaded from `~/.config/jd-coach/profile.yml`
- [ ] Pretty CLI output via rich
- [ ] JSON output flag (`--json`)
- [ ] Tests covering the pipeline (mocked LLM)
- [ ] Provider-agnostic `LLMClient` interface (OpenAI / Anthropic stubs)

## Architecture

```
src/jd_coach/
├── cli/        ← Typer-based CLI commands
└── core/       ← interface-agnostic engine
    ├── pipeline/   ← LangGraph subgraphs (routing, extracting, scoring)
    ├── llm/        ← provider-agnostic LLM client interface
    ├── profile/    ← user profile loader
    └── models/     ← Pydantic schemas
```

The core engine is interface-agnostic. The CLI is one consumer; a future FastAPI server (`jd-coach serve`) would be another.

## License

MIT — see [LICENSE](LICENSE).
