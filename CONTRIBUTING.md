# Contributing

Issues and pull requests are welcome. For a number that doesn't match the paper, use the
"Number doesn't match the paper" issue form.

## Set up

Install [mise](https://mise.jdx.dev), then:

```sh
mise trust && mise install
mise run check       # format, lint, types, import layers, tests, spelling, workflows, secrets
mise run reproduce   # every number in the paper, from data/
```

## A pull request

- Keeps `mise run check` and `mise run reproduce` green.
- Adds a test that fails without the change.
- Changes no expected value in `reproduce/expected/` unless the paper changed; say which table.
- Adds no answer, statement or passage text to `data/`. The passages behind the study are
  licensed, and model text can copy them. Text lives in `private/`, which git ignores and the
  check refuses to track.

The gate enforces the code style: ruff with every rule, and basedpyright and pyrefly in their
strictest modes. `pyproject.toml` lists the few exceptions and the paths they cover.
