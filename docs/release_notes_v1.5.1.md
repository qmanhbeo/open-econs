# open-econs 1.5.1

The last open-econs release: the project is now
**[verimetrics](https://pypi.org/project/verimetrics/)**. Nothing else changes.

- `import open_econs` shows a `FutureWarning` saying that the project is now
  verimetrics and how to switch: `pip install verimetrics`, then
  `import verimetrics as vm`.
- The README and the PyPI description point to verimetrics.

verimetrics 2.0 changes some defaults, such as robust standard errors. See
[migrating to 2.0](https://github.com/qmanhbeo/verimetrics/blob/main/docs/migrating_to_2.0.md)
before switching. Existing open-econs 1.x code keeps working.
