---
name: Reproduction result
about: Add a finished training run to the reproduction table
title: "[Reproduction] <algorithm> / <benchmark> / <task>, seed <n>"
labels: benchmark
assignees: ""
---

<!--
Thank you for running this. A pull request that adds the JSON file is the
quickest way in; this issue works too if you'd rather not open one.

1. Train on the paper's protocol. `simulusion reproductions --algorithm <name>`
   lists the tasks that have a paper target.
2. Record the finished run (it reads the run's own files; nothing is typed in):

       simulusion reproductions submit <run_dir> --algorithm <name> \
           --benchmark <benchmark> --task <task>

   It writes simulusion/benchmarks/reproductions/results/<algorithm>/<file>.json
   and prints the status the table computes with it.
3. Paste that file and the printed status below, or commit the file in a PR.
-->

**Result file**

```json
paste the JSON that `simulusion reproductions submit` wrote
```

**Printed status and deviations**

```text
paste the lines after the JSON
```

**Anything the settings cannot show**

<!-- A crash and resume, a patched dependency, a different simulator version.
Pass each one to `submit` as `--deviation "..."` too, so it is in the file. -->

**Where the run directory or checkpoint can be found** (optional)
