# Original CLUEEEE reproduction

The October wrapper runs the locally supplied CLUEEEE implementation. It is
separate from the later embedding benchmark and the shared grouping lab. Original
research notes and the notebook are retained here as historical records.

From repository root: `python run.py original-reproduction --help`.

The wrapper still defaults to repo-root local/ for supplied source, config, cache
and output. Nothing in that ignored runtime directory moved. Its PBS entry point
is archive/clueeee_reproduction/submit.pbs, submitted from repository root after
deploying a new checkout and checking the existing HPC environment. No remote
copy has been reorganised by the local move.

[HISTORICAL_README.md](HISTORICAL_README.md) and dated notes retain old paths/setup
recipes as historical evidence. They are not the current installation/deployment
guide. Preserve their text and notebook outputs.
