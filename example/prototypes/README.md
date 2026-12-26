# Prototype: block cells tied across levels, with a shared block size

Experiment behind `docs/block-cells-design.md`. Research scripts, not library code: except for
`learned.py`, they do not use noisyvalue, and are dense. Run from the repository root.

They need the PL94 noisy measurement files and `data/redistricting/` (`lageo2020.pl`,
`la000012020.pl`), and `la000022020.pl` from the Census Bureau's `la2020.pl.zip` in
`data/prototypes/`, where results of `cprep.py` go too.

```bash
export PYTHONPATH=example/prototypes
uv run python example/prototypes/cprep.py 22087        # data of one parish (county FIPS code)
uv run python example/prototypes/cexp.py 22087 1       # flat, at least 0, learned priors
uv run python example/prototypes/size.py 22087 1 full  # with the shared block size
uv run python example/prototypes/learned.py 22087 1    # the same, by the library
```

The number after the parish seeds simulated noise on published counts; -1 takes the real
measurements. `NT` sets threads and `IT` rounds of `size.py` (12 are too few). `SHUF=1`
shuffles each cell among the blocks of a block group, and `ORACLE=1` counts the priors from
the true cells. `size.py` takes about 0.5 CPU seconds and over 0.5 MB per block.

- `cell.py`: exact solver for a tree of areas with a vector of cells each, Gaussian noise
- `cprep.py`: the measurements of one parish, and its published cells as the truth
- `cexp.py`: simulation and report, and priors that treat cells as unrelated
- `size.py`: the shared size
- `learned.py`: the same with the library's solver and learned priors

Parts of districts are straight cuts through the parish, unless `data/prototypes/plans1.npy` has
precinct plans (plans × precincts).
