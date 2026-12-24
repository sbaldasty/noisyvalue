# Design: cells tied across levels, with block sizes

Status: proposal. Nothing here is in the library yet; `example/prototypes/` has the experiment.

## Why

Today a block and its block group are tied only through their total populations, and nothing
says that a count is at least 0. A block has 252 cells of age, Hispanic origin and race, of
which about 5 contain anyone, but noise in the empty ones still blurs its total.

## The model

For a block `b` in block group `g`, and a cell `c` such as "adult, not Hispanic, white":

| Quantity | Is |
|---|---|
| `x[b,c]` | unknown: people of cell `c` in block `b`, 0 or more |
| `s[b]` | unknown: size of block `b` compared with the average block of `g` |
| `r[g,c]` | rate: average of `x[b,c]` over the blocks of `g` |

The factors are

1. **Measurements** of cells and of sums of cells, at every level (exist: `Likelihood`).
2. **Sums, cell by cell**: `x[g,c] = sum of x[b,c]` over the blocks in `g`, for each of the
   252 cells, and likewise up to tract and county (`Linear` can say it; no solver takes it).
3. **A prior of sizes** `p(s[b])` (exists: `Prior`).
4. **A prior of each cell given the size** `p(x[b,c] | s[b])`, the learned distribution of cells
   whose expected count is `r[g,c] * s[b]` (new).

The belief is still all factors multiplied together. Factor 4 is one function of two unknowns.
Together, 3 and 4 are one ordinary prior of all the cells of a block, in which they are related.

### Relation to draws

`NoisyInt.binomial(count, 0.3)` with a noisy `count` also has a parameter that is unknown. It is a
*draw*: nothing is observed about it, so it says nothing about `count`. Here the cells *are*
measured, so they do say something about `s[b]`, and through it about each other. That is why it
has to be a factor, solved together with the rest.

## Additions

- **`Conditional(name, given, tables, rate)`** in `factors.py`: the prior of one unknown given
  another. `given` is a scalar unknown, so unknowns stay scalar.
- **Cell links in `Nested`**: a unit is tied to its parent by each of a list of sums, not just one.
  Today's total is the special case of one sum.
- **`CellSolver`**, approximate, so only used with `approximate=True`.
- **`view(..., combine_levels="cells")`** for the Census. `True` keeps its present meaning.

## Solving

Expectation propagation, in rounds:

1. Treat every prior as if it were a Gaussian, and solve the tree of areas exactly.
2. For each block, take what everything but its prior says, multiply by the real prior averaged
   over 11 sizes, and find the Gaussian with the same means and covariances.
3. Learn `p(s)` and `p(x | expected count)` again from the results. Repeat until nothing moves,
   about 20 rounds.

## What is approximate

- The posterior of a block is summarized by a Gaussian.
- In step 2, cells of one block are taken as unrelated in what the measurements say of them.
- **The data are used twice.** Rates and both priors are estimated from the measurements they are
  then combined with ("empirical Bayes"), and their own uncertainty is ignored.
- People in group quarters are added into the 252 cells, not kept apart.

## Evidence so far

Noise simulated on published counts, after 24 rounds or more (Madison 1: 36). RMS errors in
people, "today" being `combine_levels=True` on the same noise. Parts of districts are straight
cuts through the parish along precinct lines.

| Parish | Draw | Precinct, today | Precinct, proposed | Part, today | Part, proposed | Part, error / stated |
|---|---|---|---|---|---|---|
| Livingston | 1 | 83 | 20 | 148 | 33 | 0.98 |
| Livingston | 2 | 87 | 17 | 176 | 31 | 0.95 |
| Livingston | 3 | 72 | 21 | 112 | 45 | 1.28 |
| St. Bernard | 1 | 103 | 22 | 123 | 30 | 0.91 |
| Madison | 1 | 84 | 10 | 107 | 16 | 0.69 |
| Madison | 2 | 82 | 14 | 162 | 25 | 1.14 |

- 95% intervals contained the truth for 94 to 97% of blocks and 91 to 100% of precincts.
- Without the shared size, errors were 1.3 to 1.6 times what was stated. After shuffling cells among
  blocks, which makes them unrelated, the ratio was 0.99.
- With priors counted from the true cells, the worst run (Livingston 3) goes from 1.28 to 0.99. The
  remaining overconfidence there comes from learning the priors.
- **Parish totals lean 2.5 to 6 people high**; their stated error is about 2. The flat prior does not do
  this. True priors remove a quarter to two thirds of it. The rest is unexplained.

The truth in all of these is the published counts, which were themselves cleaned up.

## Open questions

1. Learn the priors for a whole state at once instead of parish by parish? It should reduce the
   overconfidence, as each is then learned from far more blocks.
2. Tie parishes to the state's total? It would limit the lean.
3. Memory: over 0.5 MB per block is about 50 GB for Louisiana. Go parish by parish, or leave out
   cells that are almost certainly empty?

## Steps

1. Cell links in `Nested`, still Gaussian. Check: equal to brute force on small trees, and to today's
   method for totals.
2. `Conditional` and `CellSolver`. Check: against exact enumeration on tiny examples, then the
   simulations above.
3. `combine_levels="cells"`, and the Louisiana notebook again.
