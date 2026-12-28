# Design: cells tied across levels, with block sizes

Status: steps 1 to 5 below are in the library. The rest is a proposal, and
`example/prototypes/` has the experiment.

## Why

`CombineLevels()` ties a block and its block group only through their total
populations. It also leaves out that counts are at least 0. The factor for that exists
(`Range`), and views that do not reconcile use it, but the solver for overlapping sums
cannot handle it. A block has 252 cells of age, Hispanic origin and race, of
which about 5 contain anyone, but noise in the empty ones still blurs its total.

## The model

For a block `b` in block group `g`, and a cell `c` such as "adult, not Hispanic, white":

| Quantity | Is | In the library |
|---|---|---|
| `x[b,c]` | unknown: people of cell `c` in block `b`, 0 or more | yes, an unknown of the block's `Block` |
| `x[g,c]` | unknown: the same for the block group | yes, likewise |
| `s[b]` | unknown: size of block `b` compared with the average block of `g` | new, one for each block |
| `r[g,c]` | a plain number, not an unknown: estimated average of `x[b,c]` over the blocks of `g` | new |

The factors are

1. **Measurements** of cells and of sums of cells, at every level (exist: `Likelihood`).
2. **Sums, cell by cell**: `x[g,c] = sum of x[b,c]` over the blocks in `g`, for each of the
   252 cells, and likewise up to tract and county (exist: `Linear`, stored by `Nested`).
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

- **`Conditional(name, given, first, table)`** (done) in `factors.py`: the prior of one unknown given
  another, with a row of probabilities for each value of that. `given` is a scalar unknown, so
  unknowns stay scalar. The rate of a cell only decides which rows it gets.
- **`assume_shared_size`** (done): the assumption, with sizes and distributions given.
- **Cell links in `Nested`** (done): a unit is tied to its parent by each of a list of numbers,
  not just one. The total is the special case of one.
- **`MixtureSolver`** (done), exact: tries every size. It takes sums that nest, and few sizes. One block
  of 252 cells with its total takes 0.1 seconds.
- **`PropagationSolver`** (done), approximate: for overlapping sums or many sizes, in ordinary groups. 
- **`NestedPropagationSolver`** (done), approximate: the same for `Nested` groups, in `propagation.py`.
  The prior is stored once for all blocks (`SharedSize` in `blocks.py`), and each block only has the kind of
  each cell.
- **`CombineLevels(by=name)`** (done), in a view's `evidence`: the measurement whose numbers add up across levels,
  for example `"votingage * hispanic * cenrace"`. Without `by`, the total.
- **`SimilarAreas()`** (done), in a view's `assume`: factors 3 and 4, for the numbers that tie levels, learned
  from everything the view reads (`learning.py`). `view.assumptions` then has the result, an
  `AreaPrior`, and can be given to another view.

## What is fixed, and what is a choice

The framework should serve other data than the Census, so each decision belongs in one of these:

| Kind | Where it is said | Examples |
|---|---|---|
| Right for any data, so never an option | nowhere | each measurement is used once; what is known exactly holds; everything read is tied together, up to the largest area; how memory is saved |
| A fact about the data | the `Product` and its `Source` | which areas contain which; what was measured, with what noise; which cells must be empty; that numbers are counts, so at least 0 |
| A modelling choice, which changes the answer | arguments of the view, or `assume_...` | which numbers tie levels; flat, given or learned priors; what a prior is learned from; which cells share a size; what the rate of a cell is taken from |
| Accuracy against time | where something is computed, as with `approximate=True` | how many sizes to average over; when to stop repeating |

Modelling choices for the Census, and what other data may want instead:

| Choice | Census | Others |
|---|---|---|
| Which numbers tie levels | age × Hispanic origin × race | any measurement, or only the total |
| Priors learned from | all blocks read, such as a state | parts that differ, such as urban and rural; or priors given by hand |
| Cells that share a size | all cells of a block | none, if cells do not grow together |
| Rate of a cell | its average in the block group | the average of everything, where there are no levels |

None of the learned priors is to be applied silently: as elsewhere, a prior is chosen by the user.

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
people, "today" being `CombineLevels()` on the same noise. Parts of districts are straight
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

## Decided

1. By default, priors are learned from everything the view reads, such as a state. That should reduce
   the overconfidence. It is a choice, as above.
2. Parishes are tied to the state, as everything read is. That may limit the lean.
3. Memory: over 0.5 MB per block would be about 50 GB for Louisiana, so each round goes through it
   parish by parish. No cells are left out for looking empty, which would be one more approximation.

## Steps

1. Done: cell links in `Nested`, still Gaussian. They equal solving for everything at once on small
   trees. On the real St. Bernard Parish, linking by age, Hispanic origin and race leaves totals as
   they were, but the parish's non-Hispanic Black population, summed from blocks, is known to a
   standard deviation of 6 instead of 130, and its voting-age population to 19 instead of 664. All of Louisiana takes about 2.5
   minutes and 16 GB for 1,000 draws of block totals.
2. Done: `CombineLevels` takes the name of a measurement.
3. Done: `Conditional`, and both solvers for ordinary groups. The exact one equals enumeration. The
   approximate one was checked against it on about 700 random cases (`factors.md`). It treats the cells
   of a block as related in what the measurements say, given each size; the prototype did not, which made single cells
   up to 40% too certain when there were few of them with a sharp total.
4. Done: the approximate solver for `Nested` groups. On about 1,000 random small trees, means were
   within 0.1 standard deviations of the exact or careful answer, and standard deviations typically
   within 5%, at worst 26%. It refuses exact sums directly over blocks. On simulated St. Bernard parish, with
   the priors that the prototype learned, errors are those of the prototype (district pieces 30 people,
   0.97 of what is stated). Each block costs about 12 ms of computing per round and a parish takes about
   10 rounds, so a state would take in the order of an hour. That has not been run.
   Treating cells as independent given the size, as the prototype did, takes a third of the time, but
   with few cells and a sharp total its standard deviations were up to 2.4 times too large.
5. Done: learned priors, and the option in views. `learn_area_prior` learns the priors while the areas are
   being solved for: each round, what is expected of each cell is taken from the current estimate of the area
   around, and `p(s)` and `p(x | expected count)` from the current estimates of the cells. Then
   it solves with those until nothing changes. Areas where people may live in group quarters
   have finer cells than those that tie levels; the priors are of the latter.
   Learning showed two faults in the solver of step 4, which are fixed. All blocks of a block group
   made up for the same difference at once, and overshot; now they go one after the other. And when a block was
   slowed down, it held on to an old estimate of those around it with the certainty of the new
   one. On 670 random small trees, means are now within 0.05 standard deviations of the exact or
   careful answer, and standard deviations within 12%.
   Simulated noise on published counts, with priors learned from the one parish (`learned.py`):

   | Parish | Draw | Blocks, error / stated | Precincts | District pieces | Pieces, error / stated | Parish total off by |
   |---|---|---|---|---|---|---|
   | Madison | 1 | 4.1 / 4.0 | 10 / 12 | 15 / 21 | 0.68 | 1.8 |
   | St. Bernard | 1 | 7.0 / 6.8 | 23 / 22 | 38 / 30 | 1.11 | 2.5 |
   | St. Bernard | 2 | 7.1 / 6.8 | 21 / 23 | 27 / 31 | 0.91 | 0.3 |
   | Livingston | 3 | 7.0 / 6.1 | 21 / 17 | 44 / 33 | 1.33 | 3.3 |

   (Madison with a stricter stopping rule.) These are the prototype's errors, more or less, including the
   overconfidence of Livingston 3. With other simulated noise (draw 1) Livingston has 0.95, so much of that was the draw. It takes 20 to 25
   rounds, 3 to 7 minutes for each parish, so learning from a whole state at once would take many hours. Learning
   from some parishes and giving the result to the rest should be enough.
   Priors learned from other parishes work about as well. Two were learned, from Acadia and Lafourche, and from
   Ascension, Morehouse, St. Charles and West Baton Rouge. In six simulations of four parishes not
   among those, both gave errors of blocks, precincts and district pieces within about 15% of those of the parish's own
   prior, and 93 to 96% of blocks were in their 95% intervals. Livingston 3 is still at 1.25. A parish then takes one to four
   minutes.

   **Open: totals of parishes come out too high.** With such a prior they were 4 to 8 people too high or low, 1.6 to
   3.7 standard deviations, in all twelve runs. In the three looked at closely, measurements alone were off by
   at most 1.4, and the prior added 5 to 6. With a parish's own prior it is less (1.1 to 2.1 in three runs).
   Learned distributions for expected counts below about 0.1 have a mean of up to four times what is
   expected. Forcing the mean to be right takes away about 40% of the shift; the rest is unexplained.
6. The Louisiana notebook again.
