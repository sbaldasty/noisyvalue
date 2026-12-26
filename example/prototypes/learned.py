"""As size.py, with the solver and learned priors of the library: learned.py county seed"""
import sys, time
import numpy as np
from cexp import CO, seed, MT, P, W, WW, full, kind, lv, noise, par, pop, rows
from noisyvalue.blocks import Block, Layout
from noisyvalue.laws import DiscreteGaussian
from noisyvalue.learning import learn_area_prior
from noisyvalue.nested import Nested, Unit
from noisyvalue.solvers import solve

CELLS = MT.shape[1]


def layout(precision):
    """All measurements of an area, as sums of its cells.  Also where its total is."""
    measured, sums = [], []
    for row in MT:
        if row.sum() == 1:
            measured.append(int(row.argmax()))
        else:
            measured.append(CELLS + len(sums))
            sums.append(row)
    ties = np.hstack([np.array(sums), -np.eye(len(sums))])
    total = CELLS + next(i for i, row in enumerate(sums) if row.all())
    return Layout(ties.shape[1], DiscreteGaussian, measured, precision[rows] ** -0.5, ties), total


layouts = {k: layout(P[np.flatnonzero(kind == k)[0]]) for k in np.unique(kind)}
obs = np.rint(full @ MT.T + noise).astype(int)
units = [Unit(Block(layouts[k][0], o, np.zeros(layouts[k][0].sums.shape[0])),
              tuple(range(CELLS)), (0,) * CELLS) for k, o in zip(kind, obs)]
start = time.time()
group = Nested(units, par)
print(learn_area_prior([group]), group.fit.rounds, "rounds", f"{time.time() - start:.0f}s")

names = [units[i].group.node(layouts[kind[i]][1]).name for i in lv]
draws = solve(group, names, approximate=True).draw(np.random.default_rng(0), 1000)
x = np.array([draws[name] for name in names])
pieces = W.shape[1]
off = WW[lv].T @ (x - pop[lv][:, None])
big = pop[lv] >= 200
for name, e in (("blocks", x - pop[lv][:, None]), ("blocks of 200+", (x - pop[lv][:, None])[big]),
                ("precincts", off[pieces:]), ("district pieces", off[:pieces]),
                ("parish", (x.sum(0) - pop[lv].sum())[None])):
    mean, sd = e.mean(1), e.std(1)
    print(f"{CO}/{seed} {name}: {len(e)}, error {np.sqrt(np.mean(mean ** 2)):.1f}, stated "
          f"{np.sqrt(np.mean(sd ** 2)):.1f}, error / stated {np.sqrt(np.mean((mean / sd) ** 2)):.2f}, "
          f"in 95% intervals {np.mean(abs(mean) < 1.96 * sd + 0.5):.3f}")
