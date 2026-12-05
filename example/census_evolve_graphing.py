
import numpy as np
import pandas as pd
import scipy.optimize as opt
import scipy.sparse as sps
import matplotlib.pyplot as plt
import scikits.bootstrap as bootstrap


from noisyvalue.census import dhc_2020, dhc_table_variables#, fetch_dhc
from noisyvalue.dataset import cover
from noisyvalue.dataset.evolve import pareto_evolutionary_algorithm, weighted_evolutionary_algorithm, fitness_coverage,fitness_noise, age_pareto_evolutionary_algorithm, synthetic_release_disjoint, synthetic_release_chaotic, synthetic_release_hierarchical, query_qty
from noisyvalue.sample import sample_noisy_values

def get_exact_ea(fronts, generation):
    exact_ea = None
    try:
        exact_ea = min((i for i in fronts[generation] if i.fitnesses["coverage"] == 0),
                key=lambda i: i.fitnesses["noise"])
    except ValueError:
        exact_ea = min((i for i in fronts[generation]),
                key=lambda i: i.fitnesses["coverage"]) # choose best coverage
    return exact_ea

# For the pareto (old and new mutation): every 30 fronts we take `exact_ea`
# For normal (weighted), just take most fit every 30 generations
def comparing_fr(noise_optimal, coverage_optimal=0):
    def add_to_plot(checkpoints, checkpoint_step, num_runs, comparing_solutions, ax1, ax2, label):
        total_checkpoints = len(checkpoints)
        noises = np.zeros((num_runs, total_checkpoints))
        coverages = np.zeros((num_runs, total_checkpoints))

        for r, run in enumerate(comparing_solutions):
            for c, checkpoint in enumerate(run):
                noises[r][c] = checkpoint.fitnesses["noise"]
                coverages[r][c] = checkpoint.fitnesses["coverage"]

        # print("noises: ", noises)
        # print("coverages: ", coverages)


        boostrap_ci_generation_found_noise = np.zeros((2,total_checkpoints))
        boostrap_ci_generation_found_coverage = np.zeros((2,total_checkpoints))
        for checkpoint in range(total_checkpoints):
            boostrap_ci_generation_found_noise[:,checkpoint] = bootstrap.ci(noises[:,checkpoint], np.mean, alpha=0.05)
            boostrap_ci_generation_found_coverage[:,checkpoint] = bootstrap.ci(coverages[:,checkpoint], np.mean, alpha=0.05)

        ax1.plot(np.arange(total_checkpoints) * checkpoint_step, np.mean(noises,axis=0), label = f"{label}") # plot the fitness over time
        ax2.plot(np.arange(total_checkpoints) * checkpoint_step, np.mean(coverages,axis=0), label = f"{label}") # plot the fitness over time
        ax1.fill_between(np.arange(total_checkpoints) * checkpoint_step,boostrap_ci_generation_found_noise[0,:], boostrap_ci_generation_found_noise[1,:],alpha=0.3) # plot, and fill, the confidence interval for fitness over time
        ax2.fill_between(np.arange(total_checkpoints) * checkpoint_step,boostrap_ci_generation_found_coverage[0,:], boostrap_ci_generation_found_coverage[1,:],alpha=0.3) # plot, and fill, the confidence interval for fitness over time

    num_generations = 601
    num_runs = 2
    checkpoint_step = 15
    comparing_solutions = []
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    ########################################################
    # PARETO (old mut)
    ########################################################
    for i in range(num_runs):
        checkpoint_exacts = []
        fronts, _, _ = pareto_evolutionary_algorithm(
            release=problem, query=None, genome_length=problem.genome_length,
            total_generations=num_generations, crossover=False, num_parents=60, num_children=60,
            tournament_size=4, archive_size=60, rng=np.random.default_rng(i),
            objectives={"noise": cover.noise_objective, "coverage": cover.coverage_objective}, use_old_mut=True)
        
        front = sorted({(i.fitnesses["coverage"], i.fitnesses["noise"]) for i in fronts[-1]})
        print("front (coverage, noise):", [(c, round(n)) for c, n in front[:4]], "...")
        exact_ea = None
        try:
            exact_ea = min((i for i in fronts[-1] if i.fitnesses["coverage"] == 0),
                    key=lambda i: i.fitnesses["noise"])
        except ValueError:
            exact_ea = min((i for i in fronts[-1]),
                    key=lambda i: i.fitnesses["coverage"]) # choose best coverage

        print("best zero-coverage:", problem.describe(exact_ea.genome)["noise"],
            "with", len(problem.describe(exact_ea.genome)["selected"]), "counts")
        
        for j in range(0, num_generations, checkpoint_step):
            checkpoint_exacts.append(get_exact_ea(fronts, j))
        comparing_solutions.append(checkpoint_exacts)

    # now we have comparing solutions = [[ea0, ea30, ea60, ea90...],
                            #               [ea0, ea30, ea60, ea90]...]
    add_to_plot(checkpoints=checkpoint_exacts, checkpoint_step=checkpoint_step, num_runs=num_runs, comparing_solutions=comparing_solutions, ax1=ax1, ax2=ax2, label="Pareto with sequential mutation")
    ########################################################
    # PARETO (new mut)
    ########################################################
    comparing_solutions = []
    for i in range(num_runs):
        checkpoint_exacts = []
        fronts, _, _ = pareto_evolutionary_algorithm(
            release=problem, query=None, genome_length=problem.genome_length,
            total_generations=num_generations, crossover=False, num_parents=60, num_children=60,
            tournament_size=4, archive_size=60, rng=np.random.default_rng(i),
            objectives={"noise": cover.noise_objective, "coverage": cover.coverage_objective}, use_old_mut=False)
        
        front = sorted({(i.fitnesses["coverage"], i.fitnesses["noise"]) for i in fronts[-1]})
        print("front (coverage, noise):", [(c, round(n)) for c, n in front[:4]], "...")
        exact_ea = None
        try:
            exact_ea = min((i for i in fronts[-1] if i.fitnesses["coverage"] == 0),
                    key=lambda i: i.fitnesses["noise"])
        except ValueError:
            exact_ea = min((i for i in fronts[-1]),
                    key=lambda i: i.fitnesses["coverage"]) # choose best coverage

        print("best zero-coverage:", problem.describe(exact_ea.genome)["noise"],
            "with", len(problem.describe(exact_ea.genome)["selected"]), "counts")
        
        for j in range(0, num_generations, checkpoint_step):
            checkpoint_exacts.append(get_exact_ea(fronts, j))
        comparing_solutions.append(checkpoint_exacts)

    add_to_plot(checkpoints=checkpoint_exacts, checkpoint_step=checkpoint_step, num_runs=num_runs, comparing_solutions=comparing_solutions, ax1=ax1, ax2=ax2, label="Pareto with random mutation")

    ########################################################
    # PARETO + AGE (new mut)
    ########################################################
    comparing_solutions = []
    for i in range(num_runs):
        checkpoint_exacts = []
        fronts, _, _ = age_pareto_evolutionary_algorithm(
            release=problem, query=None, genome_length=problem.genome_length,
            total_generations=num_generations, crossover=False, num_parents=60, num_children=60,
            tournament_size=4, archive_size=60, rng=np.random.default_rng(i),
            objectives={"noise": cover.noise_objective, "coverage": cover.coverage_objective, "age": cover.age_objective}, use_old_mut=False)
        
        front = sorted({(i.fitnesses["coverage"], i.fitnesses["noise"], i.fitnesses["age"]) for i in fronts[-1]})
        print("front (coverage, noise):", [(c, round(n)) for c, n, _ in front[:4]], "...")
        exact_ea = None
        try:
            exact_ea = min((i for i in fronts[-1] if i.fitnesses["coverage"] == 0),
                    key=lambda i: i.fitnesses["noise"])
        except ValueError:
            exact_ea = min((i for i in fronts[-1]),
                    key=lambda i: i.fitnesses["coverage"]) # choose best coverage

        print("best zero-coverage:", problem.describe(exact_ea.genome)["noise"],
            "with", len(problem.describe(exact_ea.genome)["selected"]), "counts")
        
        for j in range(0, num_generations, checkpoint_step):
            checkpoint_exacts.append(get_exact_ea(fronts, j))
        comparing_solutions.append(checkpoint_exacts)

    add_to_plot(checkpoints=checkpoint_exacts, checkpoint_step=checkpoint_step, num_runs=num_runs, comparing_solutions=comparing_solutions, ax1=ax1, ax2=ax2, label="Age-Fitness Pareto with random mutation")

    ########################################################
    # WEIGHTED
    ########################################################
    comparing_solutions = []
    for i in range(num_runs):
        checkpoints = []
        _, _, individuals = weighted_evolutionary_algorithm(
            release=problem, query=None, genome_length=problem.genome_length,
            total_generations=num_generations, crossover=False, num_parents=60, num_children=60,
            tournament_size=4, rng=np.random.default_rng(i),
            objectives={"noise": cover.noise_objective, "coverage": cover.coverage_objective})
        
        for j in range(0, num_generations, checkpoint_step):
            # ind = individuals[j]
            # ind.eval_pareto_fitness() # for the sake of getting comparisons of both objectives
            checkpoints.append(individuals[j])
        comparing_solutions.append(checkpoints)

    add_to_plot(checkpoints=checkpoints, checkpoint_step=checkpoint_step, num_runs=num_runs, comparing_solutions=comparing_solutions, ax1=ax1, ax2=ax2, label="Weighted Optimization")

    ########################################################
    # PLOTTING!
    ########################################################
    ax1.plot(np.arange(num_generations), [noise_optimal for _ in range(num_generations)], 'k:', label="optimal")
    ax2.plot(np.arange(num_generations), [coverage_optimal for _ in range(num_generations)], 'k:', label="optimal")
    ax1.set_title("Noise over generations (lower is better)")
    ax2.set_title("Coverage over generations (lower is better)")
    ax1.set_ylabel("Fitness (Noise)")
    ax1.set_xlabel("Generation")
    ax2.set_ylabel("Fitness (Coverage)")
    ax2.set_xlabel("Generation")
    ax1.legend()
    ax2.legend()
    fig.suptitle("Performance of EAs on Census Query: Male: 5 and older")
    plt.show()



    #     comparing_solutions.append(exact_ea)
    # solution_counter = dict((str(front_key), 0) for front_key in comparing_solutions)
    # for front in comparing_solutions:
    #     key = str(front)
    #     solution_counter[key] += 1
    # # print('most common: ', max(solution_counter, key=solution_counter.get))
    # most_common = max(solution_counter, key=solution_counter.get)

    # print("most common solution:", problem.describe(most_common.genome)["coverage"], " coverage with ",
    #       problem.describe(most_common.genome)["noise"], " noise "
    #         "with", len(problem.describe(most_common.genome)["selected"]), "counts")
    # print(np.median(comparing_fronts))
    



# fetch_dhc("county", state="VT") # DO FIRST TIME
view = dhc_2020.view("county", state="50", county="007")      # Chittenden County, VT

# NO SUBTRACT PROBLEM
# entry = dhc_table_variables()["P12_004N"]
# filters = {k: v for k, v in entry.items() if k not in ("query", "label")}
# query = cover.levels_for(dhc_2020, entry["query"], filters)

# candidates = ["sex*hispanic", "sex*age_18_64_116", "sex*age_38_groups",
#               "relgq_4_groups*sex", "relgq_4_groups*age_18_64_116"]
# variances = {m: float(view.query(m)["variance"].iloc[0]) for m in candidates}
# problem = cover.from_product(dhc_2020, query, measurements=candidates,
#                              variances=variances)
# SUBTRACT PROBLEM
candidates = ["sex*hispanic", "sex*age_38_groups"]
variances = {m: float(view.query(m)["variance"].iloc[0]) for m in candidates}

ages = dhc_2020.axis("age").levels

query = {"sex": ("male",), "age": tuple(a for a in ages if a not in ("0", "1", "2", "3", "4")), }

problem = cover.from_product(dhc_2020, query, measurements=candidates,
                             variances=variances, prune=False)
print(problem)
variances
ATOMIC_SUBPOPULATIONS = 150
REQUESTED_SUBPOPULATIONS = 30

# Disjoint
# release = synthetic_release_disjoint(n_vals=ATOMIC_SUBPOPULATIONS)
# query = query_qty(release, qty=REQUESTED_SUBPOPULATIONS)
# problem = cover.from_release(release, query)

# Hierarchical
# levels = int(np.log2(ATOMIC_SUBPOPULATIONS)) + 1
# release = synthetic_release_hierarchical(n_levels=levels, n_children=2)
# print(f"Hierarchical release: {release} and levels: {levels}")
# query = query_qty(release, qty=REQUESTED_SUBPOPULATIONS)
# problem = cover.from_release(release, query)

# Random
# release = synthetic_release_chaotic(
#     n_vals=ATOMIC_SUBPOPULATIONS,
#     n_slices=ATOMIC_SUBPOPULATIONS,
#     n_members_min=1,
#     n_members_max=ATOMIC_SUBPOPULATIONS // 10)
# query = query_qty(release, qty=REQUESTED_SUBPOPULATIONS)
# problem = cover.from_release(release, query)

print("BY HAND")
def pick(name, **where):
    return np.array([
        n == name and all(labels[dhc_2020.universe.axis_names.index(a)] in v
                          for a, v in where.items())
        for n, labels in problem.slice_labels], dtype=int)

by_hand = (pick("sex*hispanic", sex=("male",), hispanic=("hispanic", "not_hispanic"))
           - pick("sex*age_38_groups", sex=("male",), age=("0", "1", "2", "3", "4"),
                  hispanic=("total",)))
d = problem.describe(by_hand)
print(len(d["selected"]), "counts; coverage", d["coverage"], "; noise", d["noise"])
##############

noise_optimal = 225.81
coverage_optimal = 0
comparing_fr(noise_optimal=noise_optimal, coverage_optimal=coverage_optimal)