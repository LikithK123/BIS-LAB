import random
import math

subjects = ["Maths", "Physics", "Chemistry", "CSE", "English"]
difficulty = [5, 4, 3, 4, 2]
priority = [5, 4, 3, 5, 2]

n = len(subjects)
total_hours = 6
population_size = 25
iterations = 100
pa = 0.25
alpha = 0.5
min_time = 0.5
max_time = 1.5
random.seed(42)

# Maintain study time constraints
def adjust(schedule):
    schedule = [max(min_time, min(max_time, x)) for x in schedule]
    while abs(sum(schedule) - total_hours) > 0.000001:
        diff = total_hours - sum(schedule)
        if diff > 0:
            i = random.choice([i for i in range(n)
                               if schedule[i] < max_time])
            schedule[i] += min(diff, max_time - schedule[i])
        else:
            i = random.choice([i for i in range(n)
                               if schedule[i] > min_time])
            schedule[i] -= min(-diff, schedule[i] - min_time)
    return schedule

# Generate a random study schedule
def create_nest():
    schedule = [random.uniform(min_time, max_time)
                for _ in range(n)]
    return adjust(schedule)

# Fitness function
def fitness(schedule):
    return sum((difficulty[i] + priority[i]) *
               math.log(1 + schedule[i]) for i in range(n))

# Levy flight
def levy_flight():
    beta = 1.5
    u = random.gauss(0, 0.6966)
    v = random.gauss(0, 1)
    return u / (abs(v) ** (1 / beta) + 1e-10)

# Initialise population
nests = [create_nest() for _ in range(population_size)]
best = max(nests, key=fitness)[:]

# Cuckoo Search Algorithm
for iteration in range(iterations):
    # Generate new solutions using Levy flight
    for i in range(population_size):
        new_nest = [
            nests[i][j] + alpha * levy_flight()
            for j in range(n)
        ]
        new_nest = adjust(new_nest)
        k = random.randrange(population_size)
        if fitness(new_nest) > fitness(nests[k]):
            nests[k] = new_nest

    # Abandon poor nests
    nests.sort(key=fitness, reverse=True)
    abandon = int(pa * population_size)
    for i in range(population_size - abandon, population_size):
        nests[i] = create_nest()

    # Update best solution
    current_best = max(nests, key=fitness)
    if fitness(current_best) > fitness(best):
        best = current_best[:]

    if (iteration + 1) % 20 == 0:
        print(f"Iteration: {iteration + 1} | "
              f"Best Fitness: {fitness(best):.4f}")

# Display optimised study schedule
print("\nOptimised Study Schedule")
for i in range(n):
    print(f"{subjects[i]}: {best[i]:.2f} hrs")

print(f"\nTotal Study Time: {sum(best):.2f} hrs")
print(f"Best Fitness Value: {fitness(best):.4f}")
