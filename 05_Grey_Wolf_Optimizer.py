import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

vehicles = [
    {"EV": "EV1", "energy": 14, "arrival": 0, "departure": 5},
    {"EV": "EV2", "energy": 10.5, "arrival": 1, "departure": 6},
    {"EV": "EV3", "energy": 7, "arrival": 0, "departure": 4},
    {"EV": "EV4", "energy": 14, "arrival": 2, "departure": 8},
    {"EV": "EV5", "energy": 10.5, "arrival": 3, "departure": 8}
]

N = len(vehicles)
SLOTS = 8
CHARGERS = 3
MAX_POWER = 21

tariff = [6, 6, 8, 10, 12, 10, 8, 6]

duration = [int(np.ceil(v["energy"] / 7)) for v in vehicles]
power = [
    v["energy"] / duration[i]
    for i, v in enumerate(vehicles)
]

def fitness(position):
    starts = np.round(position).astype(int)
    load = np.zeros(SLOTS)
    count = np.zeros(SLOTS)
    cost = 0
    penalty = 0

    for i in range(N):
        start = starts[i]
        end = start + duration[i]
        if start < vehicles[i]["arrival"] or end > vehicles[i]["departure"]:
            penalty += 1000
            continue

        for t in range(start, end):
            load[t] += power[i]
            count[t] += 1
            cost += power[i] * tariff[t]

    if np.any(count > CHARGERS):
        penalty += 1000

    if np.any(load > MAX_POWER):
        penalty += 1000

    peak = np.max(load)
    return cost + (2 * peak) + penalty

def GWO(wolves=40, iterations=100):
    lb = np.array([v["arrival"] for v in vehicles])
    ub = np.array([
        v["departure"] - duration[i]
        for i, v in enumerate(vehicles)
    ])

    positions = np.random.uniform(lb, ub, (wolves, N))
    positions[0] = [0, 1, 2, 3, 5]

    alpha = np.zeros(N)
    beta = np.zeros(N)
    delta = np.zeros(N)
    alpha_score = beta_score = delta_score = float("inf")

    for iteration in range(iterations):
        for i in range(wolves):
            positions[i] = np.clip(positions[i], lb, ub)
            score = fitness(positions[i])

            if score < alpha_score:
                delta_score = beta_score
                delta = beta.copy()
                beta_score = alpha_score
                beta = alpha.copy()
                alpha_score = score
                alpha = positions[i].copy()

            elif score < beta_score:
                delta_score = beta_score
                delta = beta.copy()
                beta_score = score
                beta = positions[i].copy()

            elif score < delta_score:
                delta_score = score
                delta = positions[i].copy()

        a = 2 - iteration * (2 / iterations)

        for i in range(wolves):
            for j in range(N):
                r1, r2 = np.random.rand(), np.random.rand()
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                D_alpha = abs(C1 * alpha[j] - positions[i][j])
                X1 = alpha[j] - A1 * D_alpha

                r1, r2 = np.random.rand(), np.random.rand()
                A2 = 2 * a * r1 - a
                C2 = 2 * r2
                D_beta = abs(C2 * beta[j] - positions[i][j])
                X2 = beta[j] - A2 * D_beta

                r1, r2 = np.random.rand(), np.random.rand()
                A3 = 2 * a * r1 - a
                C3 = 2 * r2
                D_delta = abs(C3 * delta[j] - positions[i][j])
                X3 = delta[j] - A3 * D_delta

                positions[i][j] = (X1 + X2 + X3) / 3

    return np.round(alpha).astype(int)

def normal_schedule():
    load = np.zeros(SLOTS)
    schedule = []

    for i in range(N):
        start_found = False
        for start in range(
            vehicles[i]["arrival"],
            vehicles[i]["departure"] - duration[i] + 1
        ):
            end = start + duration[i]
            if all(
                load[t] + power[i] <= MAX_POWER
                for t in range(start, end)
            ):
                for t in range(start, end):
                    load[t] += power[i]

                schedule.append(start)
                start_found = True
                break

        if not start_found:
            raise ValueError("No feasible charging schedule")

    return np.array(schedule)

def display_schedule(starts, title):
    load = np.zeros(SLOTS)
    total_cost = 0

    print("\n", title)
    print("-" * 65)
    print("EV\tStart\tEnd\tPower(kW)\tEnergy(kWh)")

    for i in range(N):
        start = starts[i]
        end = start + duration[i]

        for t in range(start, end):
            load[t] += power[i]
            total_cost += power[i] * tariff[t]

        print(
            f"{vehicles[i]['EV']}\t"
            f"{9 + start}:00\t"
            f"{9 + end}:00\t"
            f"{power[i]:.2f}\t\t"
            f"{vehicles[i]['energy']}"
        )

    print("Total Electricity Cost: Rs.", round(total_cost, 2))
    print("Peak Power Demand:", round(max(load), 2), "kW")
    return total_cost, max(load), load

normal = normal_schedule()
optimized = GWO()

normal_cost, normal_peak, normal_load = display_schedule(
    normal, "NORMAL CHARGING SCHEDULE"
)
gwo_cost, gwo_peak, gwo_load = display_schedule(
    optimized, "GWO OPTIMIZED CHARGING SCHEDULE"
)

print("\nPERFORMANCE COMPARISON")
print("Normal Charging Cost: Rs.", round(normal_cost, 2))
print("GWO Charging Cost: Rs.", round(gwo_cost, 2))
print("Cost Savings: Rs.", round(normal_cost - gwo_cost, 2))
print("Normal Peak Load:", normal_peak, "kW")
print("GWO Peak Load:", gwo_peak, "kW")

hours = [f"{9+i}:00" for i in range(SLOTS)]

plt.figure(figsize=(10, 5))
plt.plot(hours, normal_load, marker='o', label="Normal Charging")
plt.plot(hours, gwo_load, marker='s', label="GWO Optimized")
plt.xlabel("Time")
plt.ylabel("Power Demand (kW)")
plt.title("EV Charging Load Comparison")
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize=(7, 5))
plt.bar(
    ["Normal Charging", "GWO Optimized"],
    [normal_cost, gwo_cost]
)
plt.ylabel("Electricity Cost (Rs.)")
plt.title("Electricity Cost Comparison")
plt.show()
