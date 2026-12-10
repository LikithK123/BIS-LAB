import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
NUM_NODES = 40
AREA_SIZE = 100
COMM_RANGE = 32
INITIAL_ENERGY = 1.0
MAX_ROUNDS = 250
SINK = np.array([50.0, 110.0])
E_ELEC = 50e-9
E_AMP = 100e-12
PACKET_BITS = 4000

positions = np.random.uniform(
    0, AREA_SIZE, (NUM_NODES, 2)
)
energy = np.full(NUM_NODES, INITIAL_ENERGY)
alive = np.ones(NUM_NODES, dtype=bool)

distance_matrix = np.linalg.norm(
    positions[:, None, :] - positions[None, :, :],
    axis=2
)
neighbours = (
    (distance_matrix <= COMM_RANGE) &
    (distance_matrix > 0)
)
print("Network initialized successfully!")
print("Total sensor nodes:", NUM_NODES)

def parallel_cellular_update():
    energy_snapshot = energy.copy()
    alive_snapshot = alive.copy()
    distance_to_sink = np.linalg.norm(
        positions - SINK, axis=1
    )
    valid = (
        neighbours &
        alive_snapshot[None, :] &
        (energy_snapshot[None, :] > 0) &
        (
            distance_to_sink[None, :] <
            distance_to_sink[:, None]
        )
    )
    progress = (
        distance_to_sink[:, None] -
        distance_to_sink[None, :]
    )
    scores = progress * (
        0.35 +
        0.65 * energy_snapshot[None, :]
        / INITIAL_ENERGY
    )
    scores[~valid] = -np.inf
    next_hops = np.argmax(scores, axis=1)
    no_route = ~np.any(valid, axis=1)
    next_hops[no_route] = -1
    return next_hops

def transmission_energy(distance):
    return PACKET_BITS * (
        E_ELEC + E_AMP * distance**2
    )

def reception_energy():
    return PACKET_BITS * E_ELEC

def transmit_packet(source, next_hops):
    current = source
    visited = set()
    while True:
        if current in visited or not alive[current]:
            return False
        visited.add(current)
        next_node = next_hops[current]
        if next_node == -1:
            distance = np.linalg.norm(
                positions[current] - SINK
            )
            if distance <= COMM_RANGE:
                cost = transmission_energy(distance)
                if energy[current] >= cost:
                    energy[current] -= cost
                    return True
            return False

        distance = np.linalg.norm(
            positions[current] -
            positions[next_node]
        )
        tx_cost = transmission_energy(distance)
        rx_cost = reception_energy()
        if (
            energy[current] < tx_cost or
            energy[next_node] < rx_cost
        ):
            return False

        energy[current] -= tx_cost
        energy[next_node] -= rx_cost
        current = next_node

rounds = []
alive_history = []
energy_history = []
delivery_history = []
total_generated = 0
total_delivered = 0

for r in range(1, MAX_ROUNDS + 1):
    if not np.any(alive):
        break

    next_hops = parallel_cellular_update()
    generated = 0
    delivered = 0
    for i in range(NUM_NODES):
        if alive[i]:
            generated += 1
            if transmit_packet(i, next_hops):
                delivered += 1

    alive = energy > 0
    total_generated += generated
    total_delivered += delivered
    rounds.append(r)
    alive_history.append(np.sum(alive))
    energy_history.append(np.sum(np.maximum(energy, 0)))
    delivery_history.append(
        delivered / max(generated, 1) * 100
    )

print("\n========== SIMULATION RESULTS ==========")
print("Rounds simulated:", len(rounds))
print(
    "Alive nodes:",
    alive_history[-1] if rounds else 0
)
print(
    "Dead nodes:",
    NUM_NODES - (alive_history[-1] if rounds else 0)
)
print("Packets generated:", total_generated)
print("Packets delivered:", total_delivered)
print(
    "Packet delivery ratio:",
    round(
        total_delivered /
        max(total_generated, 1) * 100,
        2
    ),
    "%"
)
print(
    "Remaining energy:",
    round(energy_history[-1], 6)
    if rounds else 0,
    "Joules"
)

plt.figure(figsize=(7, 5))
plt.scatter(
    positions[alive, 0],
    positions[alive, 1],
    label="Alive Nodes"
)
plt.scatter(
    positions[~alive, 0],
    positions[~alive, 1],
    marker="x",
    label="Dead Nodes"
)
plt.scatter(
    SINK[0], SINK[1],
    marker="*",
    s=200,
    label="Base Station"
)
plt.title("Wireless Sensor Network")
plt.xlabel("X Position")
plt.ylabel("Y Position")
plt.legend()
plt.grid()
plt.show()

plt.figure(figsize=(7, 5))
plt.plot(rounds, alive_history, marker="o")
plt.title("Network Lifetime")
plt.xlabel("Simulation Rounds")
plt.ylabel("Alive Sensor Nodes")
plt.grid()
plt.show()

plt.figure(figsize=(7, 5))
plt.plot(rounds, energy_history)
plt.title("Remaining Network Energy")
plt.xlabel("Simulation Rounds")
plt.ylabel("Energy (Joules)")
plt.grid()
plt.show()

plt.figure(figsize=(7, 5))
plt.plot(rounds, delivery_history)
plt.title("Packet Delivery Ratio")
plt.xlabel("Simulation Rounds")
plt.ylabel("Packet Delivery (%)")
plt.grid()
plt.show()

print("\nSimulation completed successfully!")
