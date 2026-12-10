import random
import math

ROOM_WIDTH = 20
ROOM_HEIGHT = 20
NUM_ROUTERS = 3
PARTICLES = 10
ITERATIONS = 50
RADIUS = 5

def fitness(position):
    covered = 0
    for x in range(0, ROOM_WIDTH + 1):
        for y in range(0, ROOM_HEIGHT + 1):
            for i in range(NUM_ROUTERS):
                rx = position[2 * i]
                ry = position[2 * i + 1]
                distance = math.sqrt((x - rx)**2 + (y - ry)**2)
                if distance <= RADIUS:
                    covered += 1
                    break
    return covered

particles = [
    [random.uniform(0, ROOM_WIDTH) if i % 2 == 0
     else random.uniform(0, ROOM_HEIGHT)
     for i in range(NUM_ROUTERS * 2)]
    for p in range(PARTICLES)
]

velocity = [
    [random.uniform(-1, 1) for i in range(NUM_ROUTERS * 2)]
    for p in range(PARTICLES)
]

pbest = [p[:] for p in particles]
pbest_value = [fitness(p) for p in particles]
best_index = pbest_value.index(max(pbest_value))
gbest = pbest[best_index][:]
gbest_value = pbest_value[best_index]

for t in range(ITERATIONS):
    for i in range(PARTICLES):
        for j in range(NUM_ROUTERS * 2):
            r1 = random.random()
            r2 = random.random()
            velocity[i][j] = (
                0.5 * velocity[i][j]
                + 1.5 * r1 * (pbest[i][j] - particles[i][j])
                + 1.5 * r2 * (gbest[j] - particles[i][j])
            )
            particles[i][j] += velocity[i][j]
            limit = ROOM_WIDTH if j % 2 == 0 else ROOM_HEIGHT
            particles[i][j] = max(0, min(limit, particles[i][j]))

        value = fitness(particles[i])
        if value > pbest_value[i]:
            pbest[i] = particles[i][:]
            pbest_value[i] = value

        if pbest_value[i] > gbest_value:
            gbest = pbest[i][:]
            gbest_value = pbest_value[i]

print("Optimal Wi-Fi Router Positions:")
for i in range(NUM_ROUTERS):
    print("Router", i + 1, ":",
          round(gbest[2*i], 2),
          round(gbest[2*i+1], 2))

print("Maximum Covered Area Points:", gbest_value)
