
import numpy as np

# City grid: 0 = Empty, -1 = Obstacle, 1 = Delivery point
grid = np.array([
    [0, 0, 0, 0],
    [0, -1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1]
])

rows, cols = grid.shape

actions = {
    'U': (-1, 0),
    'D': (1, 0),
    'L': (0, -1),
    'R': (0, 1)
}

states = [
    (r, c) for r in range(rows)
    for c in range(cols)
    if grid[r, c] != -1
]

gamma = 0.9
theta = 0.001

# Initialize policy and value function
V = {s: 0 for s in states}
policy = {s: 'R' for s in states}

# Policy Iteration
while True:

    # Policy Evaluation
    while True:
        delta = 0

        for state in states:
            if grid[state] == 1:
                continue

            action = policy[state]
            dr, dc = actions[action]

            nr = state[0] + dr
            nc = state[1] + dc

            if (nr < 0 or nr >= rows or
                nc < 0 or nc >= cols or
                grid[nr, nc] == -1):

                reward = -5
                next_state = state
            elif grid[nr, nc] == 1:
                reward = 10
                next_state = (nr, nc)
            else:
                reward = -1
                next_state = (nr, nc)

            old_value = V[state]
            V[state] = reward + gamma * V[next_state]

            delta = max(delta, abs(old_value - V[state]))

        if delta < theta:
            break

    # Policy Improvement
    stable = True

    for state in states:
        if grid[state] == 1:
            continue

        values = {}

        for action, (dr, dc) in actions.items():
            nr = state[0] + dr
            nc = state[1] + dc

            if (nr < 0 or nr >= rows or
                nc < 0 or nc >= cols or
                grid[nr, nc] == -1):

                value = -5 + gamma * V[state]

            elif grid[nr, nc] == 1:
                value = 10

            else:
                value = -1 + gamma * V[(nr, nc)]

            values[action] = value

        best_action = max(values, key=values.get)

        if policy[state] != best_action:
            policy[state] = best_action
            stable = False

    if stable:
        break

# Display optimal policy
print("Optimal Drone Navigation Policy:")

for r in range(rows):
    for c in range(cols):
        if grid[r, c] == -1:
            print(" X ", end="")
        elif grid[r, c] == 1:
            print(" D ", end="")
        else:
            print(" " + policy[(r, c)] + " ", end="")
    print()

print("\nState Values:")
for r in range(rows):
    for c in range(cols):
        if grid[r, c] == -1:
            print(" X ", end=" ")
        else:
            print(f"{V[(r,c)]:6.2f}", end=" ")
    print()
