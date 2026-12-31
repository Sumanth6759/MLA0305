
import numpy as np

# City grid
grid = [
    ['S', '.', '.', '.'],
    ['.', '#', '.', '.'],
    ['.', '.', '.', '.'],
    ['.', '.', '.', 'P']
]

rows = 4
cols = 4

# Actions
actions = {
    'U': (-1, 0),
    'D': (1, 0),
    'L': (0, -1),
    'R': (0, 1)
}

# Rewards
PICKUP_REWARD = 10
MOVE_REWARD = -1
OBSTACLE_REWARD = -5

gamma = 0.9
theta = 0.001

# Initialize value function
V = np.zeros((rows, cols))

# Value Iteration
while True:
    delta = 0

    for r in range(rows):
        for c in range(cols):

            if grid[r][c] == 'P' or grid[r][c] == '#':
                continue

            old_value = V[r][c]
            values = []

            for action, (dr, dc) in actions.items():

                nr = r + dr
                nc = c + dc

                if (nr < 0 or nr >= rows or
                    nc < 0 or nc >= cols):

                    reward = OBSTACLE_REWARD
                    next_value = V[r][c]

                elif grid[nr][nc] == '#':
                    reward = OBSTACLE_REWARD
                    next_value = V[r][c]

                elif grid[nr][nc] == 'P':
                    reward = PICKUP_REWARD
                    next_value = 0

                else:
                    reward = MOVE_REWARD
                    next_value = V[nr][nc]

                value = reward + gamma * next_value
                values.append(value)

            V[r][c] = max(values)

            delta = max(delta, abs(old_value - V[r][c]))

    if delta < theta:
        break

# Extract optimal policy
print("Optimal Taxi Dispatch Policy:")

for r in range(rows):
    for c in range(cols):

        if grid[r][c] == '#':
            print(" X ", end="")
        elif grid[r][c] == 'P':
            print(" P ", end="")
        else:
            best_value = float('-inf')
            best_action = ''

            for action, (dr, dc) in actions.items():
                nr = r + dr
                nc = c + dc

                if (nr < 0 or nr >= rows or
                    nc < 0 or nc >= cols):
                    value = OBSTACLE_REWARD + gamma * V[r][c]

                elif grid[nr][nc] == '#':
                    value = OBSTACLE_REWARD + gamma * V[r][c]

                elif grid[nr][nc] == 'P':
                    value = PICKUP_REWARD

                else:
                    value = MOVE_REWARD + gamma * V[nr][nc]

                if value > best_value:
                    best_value = value
                    best_action = action

            print(" " + best_action + " ", end="")

    print()

print("\nState Value Function:")

for row in V:
    for value in row:
        print(f"{value:7.2f}", end=" ")
    print()
