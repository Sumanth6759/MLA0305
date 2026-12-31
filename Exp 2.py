
# Policy Evaluation for Warehouse Robot

# Warehouse grid
grid = [
    ['S', '.', '.', '.'],
    ['.', '#', '.', '.'],
    ['.', '.', 'I', '.'],
    ['.', '.', '.', 'G']
]

# Rewards
ITEM_REWARD = 2
GOAL_REWARD = 5
OBSTACLE_REWARD = -2
STEP_REWARD = -0.1

# Actions: Up, Down, Left, Right
actions = {
    'U': (-1, 0),
    'D': (1, 0),
    'L': (0, -1),
    'R': (0, 1)
}

# Given policy
policy = {
    (0, 0): 'R',
    (0, 1): 'R',
    (0, 2): 'R',
    (0, 3): 'D',
    (1, 0): 'D',
    (1, 2): 'D',
    (1, 3): 'D',
    (2, 0): 'R',
    (2, 1): 'R',
    (2, 2): 'D',
    (2, 3): 'D',
    (3, 0): 'R',
    (3, 1): 'R',
    (3, 2): 'R'
}

# Initialize value function
V = {(r, c): 0 for r in range(4) for c in range(4)}

gamma = 0.9
theta = 0.001

# Policy Evaluation
while True:
    delta = 0

    for state, action in policy.items():
        r, c = state
        dr, dc = actions[action]

        nr, nc = r + dr, c + dc

        if nr < 0 or nr >= 4 or nc < 0 or nc >= 4:
            reward = OBSTACLE_REWARD
            next_state = state

        elif grid[nr][nc] == '#':
            reward = OBSTACLE_REWARD
            next_state = state

        elif grid[nr][nc] == 'G':
            reward = GOAL_REWARD
            next_state = (nr, nc)

        elif grid[nr][nc] == 'I':
            reward = ITEM_REWARD
            next_state = (nr, nc)

        else:
            reward = STEP_REWARD
            next_state = (nr, nc)

        old_value = V[state]
        V[state] = reward + gamma * V[next_state]

        delta = max(delta, abs(old_value - V[state]))

    if delta < theta:
        break

# Display results
print("Warehouse Grid:")
for row in grid:
    print(row)

print("\nValue Function:")
for r in range(4):
    for c in range(4):
        print(f"{V[(r,c)]:7.2f}", end=" ")
    print()
