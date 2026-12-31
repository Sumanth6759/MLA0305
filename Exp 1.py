
import numpy as np
import random

# Grid environment
SIZE = 5
START = (0, 0)

# Dirt locations
DIRT = {(0, 2), (1, 3), (2, 1), (3, 4), (4, 2)}

# Obstacle locations
OBSTACLES = {(0, 3), (1, 1), (2, 3), (3, 1)}

ACTIONS = {
    "UP": (-1, 0),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
    "RIGHT": (0, 1)
}

# Environment reward
def step(state, action, cleaned):
    dr, dc = ACTIONS[action]

    new_state = (state[0] + dr, state[1] + dc)

    # Boundary checking
    if not (0 <= new_state[0] < SIZE and
            0 <= new_state[1] < SIZE):
        return state, -1, cleaned

    # Obstacle penalty
    if new_state in OBSTACLES:
        return state, -1, cleaned

    reward = -0.1

    # Dirt cleaning reward
    if new_state in DIRT and new_state not in cleaned:
        reward = 1
        cleaned.add(new_state)

    return new_state, reward, cleaned


# Display grid
def display_grid(position, cleaned):
    print("\nRobot Environment")

    for r in range(SIZE):
        for c in range(SIZE):
            cell = (r, c)

            if cell == position:
                print(" R ", end="")
            elif cell in OBSTACLES:
                print(" X ", end="")
            elif cell in DIRT and cell not in cleaned:
                print(" D ", end="")
            elif cell in cleaned:
                print(" C ", end="")
            else:
                print(" . ", end="")

        print()


# Policy 1: Random Policy
def random_policy():
    return random.choice(list(ACTIONS.keys()))


# Policy 2: Greedy Policy
def greedy_policy(state, cleaned):
    available = []

    for action, (dr, dc) in ACTIONS.items():
        new_state = (state[0] + dr, state[1] + dc)

        if (0 <= new_state[0] < SIZE and
            0 <= new_state[1] < SIZE and
            new_state not in OBSTACLES):

            available.append((action, new_state))

    remaining_dirt = DIRT - cleaned

    if not remaining_dirt:
        return random_policy()

    # Choose action closest to remaining dirt
    best_action = None
    best_distance = float("inf")

    for action, next_state in available:
        distance = min(
            abs(next_state[0] - d[0]) +
            abs(next_state[1] - d[1])
            for d in remaining_dirt
        )

        if distance < best_distance:
            best_distance = distance
            best_action = action

    return best_action


# Simulate robot
def simulate(policy, policy_name, max_steps=100):
    state = START
    cleaned = set()
    total_reward = 0

    print("\n==============================")
    print(policy_name)
    print("==============================")

    display_grid(state, cleaned)

    for step_no in range(1, max_steps + 1):

        if len(cleaned) == len(DIRT):
            break

        if policy_name == "Random Policy":
            action = policy()
        else:
            action = policy(state, cleaned)

        state, reward, cleaned = step(state, action, cleaned)
        total_reward += reward

        print("\nStep:", step_no)
        print("Action:", action)
        print("Reward:", reward)

        display_grid(state, cleaned)

    print("\nTotal Reward:", total_reward)
    print("Dirt Cleaned:", len(cleaned), "/", len(DIRT))
    print("Total Steps:", step_no)


# Run both policies
simulate(random_policy, "Random Policy")
simulate(greedy_policy, "Greedy Policy")
