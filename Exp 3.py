
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# Available product prices
prices = [50, 70, 90, 110]

# Probability of purchase at each price
probabilities = [0.8, 0.6, 0.4, 0.2]

n_rounds = 1000
n_arms = len(prices)

# Epsilon-Greedy
def epsilon_greedy():
    counts = np.zeros(n_arms)
    rewards = np.zeros(n_arms)
    total_revenue = []

    for i in range(n_rounds):
        if np.random.random() < 0.1:
            arm = np.random.randint(n_arms)
        else:
            arm = np.argmax(rewards)

        sale = np.random.binomial(1, probabilities[arm])
        revenue = prices[arm] * sale

        counts[arm] += 1
        rewards[arm] += revenue / counts[arm]
        total_revenue.append(revenue)

    return np.cumsum(total_revenue)

# UCB Algorithm
def ucb():
    counts = np.zeros(n_arms)
    rewards = np.zeros(n_arms)
    total_revenue = []

    for i in range(n_rounds):
        if i < n_arms:
            arm = i
        else:
            confidence = rewards + np.sqrt(
                2 * np.log(i + 1) / counts
            )
            arm = np.argmax(confidence)

        sale = np.random.binomial(1, probabilities[arm])
        revenue = prices[arm] * sale

        counts[arm] += 1
        rewards[arm] += (revenue - rewards[arm]) / counts[arm]

        total_revenue.append(revenue)

    return np.cumsum(total_revenue)

# Thompson Sampling
def thompson_sampling():
    alpha = np.ones(n_arms)
    beta = np.ones(n_arms)
    total_revenue = []

    for i in range(n_rounds):
        samples = np.random.beta(alpha, beta)
        arm = np.argmax(samples * prices)

        sale = np.random.binomial(1, probabilities[arm])
        revenue = prices[arm] * sale

        if sale:
            alpha[arm] += 1
        else:
            beta[arm] += 1

        total_revenue.append(revenue)

    return np.cumsum(total_revenue)

# Run algorithms
eg = epsilon_greedy()
ucb_result = ucb()
ts = thompson_sampling()

# Display revenue
print("Epsilon-Greedy Revenue:", eg[-1])
print("UCB Revenue:", ucb_result[-1])
print("Thompson Sampling Revenue:", ts[-1])

# Plot comparison
plt.plot(eg, label="Epsilon-Greedy")
plt.plot(ucb_result, label="UCB")
plt.plot(ts, label="Thompson Sampling")

plt.xlabel("Pricing Decisions")
plt.ylabel("Cumulative Revenue")
plt.title("Dynamic Pricing Strategy Comparison")
plt.legend()
plt.grid()
plt.show()
