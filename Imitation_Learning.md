# Key Methods in Imitation Learning

Behavioral Cloning (BC): A supervised learning approach where the agent learns a policy by directly mapping states to actions from expert demonstrations. It is simple to implement but can suffer from error accumulation due to distributional shift.
Inverse Reinforcement Learning (IRL): Infers the underlying reward function from expert behavior, allowing the agent to generalize beyond the observed demonstrations.
Generative Adversarial Imitation Learning (GAIL): Uses adversarial training to match the agent’s state-action distribution with that of the expert, enabling more robust learning.
DAgger (Dataset Aggregation): Addresses distributional shift by iteratively querying experts for actions in states the agent encounters during training.
IQ-Learn: A recent advancement that learns a single Q-function to implicitly represent both the reward and policy, avoiding adversarial training and achieving state-of-the-art performance in both offline and online settings.
