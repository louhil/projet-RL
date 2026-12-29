import numpy as np

class MDP:
    def __init__(self, P, g, alpha):
        self.P, self.g, self.alpha = np.asarray(P, float), np.asarray(g, float), alpha
        self.nA, self.nS, _ = self.P.shape
        assert self.g.shape == (self.nS, self.nA)
        assert 0 <= alpha < 1
        assert np.all(self.P >= 0) and np.allclose(self.P.sum(axis=2), 1)

    def q_values(self, J):
        return self.g + self.alpha * (self.P @ J).T          # (nS, nA)

    def bellman_operator(self, J):
        return self.q_values(J).min(axis=1)

    def greedy_policy(self, J):
        return self.q_values(J).argmin(axis=1)               # ex aequo : 1re action

    def policy_matrices(self, u):
        x = np.arange(self.nS)
        return self.P[u, x], self.g[x, u]

    def evaluate_policy(self, u):
        Pu, gu = self.policy_matrices(u)
        return np.linalg.solve(np.eye(self.nS) - self.alpha * Pu, gu)

    def value_iteration(self, tol=1e-10, max_iter=100_000):
        J = np.zeros(self.nS)
        for _ in range(max_iter):
            TJ = self.bellman_operator(J)
            # critère garantissant ||TJ - J*||_inf <= tol
            if np.max(np.abs(TJ - J)) <= tol * (1 - self.alpha) / max(self.alpha, 1e-12):
                return TJ
            J = TJ
        raise RuntimeError("value iteration n'a pas convergé")

    def policy_iteration(self, max_iter=1000):
        u = np.zeros(self.nS, dtype=int)
        x = np.arange(self.nS)
        for _ in range(max_iter):
            J = self.evaluate_policy(u)
            Q = self.q_values(J)
            better = Q.min(axis=1) < Q[x, u] - 1e-10
            if not better.any():
                return J, u
            u = np.where(better, Q.argmin(axis=1), u)
        raise RuntimeError("policy iteration n'a pas convergé")

    def occupancy_measure(self, u, nu):
        Pu, _ = self.policy_matrices(u)
        return (1 - self.alpha) * np.linalg.solve((np.eye(self.nS) - self.alpha * Pu).T, nu)