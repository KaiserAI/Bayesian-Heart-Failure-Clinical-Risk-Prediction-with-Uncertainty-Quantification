import numpy as np
from scipy.stats import norm, laplace, t


class BayesianLogisticRegression:
    """Clase base con la lógica MCMC (Metropolis-Hastings)."""

    def __init__(self, iterations=5000, proposal_width=0.1):
        self.iterations = iterations
        self.proposal_width = proposal_width
        self.samples = None
        self.w_mean = None

    def _sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def _log_likelihood(self, w, X, y):
        z = np.dot(X, w)
        return np.sum(y * z - np.logaddexp(0, z))

    def _log_prior(self, w):
        # Método base (placeholder), debe ser sobreescrito
        return 0.0

    def _metropolis_hastings(self, X, y, initial_w):
        w = initial_w
        #samples = [w]
        samples = []
        current_ll = self._log_likelihood(w, X, y)
        current_prior = self._log_prior(w)

        for _ in range(self.iterations):
            w_new = w + np.random.normal(scale=self.proposal_width, size=w.shape)

            new_ll = self._log_likelihood(w_new, X, y)
            new_prior = self._log_prior(w_new)

            # Ratio de aceptación en logaritmo
            log_acceptance = (new_ll + new_prior) - (current_ll + current_prior)

            if np.log(np.random.rand()) < log_acceptance:
                w = w_new
                current_ll = new_ll
                current_prior = new_prior

            samples.append(w)

        return np.array(samples)

    def fit(self, X, y):
        initial_w = np.zeros(X.shape[1])
        self.samples = self._metropolis_hastings(X, y, initial_w)

        # Burn-in del 20%
        burn_in = int(self.iterations * 0.2)
        self.w_mean = np.mean(self.samples[burn_in:], axis=0)

        return self.samples, self.w_mean

    def predict_proba(self, X):
        if self.w_mean is None:
            raise Exception("El modelo no ha sido entrenado.")
        z = np.dot(X, self.w_mean)
        return self._sigmoid(z)

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)


class HybridLogisticRegression(BayesianLogisticRegression):
    """
    Extensión que permite configurar priors específicos por variable
    (Normal, Laplace, Student) mediante un diccionario.
    """

    def __init__(self, iterations, proposal_width, prior_config):
        super().__init__(iterations, proposal_width)
        self.prior_config = prior_config

    def _log_prior(self, w):
        log_prob_sum = 0.0

        # Iteramos cada peso según su configuración
        for i in range(len(w)):
            p_type, p_sigma = self.prior_config.get(i, ("normal", 1.0))
            val = w[i]

            if p_type == "normal":
                log_prob_sum += norm.logpdf(val, loc=0, scale=p_sigma)
            elif p_type == "laplace":
                log_prob_sum += laplace.logpdf(val, loc=0, scale=p_sigma)
            elif p_type == "student":
                log_prob_sum += t.logpdf(val, df=3, loc=0, scale=p_sigma)

        return log_prob_sum
