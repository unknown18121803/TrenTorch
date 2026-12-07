import numpy as np


def expectation(values, probabilities):
    """
    values: 1D array-like, the outcomes a discrete random variable X can take
    probabilities: 1D array-like, P(X = values[i]) for each i

    Returns:
        E[X], as a float, from Theory.
    """
    # TODO: Implement E[X] = sum(x_i * P(x_i)) from Theory.
    values_np = np.asarray(values)
    probabilities_np = np.asarray(probabilities)
    E = np.sum(values_np*probabilities_np)
    return E


def variance(values, probabilities):
    """
    values, probabilities: same as `expectation`

    Returns:
        Var(X) = E[(X - E[X])^2], as a float, from Theory.
    """
    # TODO: Implement Var(X) using `expectation`, from Theory.
    values_np = np.asarray(values)
    E = expectation(values, probabilities)
    Var = expectation((values_np-E)**2, probabilities)
    return Var
    

def pmf_covariance(x_values, y_values, joint_probabilities):
    """
    x_values: 1D array-like, the outcomes X can take
    y_values: 1D array-like, the outcomes Y can take
    joint_probabilities: 2D array-like, joint_probabilities[i, j] =
        P(X=x_values[i], Y=y_values[j])

    Returns:
        Cov(X, Y) = E[(X - E[X])(Y - E[Y])], as a float, from Theory.
    """
    # TODO: Implement Cov(X, Y) from Theory, using the joint distribution's
    # own marginals for E[X] and E[Y].
    x_values_np = np.asarray(x_values)
    y_values_np = np.asarray(y_values)
    joint_probabilities_np = np.asarray(joint_probabilities)
    E_x = expectation(x_values, np.sum(joint_probabilities, axis=1))
    E_y = expectation(y_values, np.sum(joint_probabilities, axis=0))
    Cov = expectation((x_values-E_x).reshape(-1,1)*(y_values-E_y), joint_probabilities)
    return Cov

def sample_mean(x: np.ndarray) -> float:
    """
    The sample mean estimates a distribution's expectation E[X]:
    simply the average of the observed values.
    """
    mean = np.mean(x)
    return mean


def sample_variance(x: np.ndarray, ddof: int = 0) -> float:
    """
    The sample variance estimates a distribution's Var(X). `ddof`
    ("delta degrees of freedom") controls the divisor: ddof=0 divides
    by n (the biased/population estimator), ddof=1 divides by n-1
    (Bessel's correction, the unbiased estimator). See Theory for why
    the distinction matters.
    """
    mean = sample_mean(x)
    n = np.size(x)
    var = np.sum((x-mean)**2)/(n-ddof)
    return var


def covariance(x: np.ndarray, y: np.ndarray, ddof: int = 0) -> float:
    """
    Covariance measures whether x and y tend to move together (positive),
    move oppositely (negative), or show no consistent relationship
    (near zero):

        cov(x, y) = (1/(n - ddof)) * sum((x_i - mean(x)) * (y_i - mean(y)))

    Same ddof convention 05-expectation-covariance's sample_variance uses
    (in fact, covariance(x, x, ddof) is exactly sample_variance(x, ddof)).
    """
    mean_x = sample_mean(x)
    mean_y = sample_mean(y)
    n = np.size(x)
    cov = (np.sum((x-mean_x) * (y-mean_y)))/(n-ddof)
    return cov


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    """
    Correlation rescales covariance into a unitless number in [-1, 1],
    by dividing out each variable's own spread:

        corr(x, y) = cov(x, y) / (std(x) * std(y))
    """
    corr = covariance(x,y)/(np.std(x)*np.std(y))
    return corr
