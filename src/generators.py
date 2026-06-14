"""

"""

# ------------ Random generation of populations ------
#
from collections.abc import Callable
import numpy as np



def classic_random_variate(pdf: type[Callable], n: int, x_min: float, x_max: float) -> np.ndarray:
    """
    Create random numbers according to an arbitrary PDF
    Uses the rejection method for generating random numbers derived from an arbitrary   
    probability distribution. For reference, see Bevington's book, page 84. Based on  
    rejection*.py.
    Usage:  
    >>> classic_random_variate(pdf, n, x_min, x_max)
    where  

    n : desired number of random values
    xmin, xmax : range of random numbers desired
    pdf : probability distribution function from which you want to generate random numbers
    **kwargs : keyword arguments passed to pdf function

    Returns:
    the sequence (ran,ntrials) where  
    ran : array of shape N with the random variates that follow the input P  
    ntrials : number of trials the code needed to achieve N  
   
    Here is the algorithm:  
    - generate x' in the desired range  
    - generate y' between Pmin and Pmax (Pmax is the maximal value of your pdf)  
    - if y'<P(x') accept x', otherwise reject  
    - repeat until desired number is achieved  
   
    Rodrigo Nemmen  
    Nov. 2011  

    """
    x = np.linspace(x_min, x_max, 10000)
    y = pdf(x)
    pmin = y.min()
    pmax = y.max()
    naccept = 0
    ntrial = 0
    ran = []
    while naccept < n:
        x = np.random.uniform(x_min, x_max)
        y = np.random.uniform(pmin, pmax)
        if y <= pdf(x):
            ran.append(x)
            naccept = naccept + 1
            #  print pdf(x)
            ntrial = ntrial + 1

    ran = np.asarray(ran)
    return ran


def random_variate(pdf: type[Callable], n: int, x_min: float, x_max:float) -> np.ndarray:
    """
    numpy optimization of classic_random_variate

    This works in only one dimension
    This version is 100 to 1000 times faster than classic_random_variate for reasonable sized samples

    Parameters
    ----------
    n: int
        number of returned random values
    x_min: float
    x_max: float
        range of random numbers desired
    pdf : probability density function to sample

    Returns
    -------
        np.array with the values

    """

    grid = 10000
    x = np.linspace(x_min, x_max, grid)
    y = pdf(x)
    pmin = y.min()
    pmax = y.max()

    m = (n + 10) // 10  # Experimenting with the optimal chunk
    ran = np.array([])

    while ran.size < n:  # Making m random numbers per iteration until n are accepted

        xs = np.random.uniform(x_min, x_max, m)
        ys = np.random.uniform(pmin, pmax, m)
        ran = np.append(ran, xs[ys <= pdf(xs)])  # the pdf(X) evaluation is the slow part

    return ran[:n]  # making sure that only n values are returned


def num_inverse_transform(pdf: type[Callable], n: int, x_min: float, x_max: float, accuracy: float=1e-6) -> np.ndarray:
    """
    Numerical version of the inverse transform sampling algorithm.

    It works by first creating a numerical cumulative density function (CDF) of the probability density function (PDF)
    in a vey dense grid. After, it creates uniformly distributed random points between 0 and the maximum of the CDF.
    Afterward, using some numpy tricks, it maps these values to the CDF to obtain the values.

    This version is very fast, but it hasn't been tested for accuracy for all possible PDFs

    Parameters
    ----------
    pdf : probability density function to sample
    n : number of returned random values
    x_min : lower limit of random values
    x_max : upper limit of random values
    accuracy : accuracy to sample the pdf

    Returns
    -------
    np.array with the values
    """
    while n > 10/accuracy:  # to get a decently fined grid in case large samples are requested
        accuracy = accuracy / 100

    xs = np.linspace(x_min, x_max, int(1/accuracy))
    ys = np.cumsum(pdf(xs))
    y_max = np.max(ys)
    y_rand = np.random.uniform(low=0, high=y_max, size=n)

    # Good tricks here
    idx = np.searchsorted(ys, y_rand)
    idx = np.clip(idx, 1, len(ys) - 1)
    left_vals = ys[idx - 1]
    right_vals = ys[idx]
    left_diff = np.abs(y_rand - left_vals)
    right_diff = np.abs(y_rand - right_vals)

    closest_indices = np.where(left_diff < right_diff, idx - 1, idx)

    return xs[closest_indices]


def cheb_inverse_transform(pdf: type[Callable], n:int , x_min:float, x_max: float, guess=0) -> np.ndarray:
    """
    General inverse transform sampling algorithm using Chebyshev polynomial approximation to the CDF

    It works by integrating the PDF to build the CDF and then normalizes it. Then it generates random n values between 0 and 1.
    It subtracts each of these values from the CDF and uses scipy.optimize.root to find the root (i.e. x value where it intercepts
    with zero). It returns these values.

    It is comparatively very slow because it needs n iterations to find the root, which is also slow.

    Parameters
    ----------
    pdf: probability density function to sample
    n: number of returned random values
    x_min: lower limit of random values
    x_max: upper limit of random values
    guess: initial guess of random values

    Returns
    -------
    np.ndarray
    """
    from astromodels.inverse_transform import sample

    return sample(pdf=pdf, n=n, x_min=x_min, x_max=x_max, guess=guess)


def real_inverse_transform(inv_cdf, n: int, x_min: float, x_max: float):
    """
    Inverse transform sampling algorithm. Ideally if one knows the inverse CDF one can feed it here.
    Parameters
    ----------
    inv_cdf
    n
    x_min
    x_max

    Returns
    -------

    """
    return NotImplementedError


def metropolis_sampler(pdf: type[Callable], n: int, x_min: float, x_max: float) -> np.ndarray:
    """
    This is a version of a metropolis sampler, taken from here
    https://stackoverflow.com/questions/51050658/how-to-generate-random-numbers-with-predefined-probability-distribution

    and adapted to a single function. Still needs ways to add different proposals

    Depending on the characteristics of the distribution it can be slower than or comparable in speed to
    classic_random_variate

    Parameters
    ----------
    n : int
    x_min : float
    x_max : float
    pdf : probability density function

    Returns
    -------
    np.ndarray

    """
    x = (x_max - x_min) / 2  # start somewhere
    delta_x = (x_max - x_min) / 10
    results = np.zeros(n)
    i = 0
    while i < n:
        trial = np.random.uniform(x - delta_x, x + delta_x)
        acceptance = pdf(trial) / pdf(x)
        if (np.random.uniform() < acceptance) and (x_min < trial < x_max):
            results[i] = trial
            x = trial
            i = i + 1

    return results


def metropolis_numpy(pdf: type[Callable], n: int, x_min: float, x_max: float) -> np.ndarray:
    """
    Attempt to implement a numpy version of the metropolis sampler.

    This function is still HIGHLY UNSTABLE and need to be tested against more complicated distributions

    Issue is, it needs enough walks to sample the PDF and this can be done reliably only for high n
    It is also very sensitive to the walk step delta_x.

    Still, it is about 50 times faster than the classical metropolis_sampler.

    Parameters
    ----------
    n : int
    x_min : float
    x_max : float
    pdf : probability density function

    Returns
    -------
    np.ndarray
    """

    n_grid = 10000  # this should also be a parameter
    xx = np.linspace(x_min, x_max, n_grid)  # start with n_grid fixed points as a guess
    delta_x =  (x_max - x_min) / 10   # steps , generally somewhat big steps work better. It should be a parameter
    results = np.array([])

    while results.size < n:

        trials = xx  + np.random.uniform( -delta_x , delta_x, size = n_grid)  # creates n_grid random points
        acceptance = pdf(trials) / pdf(xx)   # acceptance criteria
        randoms = np.random.uniform(size = n_grid)    # random numbers between 0 and 1

        idx = np.where(randoms < acceptance)[0]   # indexes where criteria is satisfied
        subset  = trials[idx]   # get the values where criteria is satisfied
        subset = subset[(subset > x_min) & (subset < x_max)]
        results = np.append(results, subset)  # append to the original array.
        xx[idx] = trials[idx]  # Go for another run

    return results[:n]  # just return n values


def random_variate2D(pdf: type[Callable], n, x_min, x_max, y_min, y_max) -> np.ndarray:
    """
    trying a 2D implementation
    """
    grid = 10000
    x = np.linspace(x_min, x_max, grid)
    y = np.linspace(y_min, y_max, grid)
    z = pdf(x, y)
    pmin = z.min()
    pmax = z.max()
    m = (n + 10) // 10  # Experimenting with the optimal chunk
    xran = np.array([])
    yran = np.array([])
    while xran.size < n:
        X = np.random.uniform(x_min, x_max, m)
        Y = np.random.uniform(x_min, x_max, m)
        Z = np.random.uniform(pmin, pmax, m)
        prob = pdf(X, Y)
        xs, ys = X[Z <= prob], Y[Z <= prob]

        xran = np.append(xran, xs)
        yran = np.append(yran, ys)

    return np.array([xran[:n], yran[:n]])


def metropolis_hastings2D(target_density, size=500000):
    """

    Usage:

    mod = Sersic2D(amplitude = 1, r_eff = 25, n=4, x_0=50, y_0=50,
               ellip=.5, theta=-1)

    samples = metropolis_hastings2D(mod, size=40000)
    plt.hexbin(samples[:,0], samples[:,1], cmap='rainbow', vmax=100)

    """
    burnin_size = 10000
    size += burnin_size
    x0 = np.array([[0, 0]])
    xt = x0
    samples = []
    for i in range(size):
        xt_candidate = np.array([np.random.multivariate_normal(xt[0], np.eye(2))])
        accept_prob = (target_density(xt_candidate)) / (target_density(xt))
        if np.random.uniform(0, 1) < accept_prob:
            xt = xt_candidate
        samples.append(xt)
    samples = np.array(samples[burnin_size:])
    samples = np.reshape(samples, [samples.shape[0], 2])

    return samples