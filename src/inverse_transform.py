"""Inverse transform sampling, for sampling from arbitrary probability density functions

taken from here: https://github.com/peterewills/itsample and modified by me

This method relies on finding the cumulative density distribution  (cdf) by integrating the probability density function (pdf)
Then instead of finding the inverse, it modifies the cdf by adding a random value (seed) and finding the root of that function.
The cdf is fitted with chebyshev polynomials.
To make sure that happens it normalizes de cdf so it goes between 0 and 1 and the random values added (in fact subtracted)
are also between 0 in 1. The root then  provides the random distribution

The slowest part is finding the root, it must be done for every number so for large numbers it takes a lot of time.
Maybe there is a faster/simpler root finding function out there? Another way to do this?

A possible faster way would be

- find the CDF via the integral and normalize it as below.
- evaluate it for a very dense grid to find the y values, maybe with input of the derivative to make it denser in fast changing
  regions
- through random values between 0 and 1 and find the closest x values.


"""
import collections.abc as c

import numpy as np
from scipy.integrate import quad
from scipy.optimize import root
from numpy.polynomial.chebyshev import chebfit, chebval, chebint
from dataclasses import dataclass
import math


# Functions to check if a numerical quadrature is convergent
def is_convergent(quadrature) -> bool:
    message = "The integral is probably divergent, or slowly convergent."
    if len(quadrature) > 3 and quadrature[3] == message:
        return False
    else:
        return True

@dataclass
class NormPDF:
    pdf: type[c.Callable]
    lower_bd: float = -np.inf
    upper_bd: float = np.inf
    vectorize: bool = True  # not needed

    def normalize(self, x):
        quadrature = quad(self.pdf, self.lower_bd, self.upper_bd, full_output=1)
        pdf_normed = self.pdf(x) / quadrature[0]
        return pdf_normed

    def __call__(self, x):
        self.normalize(x)


@dataclass
class GetCDF:
    pdf: type[c.Callable]
    lower_bd: float
    upper_bd: float
    seed: float = 0

    def cdf(self, x):
        pdf_norm = NormPDF(pdf=self.pdf, lower_bd=self.lower_bd, upper_bd=self.upper_bd)
        return quad(pdf_norm, self.lower_bd, x)[0]

    def __call__(self, x):
        return self.cdf(x) + self.seed



############################################
### CHEBYSHEV APPROXIMATION OF PDF & CDF ###
############################################

# This section follows the work of Olver & Townsend (2013), who suggest using
# Chebyshev polynomials to approximate the PDF. This allows for trivial
# construction of the CDF, as these polynomials can be integrated in closed
# form.


def _chebnodes(a, b, n):
    """Chebyshev nodes of rank n on interal [a,b]."""
    if not a < b:
        raise ValueError('Lower bound must be less than upper bound.')
    # replace iterator by vectorization
    idx = np.linspace(1, n, n)
    return 0.5 *  ((a + b) + (b - a) * np.cos((2 * idx - 1) * np.pi / (2 * n)))


def adaptive_chebfit(pdf, lower_bd, upper_bd, eps=10**(-15)):
    """Fit a chebyshev polynomial, increasing sampling rate until coefficient
    tail falls below provided tolerance.

    Parameters
    ----------
    pdf : function, float -> float
        The probability density function (not necessarily normalized). Must take
        floats or ints as input, and return floats as an output.
    lower_bd : float
        Lower bound of the support of the pdf. This parameter allows one to
        manually establish cutoffs for the density.
    upper_bd : float
        Upper bound of the support of the pdf.
    eps: float
        Error tolerance of Chebyshev polynomial fit of PDF.

    Returns
    -------
    x : array
        The nodes at which the polynomial interpolation takes place. These are
        adaptively chosen based on the provided tolerance.
    coeffs : array
        Coefficients in Chebyshev approximation of the PDF.

    Notes
    -----
    This fit defines the "error" as the magnitude of the tail of the Chebyshev
    coefficients. Computing the true error (i.e. discrepancy between the PDF and
    it's approximant) would be much slower, so we avoid it and use this rough
    approximation in its place.

    """
    i = 4
    error = eps + 1  # so that it runs the first time through
    while error > eps:    # See how to replace while loop with
        n = 2**i + 1
        x = _chebnodes(lower_bd, upper_bd, n)
        y = pdf(x)
        coeffs = chebfit(x, y, n - 1)
        error = np.max(np.abs(coeffs[-5:]))
        i += 1

    return x, coeffs



@dataclass
class ChebCDF:

    pdf: c.Callable
    lower_bd: float
    upper_bd: float
    seed:float = 0
    eps: float = 10 ** (-15)

    def cdf(self, x):
        xs, coeffs = adaptive_chebfit(self.pdf, self.lower_bd, self.upper_bd, self.eps)
        int_coeffs = chebint(coeffs)
        # offset and scale so that it goes from 0 to 1, i.e. is a true CDF.
        offset = chebval(self.lower_bd, int_coeffs)
        scale = chebval(self.upper_bd, int_coeffs) -  offset  #  chebval(self.lower_bd, int_coeffs)

        cdf =  (chebval(x, int_coeffs) - offset) / scale
        return cdf

    def __call__(self, x):
        return self.cdf(x) + self.seed



# Sample via root-finding on CDF

def sample(pdf: c.Callable, n: int, x_min: float, x_max: float, guess=0, chebyshev=True):
    """Sample from an arbitrary, unnormalized PDF.

    Parameters
    ----------
    pdf : function, float -> float
        The probability density function (not necessarily normalized). Must take
        floats or ints as input, and return floats as an output.
    n : int
        The number of samples to be generated.
    x_min : float
        Lower bound of the support of the pdf. This parameter allows one to
        manually establish cutoffs for the density.
    x_max : float
        Upper bound of the support of the pdf.
    guess : float or int
        Initial guess for the numerical solver to use when inverting the CDF.
    chebyshev: Boolean, optional (default=False)
        If True, then the CDF is approximated using Chebyshev polynomials.

    Returns
    -------
    samples : numpy array
        An array of samples from the provided PDF, with support between lower_bd
        and upper_bd.

    Notes
    -----
    For a unimodal distribution, the mode is a good choice for the parameter
    guess. Any number for which the CDF is not extremely close to 0 or 1 should
    be acceptable. If the cdf(guess) is near 1 or 0, then its derivative is near 0,
    and so the numerical root finder will be very slow to converge.

    This sampling technique is slow (~3 ms/sample for a unit normal with initial
    guess of 0), since we re-integrate to get the CDF at every iteration of the
    numerical root-finder. This is improved somewhat by using Chebyshev
    approximations of the CDF, but the sampling rate is still prohibitively slow
    for >100k samples.

    """
    seeds = np.random.uniform(0, 1, n)

    if chebyshev:
        cdf = ChebCDF(pdf, x_min, x_max)
    else:
        cdf = GetCDF(pdf, x_min, x_max )

    samples = np.empty(n)
    i = 0
    for seed in seeds:
        cdf.seed = -seed  # shifting the CDF
        soln = root(cdf, guess)
        samples[i] = soln.x[0]

    return samples


