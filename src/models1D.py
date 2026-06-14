"""
Aditional 1D models

Need way to distinguish which model can be used as PDF and which cannot

Also, create inverse function methods wherever possible, which are to be checked by any generator that need them

"""

import numpy as np
from scipy.special import gammaincinv as sci_gammaincinv
from dataclasses import dataclass
from abc import ABC, abstractmethod

#TWOPI = 2 * np.pi
FLOAT_EPSILON = float(np.finfo(np.float32).tiny)
#GAUSSIAN_SIGMA_TO_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))


@dataclass
class Model1D(ABC):
    """
        Class representing a 1D model
        The use of dataclass is not necessary but useful for clarity
        Intended to be inherited by other models
        Implement here dunder methods to no repeat them in child classes
     """

    @abstractmethod
    def is_pdf(self)->bool:
        """
        method should be implemented as a property. Intention is to tell the generators whether the model can be used
        as a Probability Density Function (pdf) or not
        Returns
        -------
        boolean
        """
        pass

    @abstractmethod
    def evaluate(self, x):
        """
        This should evaluate the model
        Parameters
        ----------
        x

        Returns
        -------
        float or np.ndarray
        """
        pass


    def __call__(self, x):
        """Make the instance callable. This method is invoked when object(value) is called."""
        return self.evaluate(x)


@dataclass
class GaussianProfile1D(Model1D):

    amplitude: float = 1
    mean: float = 0
    stddev: float = 1

    @property
    def is_pdf(self):
        return True

    def evaluate(self, r : float | np.ndarray) -> float | np.ndarray:

        amplitude = self.amplitude
        mu = self.mean
        sigma = self.stddev

        result = amplitude * np.exp(-1 * (r - mu)**2 / (2*sigma**2)) / (2 * np.pi * sigma**2)**0.5

        return result

    @property
    def fwhm(self):
        return 2.0 * np.sqrt(2.0 * np.log(2.0))*self.stddev

    def cdf(self, r: float | np.ndarray) -> float | np.ndarray:
        """
        Cumulative distribution function

        if inverse CDF is not implemented, inverse transform can also be applied by using the general method found
        in inverse_transform, that is, shifting the CDF vertically and finding the root

        Parameters
        ----------
        r

        Returns
        -------
        """
        raise NotImplementedError

    def inv_cdf(self, r : float | np.ndarray):
        """
        Inverse Cumulative Distribution function
        Ideally all functions should have this to use in the inverse transform
        Parameters
        ----------
        r

        Returns
        -------

        """
        raise NotImplementedError

    def derivative(self):
        """
        Derivative of this model if known. Useful for fitting
        Returns
        -------

        """
        raise NotImplementedError


@dataclass
class KingProfile1D(Model1D):

    amplitude: float = 1
    r_core: float = 1
    r_tide: float = 1

    @property
    def is_pdf(self):
        return True

    def evaluate(self, r : float | np.ndarray) -> float | np.ndarray:
        amplitude, r_core, r_tide = self.amplitude,  self.r_core, self.r_tide

        result = amplitude * r_core ** 2 * (1/(r ** 2 + r_core ** 2)**0.5 -
                                            1/(r_tide ** 2 + r_core ** 2)**0.5) ** 2

        bounds = (r >= r_tide) | (r<0)          # Set invalid r values to 0
        result[bounds] = result[bounds] * 0.

        return result

    @property
    def concentration(self):
        """Concentration parameter of the king model"""
        return np.log10(np.abs(self.r_tide / self.r_core))



@dataclass
class Sersic1D:
    r"""
    One dimensional Sersic surface brightness profile.

    Parameters
    ----------
    amplitude : float
        Surface brightness at r_eff.
    r_eff : float
        Effective (half-light) radius
    n : float
        Sersic Index.

    See Also
    --------
    Gaussian1D, Moffat1D, Lorentz1D

    Notes
    -----
    Model formula:

    .. math::

        I(r)=I_e\exp\left\{-b_n\left[\left(\frac{r}{r_{e}}\right)^{(1/n)}-1\right]\right\}

    The constant :math:`b_n` is defined such that :math:`r_e` contains half the total
    luminosity, and can be solved for numerically.

    .. math::

        \Gamma(2n) = 2\gamma (b_n,2n)

    References
    ----------
    .. [1] http://ned.ipac.caltech.edu/level5/March05/Graham/Graham2.html
    """

    amplitude : float = 1
    r_eff : float = 1
    n : float = 4
    gammaincinv = None

    def __post_init__(self):
        if self.gammaincinv is None:
            self.gammaincinv = sci_gammaincinv

    @property
    def is_pdf(self):
        return True

    def evaluate(self, r: float | np.ndarray = 1) -> float | np.ndarray:
        r_eff, amplitude, n = self.r_eff, self.amplitude, self.n
        gammaincinv = self.gammaincinv

        return amplitude * np.exp(
            gammaincinv(2 * n, 0.5) * ((r / r_eff) ** (1 / n) - 1))


@dataclass
class NFW1D(Model1D):
    """
    Projected NFW profile
    """

    rho: float
    c: float
    r200: float

    @property
    def is_pdf(self):
        return True

    def evaluate(self, r) -> float | np.ndarray:  # Needs to raise Exceptions for r<0
        rho, c, r200 = self.rho,  self.c,  self.r200

        rs = r200 / c
        x = r / rs
        x = np.array(x)  #  make a numpy array in case the input is float
        fr = np.empty(x.shape)

        idx = np.where(x > 1)[0]
        fr[idx] = 1 - (2 / np.sqrt(x ** 2 - 1)) * np.atan(np.sqrt((x - 1) / (x + 1)))

        idx = np.where(x < 1)[0]
        fr[idx] = 1 - (2 / np.sqrt(1 - x ** 2)) * np.atanh(np.sqrt( (1 - x) / (x + 1) ) )

        idx = np.where(x == 1)[0]
        fr[idx] = 0

        if x.size == 1:  # ensure it returns a single number in case input is float
            x = x[0]
            fr = fr[0]

        return (2 * rho * rs / (x ** 2 - 1)) * fr


@dataclass
class LogNormal(Model1D):
    amplitude: float = 1
    sigma: float = 1
    mu: float = 0

    @property
    def is_pdf(self):
        return True

    def evaluate(self, x) -> float | np.ndarray:
        amplitude, sigma, mu = self.amplitude, self.sigma, self.mu

        left = amplitude / (x * sigma * (2*np.pi)**0.5)
        right = np.exp(-((np.log(x) - mu)**2) / (2 * sigma**2))

        return left * right




class BetaProfile(Model1D):
    pass


class ExponentialProfile1D(Model1D):
    pass


class RotCurve1D(Model1D):
    """
    Rotation curve 1D model arctan approximation. NOT a PDF!
    """
    vmax: float = 1
    r_d: float = 1

    @property
    def is_pdf(self):
        return False

    def evaluate(self, r):
        vmax, r_d = self.vmax, self.r_d
        return vmax*2 / np.pi*np.arctan(r/r_d)


class VelDisp1D(Model1D):
    """
    Velocity Dispersion Profile. NOT a PDF!
    This follows a broken power law as in Veale et al. 2017

    """
    sigma: float = 1
    e_in: float = 1
    e_out: float = 1

    @property
    def is_pdf(self):
        return False

    def evaluate(self, r):
        sigma, e_in, e_out = self.sigma, self.e_out, self.e_out
        sigma_profile = sigma * 2**(e_in - e_out) * r**e_in * (1 + r)**(e_out - e_in)
        return sigma_profile


@dataclass
class SchechterFunc(Model1D):
    """
    Schechter function in magnitudes
    """
    phi_star: float
    m_star: float
    alpha: float

    @property
    def is_pdf(self):
        return True

    def evaluate(self, mag: float):
        """Schechter luminosity function model function."""
        phi_star, m_star, alpha = self.phi_star, self.m_star, self.alpha
        factor = 10 ** (-0.4 * (mag - m_star))  # self._factor(mag, m_star)

        return 0.4 * np.log(10) * phi_star * factor ** (alpha + 1) * np.exp(-1*factor)




@dataclass
class PowerLaw1D(Model1D):
    """
        One dimensional power law model.

        Parameters
        ----------
        amplitude : float
            Model amplitude at the reference point
        x_0 : float
            Reference point
        alpha : float
            Power law index

        See Also
        --------
        BrokenPowerLaw1D, ExponentialCutoffPowerLaw1D, LogParabola1D

        Notes
        -----
        Model formula (with :math:`A` for ``amplitude`` and :math:`\\alpha` for ``alpha``):

            .. math:: f(x) = A (x / x_0) ^ {-\\alpha}

        """

    amplitude: float = 1
    x_0: float = 1
    alpha: float =1

    @property
    def is_pdf(self):
        return True

    def evaluate(self, x) -> float | np.ndarray:
        amplitude, x_0, alpha = self.amplitude, self.x_0, self.alpha
        return amplitude * (x / x_0)**(-alpha)
