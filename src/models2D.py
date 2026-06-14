"""
Aditional 2D models
"""

import numpy as np

from astropy import units as u
from astropy.units import Quantity, UnitsError
from astropy.utils.decorators import deprecated
from astropy.modeling.core import (Fittable1DModel, Fittable2DModel,
                                   ModelDefinitionError)

from astropy.modeling.parameters import Parameter, InputParameterError
from astropy.modeling.utils import ellipse_extent

from dataclasses import dataclass

TWOPI = 2 * np.pi
FLOAT_EPSILON = float(np.finfo(np.float32).tiny)
GAUSSIAN_SIGMA_TO_FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0))



@dataclass
class Model2D:
    """
        Class representing a 2D model
        Intended to be inherited by other models
        Implement here dunder methods to no repeat them
     """

    def evaluate(self, x, y):
        pass

    def __call__(self, x, y):
        """Make the instance callable. This method is invoked when object(value) is called."""
        return self.evaluate(x)




@dataclass
class Gaussian2D(Model2D):
    """Two dimensional Gaussian function
    Parameters
    ----------
    amplitude : float
        Amplitude of the Gaussian.
    x_mean : float
        Mean of the Gaussian in x.
    y_mean : float
        Mean of the Gaussian in y.
    x_stddev : float
        Standard deviation of the Gaussian in x before rotating by theta.
    y_stddev : float
        Standard deviation of the Gaussian in y before rotating by theta.
    theta : float
            Rotation angle in radians
    """

    amplitude: float  = 1
    x_mean: float  = 0
    y_mean: float = 0
    x_stddev: float = 1
    y_stddev: float = 1
    theta: float = 0


    def evaluate(self, x, y) -> float | np.ndarray:

        amplitude = self.amplitude
        x_mean = self.x_mean
        y_mean = self.y_mean
        x_stddev = self.x_stddev
        y_stddev = self.y_stddev
        theta = self.theta

        cost2 = np.cos(theta) ** 2
        sint2 = np.sin(theta) ** 2
        sin2t = np.sin(2. * theta)
        xstd2 = x_stddev ** 2
        ystd2 = y_stddev ** 2
        xdiff = x - x_mean
        ydiff = y - y_mean
        a = 0.5 * ((cost2 / xstd2) + (sint2 / ystd2))
        b = 0.5 * ((sin2t / xstd2) - (sin2t / ystd2))
        c = 0.5 * ((sint2 / xstd2) + (cost2 / ystd2))

        return amplitude * np.exp(-((a * xdiff**2) + (b * xdiff * ydiff) + (c * ydiff ** 2)))


class Sersic2D(Fittable2DModel):
    r"""
    Two dimensional Sersic surface brightness profile.

    Parameters
    ----------
    amplitude : float
        Surface brightness at r_eff.
    r_eff : float
        Effective (half-light) radius
    n : float
        Sersic Index.
    x_0 : float, optional
        x position of the center.
    y_0 : float, optional
        y position of the center.
    ellip : float, optional
        Ellipticity.
    theta : float, optional
        Rotation angle in radians, counterclockwise from
        the positive x-axis.

    See Also
    --------
    Gaussian2D, Moffat2D

    Notes
    -----
    Model formula:

    .. math::

        I(x,y) = I(r) = I_e\exp\left\{-b_n\left[\left(\frac{r}{r_{e}}\right)^{(1/n)}-1\right]\right\}

    The constant :math:`b_n` is defined such that :math:`r_e` contains half the total
    luminosity, and can be solved for numerically.

    .. math::

        \Gamma(2n) = 2\gamma (b_n,2n)

    Examples
    --------
    .. plot::
        :include-source:

        import numpy as np
        from astropy.modeling.models import Sersic2D
        import matplotlib.pyplot as plt

        x,y = np.meshgrid(np.arange(100), np.arange(100))

        mod = Sersic2D(amplitude = 1, r_eff = 25, n=4, x_0=50, y_0=50,
                       ellip=.5, theta=-1)
        img = mod(x, y)
        log_img = np.log10(img)


        plt.figure()
        plt.imshow(log_img, origin='lower', interpolation='nearest',
                   vmin=-1, vmax=2)
        plt.xlabel('x')
        plt.ylabel('y')
        cbar = plt.colorbar()
        cbar.set_label('Log Brightness', rotation=270, labelpad=25)
        cbar.set_ticks([-1, 0, 1, 2], update_ticks=True)
        plt.show()

    References
    ----------
    .. [1] http://ned.ipac.caltech.edu/level5/March05/Graham/Graham2.html
    """

    amplitude = Parameter(default=1)
    r_eff = Parameter(default=1)
    n = Parameter(default=4)
    x_0 = Parameter(default=0)
    y_0 = Parameter(default=0)
    ellip = Parameter(default=0)
    theta = Parameter(default=0)
    _gammaincinv = None

    @classmethod
    def evaluate(cls, x, y, amplitude, r_eff, n, x_0, y_0, ellip, theta):
        """Two dimensional Sersic profile function."""

        if cls._gammaincinv is None:
            try:
                from scipy.special import gammaincinv
                cls._gammaincinv = gammaincinv
            except ValueError:
                raise ImportError('Sersic2D model requires scipy > 0.11.')

        bn = cls._gammaincinv(2. * n, 0.5)
        a, b = r_eff, (1 - ellip) * r_eff
        cos_theta, sin_theta = np.cos(theta), np.sin(theta)
        x_maj = (x - x_0) * cos_theta + (y - y_0) * sin_theta
        x_min = -(x - x_0) * sin_theta + (y - y_0) * cos_theta
        z = np.sqrt((x_maj / a) ** 2 + (x_min / b) ** 2)

        return amplitude * np.exp(-bn * (z ** (1 / n) - 1))


    @property
    def input_units(self):
        if self.x_0.unit is None:
            return None
        else:
            return {'x': self.x_0.unit,
                    'y': self.y_0.unit}

    def _parameter_units_for_data_units(self, inputs_unit, outputs_unit):
        # Note that here we need to make sure that x and y are in the same
        # units otherwise this can lead to issues since rotation is not well
        # defined.
        if inputs_unit['x'] != inputs_unit['y']:
            raise UnitsError("Units of 'x' and 'y' inputs should match")
        return {'x_0': inputs_unit['x'],
                'y_0': inputs_unit['x'],
                'r_eff': inputs_unit['x'],
                'theta': u.rad,
                'amplitude': outputs_unit['z']}

# ------------------ END --------------------------------------------------------


class Exponential2D(Sersic2D):
    r"""
    Two dimensional exponential profile. Appropiate for disk galaxies using a scale radius rd

    Parameters
    ----------
    amplitude : float
        Surface brightness at r_eff.
    r_d : float
        Effective (half-light) radius
    x_0 : float, optional
        x position of the center.
    y_0 : float, optional
        y position of the center.
    ellip : float, optional
        Ellipticity.
    theta : float, optional
        Rotation angle in radians, counterclockwise from
        the positive x-axis.

    """
    amplitude = Parameter(default=1)
    r_d = Parameter(default=1)
    x_0 = Parameter(default=0)
    y_0 = Parameter(default=0)
    ellip = Parameter(default=0)
    theta = Parameter(default=0)

    def __init__(self, amplitude=amplitude.default, r_d=r_d.default,
                 x_0=x_0.default, y_0=y_0.default, ellip=ellip.default, theta=theta.default):

        r_eff = 1.678 * r_d
        super().__init__(self, amplitude=amplitude, r_eff=r_eff, n=1, x_0=x_0, y_0=y_0,
                         ellip=ellip, theta=theta)


class VelField(Fittable2DModel):
    r"""
        Two dimensional Velocity Field following arctan approximation

        Parameters
        ----------

        ellip : float, u.Quantity
            Ellipticity on the sky

        theta : float, u.Quantity
            Position angle of the major axis wrt to north (=up) measured counterclockwise,
        vmax : float, u.Quantity
            Constant rotation velocity for R>>rd,

        r_eff : float
            scale length of galaxy (assumed to be turnover radius)

        x0 : float, optional
            x position of the center.
        y0 : float, optional
            y position of the center.

        q : float, optional
            Disk thickness
        """
    vmax = Parameter(default=100)
    r_eff = Parameter(default=1)

    ellip = Parameter(default=0)    # maximum ellipticity 1 - q,  make tests
    theta = Parameter(default=0)

    x_0 = Parameter(default=0)
    y_0 = Parameter(default=0)

    q = Parameter(default=0.2)

    @staticmethod
    def evaluate(x, y, vmax, r_eff,  ellip, theta, x_0, y_0, q):
        """
        Two dimensional velocity field, arctan approximation

        """
        if isinstance(theta, u.Quantity) is False:
            theta = theta * u.deg

        r_d = r_eff  # For now,  for n=1  r_eff = 1.678 * r_d
        theta = (-theta).to(u.rad)
        # get inclination from ellipticity
        incl = np.arccos(np.sqrt(((1 - ellip) ** 2 - q ** 2) / (1 - q ** 2)))

        r = ((x - x_0) ** 2 + (y - y_0) ** 2) ** 0.5

        #   azimuthal angle in the plane of the galaxy = cos(theta) = cost
        cost = (-(x - x_0) * np.sin(theta) + (y - y_0) * np.cos(theta)) / (r + 0.00001)
        vrot = vmax*2 / np.pi*np.arctan(r/r_d)         #arctan model

        return vrot * np.sin(incl) * cost

    @property
    def input_units(self):
        if self.x_0.unit is None:
            return None
        else:
            return {'x': self.x_0.unit,
                    'y': self.y_0.unit}

    def _parameter_units_for_data_units(self, inputs_unit, outputs_unit):
        # Note that here we need to make sure that x and y are in the same
        # units otherwise this can lead to issues since rotation is not well
        # defined.
        if inputs_unit['x'] != inputs_unit['y']:
            raise UnitsError("Units of 'x' and 'y' inputs should match")
        return {'x_0': inputs_unit['x'],
                'y_0': inputs_unit['x'],
                'r_eff': inputs_unit['x'],
                'phi': u.deg,
                'vrot': outputs_unit['z']}


class DispersionField(Fittable2DModel):

    r"""
        Two dimensional Velocity Dispersion
        This follows a broken power law as in Veale et al. 2017

        .. math:: \sigma(R)=\sigma_0 2^{\gamma_1-\gamma_2} (\frac{R}{R_b})^{\gamma_1}(1+\frac{R}{R_b}^{\gamma_2-\gamma_1}

        where
        :math:`\sigma_0` is the velocity dispersion
        :math:`\gamma_1`  and math:`\gamma_2` are the inner and outer power slopes. Set to -0.04 and -0.42 as
        default values
        :math:`R_b` is the break radius, set to :math:`R_b = R_{eff}` for simplicity


        Parameters
        ----------

        incl : float, u.Quantity
            Inclination  between the normal to the galaxy plane and the line-of-sight,

        phi : float, u.Quantity
            Position angle of the major axis wrt to north (=up) measured counterclockwise,
        sigma : float, u.Quantity
            velocity dispersion

        r_eff : float
            scale length of galaxy (assumed to be turnover radius) it will be used as sigma

        x0 : float, optional
            x position of the center.
        y0 : float, optional
            y position of the center.

        e_in : float, optional
            inner power law slope

        e_out : float, optional
            outer power law slope

        """
   # incl = Parameter(default=45)
    ellip = Parameter(default=0)
    theta = Parameter(default=0)
    sigma = Parameter(default=100)
    r_eff = Parameter(default=1)
    x_0 = Parameter(default=0)
    y_0 = Parameter(default=0)
    e_in = Parameter(default=-0.0)
    e_out = Parameter(default=-0.5)

    @staticmethod
    def evaluate(x, y, ellip, theta, sigma, r_eff, x_0, y_0, e_in, e_out):
        """
        evaluation

        """

        if isinstance(theta, u.Quantity) is False:
            theta = theta * u.deg

        theta = theta.to(u.rad)

        a, b = r_eff, (1 - ellip) * r_eff
        cos_theta, sin_theta = np.cos(theta), np.sin(theta)
        x_maj = (x - x_0) * sin_theta + (y - y_0) * cos_theta + 0.1
        x_min = -(x - x_0) * cos_theta + (y - y_0) * sin_theta + 0.1  # to avoid inf values
        z = np.sqrt((x_maj / a) ** 2 + (x_min / b) ** 2)
        result = sigma * 2**(e_in - e_out) * z**e_in * (1 + z)**(e_out - e_in)

        return result

    @property
    def input_units(self):
        if self.x_0.unit is None:
            return None
        else:
            return {'x': self.x_0.unit,
                    'y': self.y_0.unit}

    def _parameter_units_for_data_units(self, inputs_unit, outputs_unit):
        # Note that here we need to make sure that x and y are in the same
        # units otherwise this can lead to issues since rotation is not well
        # defined.
        if inputs_unit['x'] != inputs_unit['y']:
            raise UnitsError("Units of 'x' and 'y' inputs should match")
        return {'x_0': inputs_unit['x'],
                'y_0': inputs_unit['x'],
                'r_eff': inputs_unit['x'],
                'phi': u.deg,
                'sigma': outputs_unit['z']}




class Nuker2D(Fittable2DModel):
    pass


class EdgeOn2D(Fittable2DModel):
    pass


class KingProfile2D(Fittable2DModel):
    pass


class NFW2D(Fittable2DModel):
    pass


class Beta2D(Fittable2DModel):
    pass



class KinProfile2D(Fittable1DModel):
    """
    Projected (surface density) analytic King Model.


    Parameters
    ----------
    amplitude : float
        Amplitude or scaling factor.
    r_core : float
        Core radius (f(r_c) ~ 0.5 f_0)
    r_tide : float
        Tidal radius.


    Notes
    -----

    This model approximates a King model with an analytic function. The derivation of this
    equation can be found in King '62 (equation 14). This is just an approximation of the
    full model and the parameters derived from this model should be taken with caution.
    It usually works for models with a concentration (c = log10(r_t/r_c) paramter < 2.

    Model formula:


    References
    ----------
    .. [1] http://articles.adsabs.harvard.edu/pdf/1962AJ.....67..471K
    """

    amplitude = Parameter(default=1, bounds=(FLOAT_EPSILON, None))
    r_core = Parameter(default=1, bounds=(FLOAT_EPSILON, None))
    r_tide = Parameter(default=2, bounds=(FLOAT_EPSILON, None))
    x_0 = Parameter(default=0)
    y_0 = Parameter(default=0)
    ellip = Parameter(default=0)
    theta = Parameter(default=0)

    @property
    def concentration(self):
        """Concentration parameter of the king model"""
        return np.log10(np.abs(self.r_tide/self.r_core))

    @staticmethod
    def evaluate(x, y, amplitude, r_core, r_tide, x_0, y_0, ellip, theta):
        """
        Analytic King model function.
        """
        a_core, b_core = r_core, (1 - ellip)*r_core
        a_tide, b_tide = r_tide, (1 - ellip)*r_tide
        cos_theta, sin_theta = np.cos(theta), np.sin(theta)
        x_maj = (x - x_0) * cos_theta + (y - y_0) * sin_theta
        x_min = -(x - x_0) * sin_theta + (y - y_0) * cos_theta
        z = np.sqrt((x_maj / a_core)**2 + (x_min / b_core)**2)

        result = amplitude * r_core**2 * (1/np.sqrt(z**2 + r_core**2) -
                                          1/np.sqrt(r_tide**2 + r_core**2))**2

        #result = amplitude * r_core ** 2 * (1/np.sqrt(x ** 2 + r_core ** 2) -
        #                                    1/np.sqrt(r_tide ** 2 + r_core ** 2)) ** 2

        # Set invalid r values to 0
        z_tide = np.sqrt((x_maj/a_tide)**2 + (x_min/b_tide)**2)
        bounds = (z >= z_tide)
        result[bounds] = result[bounds] * 0.

        return result


    @property
    def bounding_box(self):
        """
        Tuple defining the default ``bounding_box`` limits.

        The model is not defined for r > r_tide.

        ``(r_low, r_high)``
        """

        return 0 * self.r_tide, 1 * self.r_tide

    @property
    def input_units(self):
        if self.r_core.unit is None:
            return None
        else:
            return {'x': self.r_core.unit,
                    'y': self.r_core.unit}

    def _parameter_units_for_data_units(self, inputs_unit, outputs_unit):
        return {'x0': inputs_unit['x'],
                'y0': inputs_unit['x'],
                'r_core': inputs_unit['x'],
                'r_tide': inputs_unit['x'],
                'theta': u.rad,
                'amplitude': outputs_unit['z']}





class VelFieldCourteau(Fittable2DModel):
    r"""
    Two dimensional Velocity Field following Courteau 1997.

    Parameters
    ----------

    incl : float, u.Quantity
        Inclination inclination between the normal to the galaxy plane and the line-of-sight,

    phi : float, u.Quantity
        Position angle of the major axis wrt to north (=up) measured counterclockwise,
    vmax : float
        Constant rotation velocity for R>>rd,

    r_d : float
        scale length of galaxy (assumed to be turnover radius)

    x0 : float, optional
        x position of the center.
    y0 : float, optional
        y position of the center.
    """
    incl = Parameter(default=45)
    phi = Parameter(default=0)
    vmax = Parameter(default=100)
    r_d = Parameter(default=1)
    x0 = Parameter(default=0)
    y0 = Parameter(default=0)
    v0 = Parameter(default=0)
    alpha = Parameter(default=5)

    @classmethod
    def evaluate(cls, x, y, incl, phi, vmax, r_d, x0, y0, v0, alpha):
        """
        TODO: Be consistent with Sersic2D
        (x,y) kartesian sky coordinates,
        (x0,y0) kartesian sky coordiantes of rotation centre of galaxy,
        V0 velocity of centre wrt observer,
        incl inclination angle between the normal to the galaxy plane and the line-of-sight,
        phi position angle of the major axis wrt to north (=up) measured counterclockwise,
        Vmax constant rotation for R>>rd,
        rd scale length of galaxy (assumed to be turnover radius)
        """
        if isinstance(incl, u.Quantity) is False:
            incl = incl*u.deg
        if isinstance(phi, u.Quantity) is False:
            phi = phi*u.deg

        phi = phi.to(u.rad)
        incl = incl.to(u.rad)
        r = ((x - x0)**2 + (y - y0)**2)**0.5
        #   azimuthal angle in the plane of the galaxy = cos(theta) = cost
        cost = (-(x - x0) * np.sin(phi) + (y - y0) * np.cos(phi)) / (r + 0.00001)

        vrot = vmax*r / (r**alpha + r_d**alpha)**(1/alpha)

        return v0 + vrot * np.sin(incl) * cost

    @property
    def input_units(self):
        if self.x0.unit is None:
            return None
        else:
            return {'x': self.x0.unit,
                    'y': self.y0.unit}

    def _parameter_units_for_data_units(self, inputs_unit, outputs_unit):
        # Note that here we need to make sure that x and y are in the same
        # units otherwise this can lead to issues since rotation is not well
        # defined.
        if inputs_unit['x'] != inputs_unit['y']:
            raise UnitsError("Units of 'x' and 'y' inputs should match")
        return {'x0': inputs_unit['x'],
                'y0': inputs_unit['x'],
                'r_d': inputs_unit['x'],
                'phi': u.deg,
                'amplitude': outputs_unit['z']}


class VelFieldArctan(Fittable2DModel):
    r"""
        Two dimensional Velocity Field following arctan approximation

        Parameters
        ----------

        incl : float, u.Quantity
            Inclination inclination between the normal to the galaxy plane and the line-of-sight,

        phi : float, u.Quantity
            Position angle of the major axis wrt to north (=up) measured counterclockwise,
        vmax : float
            Constant rotation velocity for R>>rd,

        r_d : float
            scale length of galaxy (assumed to be turnover radius)

        x0 : float, optional
            x position of the center.
        y0 : float, optional
            y position of the center.
        """
    incl = Parameter(default=45)
    phi = Parameter(default=0)
    vmax = Parameter(default=100)
    r_d = Parameter(default=1)
    x0 = Parameter(default=0)
    y0 = Parameter(default=0)
    v0 = Parameter(default=0)

    @classmethod
    def evaluate(cls, x, y, incl, phi, vmax, r_d, x0, y0, v0):
        """
        TODO: Be consistent with Sersic2D
        (x,y) kartesian sky coordinates,
        (x0,y0) kartesian sky coordiantes of rotation centre of galaxy,
        V0 velocity of centre wrt observer,
        incl inclination angle between the normal to the galaxy plane and the line-of-sight,
        phi position angle of the major axis wrt to north (=up) measured counterclockwise,
        Vmax constant rotation for R>>rd,
        rd scale length of galaxy (assumed to be turnover radius)
        """
        if isinstance(incl, u.Quantity) is False:
            incl = incl * u.deg
        if isinstance(phi, u.Quantity) is False:
            phi = phi * u.deg

        phi = phi.to(u.rad)
        incl = incl.to(u.rad)
        r = ((x - x0) ** 2 + (y - y0) ** 2) ** 0.5
        #   azimuthal angle in the plane of the galaxy = cos(theta) = cost
        cost = (-(x - x0) * np.sin(phi) + (y - y0) * np.cos(phi)) / (r + 0.00001)

        vrot = vmax*2/np.pi*np.arctan(r/r_d)         #arctan model

        return v0 + vrot * np.sin(incl) * cost

    @property
    def input_units(self):
        if self.x0.unit is None:
            return None
        else:
            return {'x': self.x0.unit,
                    'y': self.y0.unit}

    def _parameter_units_for_data_units(self, inputs_unit, outputs_unit):
        # Note that here we need to make sure that x and y are in the same
        # units otherwise this can lead to issues since rotation is not well
        # defined.
        if inputs_unit['x'] != inputs_unit['y']:
            raise UnitsError("Units of 'x' and 'y' inputs should match")
        return {'x0': inputs_unit['x'],
                'y0': inputs_unit['x'],
                'r_d': inputs_unit['x'],
                'phi': u.deg,
                'amplitude': outputs_unit['z']}


class VelField2DFreeman(Fittable2DModel):
    """
    See Appendix A of Wisnioski 2015 for a description of the model
    including velocity dispersion components
    """
    pass











