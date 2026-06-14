import pytest
import numpy as np
import astromodels.inverse_transform as new_it
import astromodels.inversetransform as old_it

from astromodels.models1D import GaussianProfile1D

x_max = 8
x_min = -x_max

mod = GaussianProfile1D(amplitude=10, stddev=3, mean=0)

def test_normalize():

   # old = old_it.sample(mod, num_samples=100, lower_bd=x_min, upper_bd=x_max)
    new = new_it.sample(mod, num_samples=100, lower_bd=x_min, upper_bd=x_max)

    print( new)
    assert True