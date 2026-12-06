import numpy as np
import pytest

from geml.grammars.symbolic_regression import One, Plus, SafeDiv, make_var
from geml.regressors import GeneticProgrammingRegressor
from geneticengine.solutions.individual import ConcreteIndividual


@pytest.mark.parametrize("nested", [False, True])
def test_regressor_preserves_protected_division_when_fitted(nested):
    var = make_var(["x"])
    var.to_numpy = lambda self: "dataset[:, 0]"
    division = SafeDiv(var("x"), var("x"))
    phenotype = Plus(One(), division) if nested else division

    class FixedRegressor(GeneticProgrammingRegressor):
        def search(self, grammar, problem, random, budget, population_recorder):
            return [ConcreteIndividual(phenotype)]

    inputs = np.array([[-1.0], [0.0], [1.0]])
    expected = np.array([2.0, 1.0, 2.0] if nested else [1.0, 0.0, 1.0])

    regressor = FixedRegressor().fit(inputs, expected)

    np.testing.assert_array_equal(regressor.predict(inputs), expected)
    np.testing.assert_array_equal(regressor.get_best_solution().predict(inputs), expected)
