from __future__ import annotations

from typing import Annotated

from examples.progsys.utils import get_data, import_embedded
from geml.grammars.coding.classes import Number, Statement, XAssign
from geml.grammars.coding.conditions import (
    Equals,
    GreaterOrEqualThan,
    GreaterThan,
    Is,
    IsNot,
    LessOrEqualThan,
    LessThan,
    NotEquals,
)
from geml.grammars.coding.control_flow import IfThen, IfThenElse
from geml.grammars.coding.logical_ops import And, Or
from geml.grammars.coding.numbers import Abs, Literal, Max, Min, Mul, Plus, SafeDiv, Var
from geml.simplegp import SimpleGP
from geneticengine.grammar.grammar import extract_grammar
from geneticengine.grammar.metahandlers.vars import VarRange
from geneticengine.problems import SingleObjectiveProblem

# ===================================
# This is a simple example on how to use GeneticEngine to solve a GP problem.
# We define the tree structure of the representation and then we define the fitness function for our problem
# This Smallest example is a combinatorial optimization problem, given 4 integers, get the smallest of them.
# We used the Smallest dataset stored in examples/progsys/data folder
# Problem taken from the following paper: https://dl.acm.org/doi/abs/10.1145/2739480.2754769
# ===================================

FILE_NAME = "Smallest"
DATA_FILE_TRAIN = f"./examples/progsys/data/{FILE_NAME}/Train.txt"
DATA_FILE_TEST = f"./examples/progsys/data/{FILE_NAME}/Test.txt"

inval, outval = get_data(DATA_FILE_TRAIN, DATA_FILE_TEST)
imported = import_embedded(FILE_NAME)

vars = ["in0", "in1", "in2", "in3"]
variables = {}
for i, n in enumerate(vars):
    variables[n] = i

XAssign.__init__.__annotations__["value"] = Number
Var.__init__.__annotations__["name"] = Annotated[str, VarRange(vars)]
Var.feature_indices = variables  # type: ignore
g = extract_grammar(
    [
        Plus,
        Literal,
        Mul,
        SafeDiv,
        Max,
        Min,
        Abs,
        And,
        Or,
        Var,
        Equals,
        NotEquals,
        GreaterOrEqualThan,
        GreaterThan,
        LessOrEqualThan,
        LessThan,
        Is,
        IsNot,
        XAssign,
        IfThen,
        IfThenElse,  # , While
    ],
    Statement,
)
print(f"Grammar: {repr(g)}.")


def fitness_function(n: Statement):
    fitness, error, cases = imported.fitness(inval, outval, n.evaluate_lines())
    return fitness


def preprocess():
    return extract_grammar(
        [
            Plus,
            Literal,
            Mul,
            SafeDiv,
            Max,
            Min,
            Abs,
            And,
            Or,
            Var,
            Equals,
            NotEquals,
            GreaterOrEqualThan,
            GreaterThan,
            LessOrEqualThan,
            LessThan,
            Is,
            IsNot,
            XAssign,
            IfThen,
            IfThenElse,  # , While
        ],
        Statement,
    )


def evolve(g, seed, mode, representation="treebased"):
    SingleObjectiveProblem(
        minimize=True,
        fitness_function=fitness_function,
    )
    alg = SimpleGP(
        grammar=g,
        representation=representation,
        minimize=True,
        fitness_function=fitness_function,
        max_evaluations=10000,
        seed=seed,
        max_depth=10,
        population_size=50,
        crossover_probability=0.9,
    )
    ind = alg.search()[0]
    return ind.get_phenotype(), ind.get_fitness(alg.get_problem()), g


if __name__ == "__main__":
    g = preprocess()
    ind = evolve(g, 0, False)
    print(ind)
