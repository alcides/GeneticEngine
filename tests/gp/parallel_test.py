from contextlib import closing
from itertools import islice

from geneticengine.evaluation.parallel import ParallelEvaluator
from geneticengine.problems import InvalidFitnessException, SingleObjectiveProblem
from geneticengine.solutions.individual import ConcreteIndividual


class TestParallel:
    def test_parallel_evaluation_consumes_a_stream(self):
        evaluator = ParallelEvaluator(workers=2)

        def fitness(value: int):
            if value == 1:
                raise InvalidFitnessException()
            return value

        problem = SingleObjectiveProblem(fitness_function=fitness, minimize=True)
        individuals = (ConcreteIndividual(value) for value in [1, 2, 3, 4])

        evaluated = list(evaluator.evaluate(problem, individuals))

        assert [individual.get_phenotype() for individual in evaluated] == [2, 3, 4]
        assert evaluator.number_of_evaluations() == 4

    def test_parallel_evaluation_consumes_a_list_once(self):
        evaluator = ParallelEvaluator(workers=2)
        problem = SingleObjectiveProblem(fitness_function=lambda value: value, minimize=True)
        individuals = [ConcreteIndividual(value) for value in [1, 2, 3]]

        # Bound consumption so a regression fails instead of hanging the test.
        with closing(evaluator.evaluate(problem, individuals)) as stream:
            evaluated = list(islice(stream, len(individuals) + 1))

        assert [individual.get_phenotype() for individual in evaluated] == [1, 2, 3]
        assert evaluator.number_of_evaluations() == len(individuals)
