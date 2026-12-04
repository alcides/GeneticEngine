#!/bin/bash
export PYTHONPATH="${PYTHONPATH:+${PYTHONPATH}:}."

set -o errexit
set -o nounset
set -o pipefail
if [[ "${TRACE-0}" == "1" ]]; then
    set -o xtrace
fi

cd "$(dirname "$0")"

function run_example {
    printf 'Running %s...' "$1"
    if uv run --locked --no-dev python "$1" > /dev/null; then
        echo "(success)"
    else
        echo "(failed)"
        exit 111
    fi
}

# Should be somewhere else (maybe add to unit tests)
# run_example examples/simple_choice_of_choice.py

run_example examples/geml/classifier_example.py
run_example examples/geml/regressor_example.py

run_example examples/benchmarks/classification.py
run_example examples/benchmarks/classification_lexicase.py
run_example examples/benchmarks/domino.py
run_example examples/benchmarks/game_of_life_vectorial.py
run_example examples/benchmarks/ihtc.py
run_example examples/benchmarks/rdf_constraints.py
run_example examples/benchmarks/neuroevolution.py
run_example examples/benchmarks/mario_level.py
run_example examples/benchmarks/pymax.py
run_example examples/benchmarks/regression.py
run_example examples/benchmarks/regression_lexicase.py
run_example examples/benchmarks/santafe.py
run_example examples/benchmarks/string_match.py
run_example examples/benchmarks/vectorialgp.py

run_example examples/mathematical_programming/fixed_egyptian_fractions.py
run_example examples/mathematical_programming/rational_egyptian_fractions.py
run_example examples/mathematical_programming/reptend_fraction.py
run_example examples/mathematical_programming/incremented_reciprocal.py
run_example examples/mathematical_programming/pells_equation.py


run_example examples/progsys/Number_IO.py
run_example examples/progsys/Median.py
run_example examples/progsys/Smallest.py
run_example examples/progsys/Sum_of_Squares.py


# Other features

run_example examples/example.py
run_example examples/classification_unknown_length_objectives.py
run_example examples/binary.py
run_example examples/multi_target_lexicase.py
run_example examples/pcfg_example.py
run_example examples/recurrence.py
run_example examples/synthetic_grammar_example.py
run_example examples/tutorial_example.py
run_example examples/logging_example.py
