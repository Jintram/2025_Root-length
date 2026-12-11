
"""Helper for the command line runner (pipeline_go.py).

Code written by Claude Opus 5.5 (Anthropic), based on arafromtop/cli_helpers.py
from the 2026_MLeafs_arabidopsis-fromtop-ML repository.
"""

################################################################################
# %% Libraries

import ast

################################################################################
# %% Command line arguments


def get_cli_params(list_args):
    """Turn a list like ["--margin_left", "0.1", "--target_device", "cuda"] into a dict.

    Values are read as Python values (True, 0.1, "(0, 60)"); values that are not,
    such as paths or "cuda", stay text. A name without a value gives an error.
    """

    # Go over the pairs of names and values
    params = {}
    for arg_name, arg_value in zip(list_args[::2], list_args[1::2], strict=True):
        # arg_name, arg_value = "--margin_left", "0.1"  # debug
        param_name = arg_name.removeprefix("--")

        # Convert the value, keep it as text if it isn't a Python value
        try:
            param_value = ast.literal_eval(arg_value)
        except (ValueError, SyntaxError):
            param_value = arg_value

        # Collect it
        params[param_name] = param_value
        print(f"Set {param_name} = {param_value!r}")

    return params
