"""Run the packaged Friedkin–Johnsen benchmark or another compatible case."""

import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import random
import sys


ROOT = Path(__file__).resolve().parent
METHODS = ("FONSED", "SINDy_net", "E-SINDy_net", "TP-SINDy_net")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Install dependencies with python -m pip install -r requirements.txt.",
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data",
                        help="Directory containing manifest.csv, cache/, and graphs/.")
    parser.add_argument("--model", default="friedkin_johnsen")
    parser.add_argument("--config-id", type=int, default=21)
    parser.add_argument("--snr", choices=("clean", "60", "50", "40", "30", "20"), default="40")
    parser.add_argument("--seed", type=int, default=90001)
    parser.add_argument("--method", choices=(*METHODS, "all"), default="FONSED")
    args = parser.parse_args()

    sys.path.insert(0, str(ROOT / "code"))
    import full_comparison_engine as engine
    import numpy as np
    import pandas as pd
    import torch

    manifest = pd.read_csv(args.data_dir / "manifest.csv")
    cases = manifest.loc[(manifest["model"] == args.model) & (manifest["config_id"] == args.config_id)]
    if len(cases) != 1:
        parser.error("Expected exactly one matching model and config ID in manifest.csv.")
    case = cases.iloc[0].to_dict()

    os.environ["FONSED_RANDOM_SEED"] = str(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    engine.E.B.setup_libraries()

    context = engine.load_context(args.data_dir, case, args.seed, args.snr)
    held_out = context["masks"]["test"]
    methods = METHODS if args.method == "all" else (args.method,)
    results = {}
    for method in methods:
        with redirect_stdout(sys.stderr):
            if method == "FONSED":
                fit, prediction, _ = engine.fit_fonsed(context, args.model, args.seed)
            else:
                fit, prediction, _ = engine.fit_native(method, context, args.model, args.seed)
        coefficients = np.asarray(fit["coeffs"])
        indices = fit["active_indices"]
        results[method] = {
            "terms": {fit["term_names"][i]: float(coefficients[i]) for i in indices},
            "held_out_increment_rmse": (
                float(np.sqrt(np.mean((context["y"][held_out] - prediction[held_out]) ** 2)))
                if held_out.any() else None
            ),
        }
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
