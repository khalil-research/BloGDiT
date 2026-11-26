from argparse import BooleanOptionalAction

from .ams import SELECTION_STRATEGIES


def add_args(parser):

    parser.add_argument("--batch-size", type=int, default=512, required=False)
    parser.add_argument("--epochs", type=int, default=5000, required=False)
    parser.add_argument("--dropout", type=float, default=0.1, required=False)
    parser.add_argument("--optimizer", type=str, choices=["RMSprop", "Adam", "AdamW"],
                        default="AdamW", required=False)
    parser.add_argument("--learning-rate", type=float, default=0.0001, required=False)
    parser.add_argument("--subset-embed", action=BooleanOptionalAction, default=True)
    parser.add_argument("--head-count", type=int, default=3, required=False)
    parser.add_argument("--layer-count", type=int, default=7, required=False)
    parser.add_argument("--hidden-size", type=int, default=128, required=False)
    parser.add_argument("--ape-dim", type=int, default=2, choices=[0, 1, 2], required=False)
    parser.add_argument("--no-train", action="store_true",
                        help="if present, skip training and do analysis, assuming the model is already trained",
                        required=False)
    parser.add_argument("--rpe", type=str, choices=["learned", "mask", "no"], default="mask",
                        help="if present use binary constrain graph as rpe for the attention", required=False)
    parser.add_argument("--gumbel", action=BooleanOptionalAction, default=False,
                        help="use Gumbel-softmax for decoding (default: softmax)")
    parser.add_argument("--tau", type=float, default=0.1, help="(gumbel)softmax temperature")
    parser.add_argument("--use-wandb", action="store_true")

    parser.add_argument("--diffusion-steps", type=int, default=1, required=False)
    parser.add_argument("--noise-schedule", type=str, choices=["constant", "linear", "log"],
                        default="constant")
    parser.add_argument("--time-embedding", type=str, default="sine", choices=["sine", "token"])
    parser.add_argument("--subset-ratio", type=float, default=1, required=False,
                        help="target fraction of variables to update each step")
    parser.add_argument("--subset-schedule", type=str, choices=["constant", "linear", "log"],
                        default="constant")
    parser.add_argument("--subset-annealed", type=float, default=-1,
                        help="if subset schedule is not constant, then anneal to this number")
    parser.add_argument("--selection-strategy", type=str, default="random",
                        choices=SELECTION_STRATEGIES)

    parser.add_argument("--inter-energy", action="store_true")

    parser.add_argument(
        "--loss-objective",
        choices=("full", "no-entropy", "energy-only"),
        default="full",
    )

    parser.add_argument("--init-scale", type=float, default=1, help="how spiky should initial logits be?")

    parser.add_argument("--break-early", action="store_true")
    parser.add_argument("--save-sol", action="store_true")
    parser.add_argument("--multistart", type=int, default=1, help="how many multi-start per instance")
    parser.add_argument("--runid", type=int, default=-1)
    parser.add_argument("--inference-steps", type=int, default=2000)
    parser.add_argument("--init-ratio", type=float, default=0.5, help="only for binary problems, how many variables should start as 1?")
    return parser
