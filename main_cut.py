import argparse

import torch
import wandb
from torch import optim

from blogdit.ams import get_selection_strategy
from blogdit.analysis import run_analysis_CUT_GSET
from blogdit.criterion import CustomCUTAccuracy, EdgeDotProductLoss
from blogdit.csptask import MaxCutTask
from blogdit.diffusion_trainer_latent import (
    LatentDiffusionTrainer,
    LatentDiffusionTrainerFull,
    LatentDiffusionTrainerNoEntropy,
)
from blogdit.model import (
    DiffusionConsFormer,
    LatentConsFormer,
    TimeDependentDiffusionConsformer,
)
from blogdit.noise import GaussianVENoise
from blogdit.utils import add_args


if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


def parse_args():
    parser = argparse.ArgumentParser(description="parsing input arguments", prog='PROG', usage='%(prog)s [options]')

    parser.add_argument("--vertices", type=int, default=50, choices=[50], help="training set graph size")
    parser.add_argument("--loss", type=str, choices=["ABSE"],
                        help="Penalty-based self-supervised loss", default="ABSE", required=False)



    parser.add_argument("--eval-datasets", nargs="+", choices=["in-distribution", "ood"],
                        default=["in-distribution", "ood"],
                        help="evaluate on held-out 50-vertex graphs, Gset graphs, or both")
    parser = add_args(parser)

    parser.set_defaults(ape_dim=1)
    return parser.parse_args()


def main():
    args = parse_args()

    vertices_count = args.vertices
    input_size = 2
    output_size = 2
    vocab_size = 2

    embedding_size = args.hidden_size
    tf_hidden_size = args.hidden_size
    expand_size = tf_hidden_size

    head_count = args.head_count
    dropout = args.dropout
    num_layers = args.layer_count
    subset_embed = args.subset_embed
    ape_dim = args.ape_dim
    rpe = args.rpe
    no_gumbel = not args.gumbel
    tau = args.tau

    diffusion_steps = args.diffusion_steps
    noise_schedule = args.noise_schedule
    time_embedding = args.time_embedding
    inter_energy = args.inter_energy
    subset_schedule = args.subset_schedule
    subset_annealed = args.subset_annealed
    subset_ratio = args.subset_ratio
    if subset_annealed == -1:
        subset_annealed = subset_ratio
    selection_strategy_name = args.selection_strategy
    init_scale = args.init_scale
    init_ratio = args.init_ratio

    multistart = args.multistart
    num_epochs = args.epochs
    learning_rate = args.learning_rate
    loss_function_name = args.loss
    optimizer_name = args.optimizer
    batch_size = args.batch_size
    use_wandb = args.use_wandb
    loss_objective = args.loss_objective


    optimizer_funcs = {"AdamW": optim.AdamW,
                       "RMSprop": optim.RMSprop,
                       "Adam": optim.Adam,
                       }

    init_str = f"{init_scale if init_scale != 1 else ''}{'initS-' if init_scale != 1 else ''}"f"{init_ratio if init_ratio != 0.5 else ''}{'initR-' if init_ratio != 0.5 else ''}"
    specs = (
        f"{loss_objective}-{diffusion_steps}steps-tokenizedz-{init_str}"
        f"GaussianVEnoise{noise_schedule}-timeembed{time_embedding}-{selection_strategy_name}"
        f"-subset{subset_ratio}{subset_schedule}{subset_annealed if subset_schedule != 'constant' else ''}"
        f"{'-ssembed' if subset_embed else '-nossembed'}-addmixer"
        f"{'-aggeng' if inter_energy else ''}-{'softmax' if no_gumbel else 'gumbel'}{tau}"
        f"-{rpe}rpe-{optimizer_name}-dropout{dropout}-embed{embedding_size}"
        f"-{head_count}h{num_layers}l-bs{batch_size}-lr{learning_rate}-ep{num_epochs}"
    )
    model_name = f"MAXCUT{vertices_count}-{loss_function_name}-" + specs

    inputs_path_train = f"data/maxcut/maxcut_50_train.pt"
    inputs_path_val = f"data/maxcut/maxcut_50_test.pt"

    loss_func = EdgeDotProductLoss()
    accuracy_func = CustomCUTAccuracy()
    task = MaxCutTask(loss_function=loss_func, accuracy_function=accuracy_func)
    train_loader, val_loader = task.get_data_loaders(inputs_path_train, inputs_path_val, batch_size, vertices_count)


    subset_threshold = subset_ratio
    use_constraint_graph = True
    selection_strategy = get_selection_strategy(selection_strategy_name, loss_func, use_constraint_graph)

    if subset_schedule == "constant":
        assert subset_annealed == subset_ratio

    if use_wandb:
        wandb.init(
            project="BloGDiT-CUT",
            name=model_name,
        )

    Solver = LatentConsFormer
    Trainer = LatentDiffusionTrainer
    if loss_objective == "no-entropy":
        Solver = DiffusionConsFormer
        Trainer = LatentDiffusionTrainerNoEntropy
    if loss_objective == "full":
        Solver = DiffusionConsFormer
        Trainer = LatentDiffusionTrainerFull
    if noise_schedule != "constant":
        Solver = TimeDependentDiffusionConsformer



    model = Solver(input_size=input_size,
                    embedding_size=embedding_size,
                    hidden_size=tf_hidden_size,
                    output_size=output_size,
                    num_heads=head_count,
                    expand_size=expand_size,
                    drop_out=dropout,
                    num_layers=num_layers,
                    vocab_size=vocab_size,
                    ape_dim=ape_dim,
                    rpe=rpe,
                    tau=tau,
                    no_gumbel=no_gumbel,
                    max_steps=diffusion_steps,
                    time_embed=time_embedding,
                    subset_threshold=1-subset_threshold,  # threshold is used to determine whether or not a variable is included, therefore need to be inverted if we want % of var
                    subset_embed=subset_embed,
                    subset_schedule=subset_schedule,
                    subset_annealed=subset_annealed,
                    selection_strategy=selection_strategy
                       )
    optimizer = optimizer_funcs[optimizer_name](model.parameters(), lr=learning_rate)

    noise_dist = GaussianVENoise(name="GaussianVE", num_steps=diffusion_steps, schedule=noise_schedule)

    diffusion_trainer = Trainer(model,
                                 device,
                                 train_loader,
                                 val_loader,
                                 val_loader,
                                 optimizer=optimizer,
                                 scheduler=None,
                                 noise_schedule=noise_schedule,
                                 noise_dist=noise_dist,
                                 csp_task=task,
                                 num_epochs=num_epochs,
                                 learning_rate=learning_rate,
                                 diffusion_steps=diffusion_steps,
                                 model_name=model_name,
                                 use_wandb=use_wandb,
                                 log_interval=10,
                                 inter_energy=inter_energy,
                                 )

    if not args.no_train:
        if diffusion_steps == 1 and subset_schedule != "constant":
            diffusion_trainer.model.subset_schedule = "random"
        diffusion_trainer.train()

    if diffusion_steps == 1 and subset_schedule != "constant":
        diffusion_trainer.model.subset_schedule = subset_schedule
        diffusion_trainer.sampler.diffusion_steps = 2000
        diffusion_trainer.model.max_steps = 2000

    diffusion_trainer.model.load_state_dict(torch.load(f"saved_models/{model_name}_best.pt", map_location=device, weights_only=True))

    if "in-distribution" in args.eval_datasets:
        _, _, mean_cut = diffusion_trainer.eval_one_epoch(
            inference_steps=args.inference_steps, loader=val_loader, mode="MaxCut-50 test",
        )
        print(f"MaxCut-50 mean cut size: {mean_cut:.4f}")
    if "ood" in args.eval_datasets:
        run_analysis_CUT_GSET(diffusion_trainer, multistart=multistart, runid=args.runid)


if __name__ == "__main__":
    main()
