import argparse
from pathlib import Path

import torch
import wandb
from torch import optim

from blogdit.ams import get_selection_strategy
from blogdit.analysis import run_analysis_mis
from blogdit.criterion import CustomMISAccuracy, IndependentSetLoss
from blogdit.csptask import MISTask
from blogdit.diffusion_trainer_latent import (
    LatentDiffusionTrainer,
    LatentDiffusionTrainerFull,
    LatentDiffusionTrainerNoEntropy,
)
from blogdit.model import (
    DiffusionConsFormer,
    LatentConsFormer,
    MultiHeadAttentionFast,
    TimeDependentDiffusionConsformer,
)
from blogdit.noise import GaussianVENoise
from blogdit.utils import add_args


if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


def parse_args():
    parser = argparse.ArgumentParser(description="BloGDiT training for MIS")
    parser.add_argument("--vertices", type=int, default=264, choices=[264, 1200], help="MIS benchmark graph size")
    parser.add_argument("--lambda-c", type=float, default=1.1, help="Weight for MIS constraint violations")
    parser.add_argument("--lambda-o", type=float, default=1.0, help="Weight for MIS objective reward term")

    parser.add_argument("--loss", type=str, choices=["ABSE"],
                        help="Penalty-based self-supervised loss", default="ABSE", required=False)

    parser.add_argument("--eval-datasets", nargs="+", choices=["small", "large"], default=["small", "large"])
    parser.add_argument("--eval-batch-size", type=int, default=4,
                        help="Number of MIS instances evaluated together before multistart replication")
    parser.add_argument("--output-dir", type=Path,
                        help="Write result CSVs here and checkpoints in its saved_models subdirectory")
    parser.add_argument("--sequential-test", action="store_true",
                        help="evaluate one graph per batch before multistart replication")
    parser = add_args(parser)
    parser.set_defaults(ape_dim=1)
    return parser.parse_args()


def main(*, data_dir=Path("data"), checkpoint_dir=None, result_filename=None):
    args = parse_args()
    results_dir = args.output_dir if args.output_dir is not None else Path("results")
    if checkpoint_dir is None:
        checkpoint_dir = args.output_dir / "saved_models" if args.output_dir is not None else Path("saved_models")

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
    loss_function_name = args.loss
    num_epochs = args.epochs
    learning_rate = args.learning_rate
    optimizer_name = args.optimizer
    batch_size = args.batch_size
    use_wandb = args.use_wandb
    loss_objective = args.loss_objective


    loss_func = IndependentSetLoss(lambda_c=args.lambda_c, lambda_o=args.lambda_o)
    accuracy_func = CustomMISAccuracy()

    task_name = "MIS"
    task = MISTask(loss_function=loss_func, accuracy_function=accuracy_func)

    if vertices_count == 264:
        inputs_path_train = data_dir / "mis/RB_iid_small_train.pt"
        inputs_path_test = data_dir / "mis/RB_iid_small_test.pt"
    elif vertices_count == 1200:
        inputs_path_train = data_dir / "mis/RB_iid_large_train.pt"
        inputs_path_test = data_dir / "mis/RB_iid_large_test.pt"
    else:
        raise ValueError("Unsupported vertices count")

    train_loader, test_loader = task.get_data_loaders(inputs_path_train, inputs_path_test, batch_size, vertices_count)

    subset_threshold = subset_ratio
    use_constraint_graph = True

    selection_strategy = get_selection_strategy(selection_strategy_name, loss_func, use_constraint_graph)

    if subset_schedule == "constant":
        assert subset_annealed == subset_ratio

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
    model_name = f"{task_name}{vertices_count}-{args.lambda_c}-{args.lambda_o}-{loss_function_name}-" + specs

    if use_wandb:
        wandb.init(
            project="CompSamp",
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

    model = Solver(
        attention=MultiHeadAttentionFast,
        input_size=input_size,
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
        subset_threshold=1 - subset_threshold,
        subset_embed=subset_embed,
        subset_schedule=subset_schedule,
        subset_annealed=subset_annealed,
        selection_strategy=selection_strategy,
        init_ratio=init_ratio,
        init_scale=init_scale,
    )

    optimizer_funcs = {"AdamW": optim.AdamW, "RMSprop": optim.RMSprop, "Adam": optim.Adam}
    optimizer = optimizer_funcs[optimizer_name](model.parameters(), lr=learning_rate)

    noise_dist = GaussianVENoise(name="GaussianVE", num_steps=diffusion_steps, schedule=noise_schedule)

    diffusion_trainer = Trainer(
        model,
        device,
        train_loader,
        test_loader,
        test_loader,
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
        checkpoint_dir=checkpoint_dir,
    )

    if not args.no_train:
        if diffusion_steps == 1 and subset_schedule != "constant":
            diffusion_trainer.model.subset_schedule = "random"
        diffusion_trainer.train()

    inference_steps = args.inference_steps
    sequential_test = args.sequential_test
    multistart = args.multistart

    if diffusion_steps == 1 and subset_schedule != "constant":
        diffusion_trainer.model.subset_schedule = subset_schedule
        diffusion_trainer.sampler.diffusion_steps = inference_steps
        diffusion_trainer.model.max_steps = inference_steps


    checkpoint_path = checkpoint_dir / f"{model_name}_final.pt"
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    diffusion_trainer.model.load_state_dict(state_dict)

    run_analysis_mis(diffusion_trainer, sequential=sequential_test, inference_steps=inference_steps,
                     multistart=multistart, datasets=args.eval_datasets, eval_batch_size=args.eval_batch_size,
                     results_dir=results_dir, data_dir=data_dir, result_filename=result_filename)


if __name__ == "__main__":
    main()
