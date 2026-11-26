import argparse

import torch
import wandb
from torch import optim

from blogdit.ams import get_selection_strategy
from blogdit.analysis import run_analysis_sudoku
from blogdit.criterion import CustomSudokuAccuracy, SudokuSquaredCountLoss
from blogdit.csptask import SudokuTask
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
    parser = argparse.ArgumentParser(allow_abbrev=False, description="parsing input arguments", prog='PROG', usage='%(prog)s [options]')


    parser.add_argument("--data-range", type=str, choices=["39_50", "47_64", "47_64_small"],
                        #  39_50 corresponds to the SATNet dataset, 47_64 corresponds to the RRN dataset
                        help="training set range of missing values from sudoku board", default="39_50", required=False)
    parser.add_argument("--eval-datasets", nargs="+", choices=["39_50", "47_64"], default=["39_50", "47_64"])
    parser.add_argument("--checkpoint-stage", choices=["best", "final"], default="best",
                        help="Which training checkpoint to evaluate")
    parser.add_argument("--sequential-test", action="store_true",
                        help="evaluate 100 puzzles per batch before multistart replication")
    parser = add_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()

    input_size = 9
    output_size = 9
    vocab_size = 9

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

    multistart = args.multistart
    run_id = args.runid
    num_epochs = args.epochs
    learning_rate = args.learning_rate
    optimizer_name = args.optimizer
    batch_size = args.batch_size
    use_wandb = args.use_wandb
    loss_objective = args.loss_objective

    optimizer_funcs = {"AdamW": optim.AdamW,
                       "RMSprop": optim.RMSprop,
                       "Adam": optim.Adam,
                       }

    data_range = args.data_range
    inputs_path_train = f"data/sudoku_{data_range}_train.pt"
    inputs_path_val = f"data/sudoku_{data_range}_test.pt"
    labels_path_train = f"data/labels_{data_range}_train.pt"
    labels_path_val = f"data/labels_{data_range}_test.pt"

    inputs_path_test = "data/sudoku_47_64_test.pt"
    labels_path_test = "data/labels_47_64_test.pt"

    loss_func = SudokuSquaredCountLoss()
    accuracy_func = CustomSudokuAccuracy()
    task = SudokuTask(loss_function=loss_func, accuracy_function=accuracy_func)
    train_loader, val_loader, test_loader = task.get_data_loaders(inputs_path_train, labels_path_train, inputs_path_val,
                                                                  labels_path_val, inputs_path_test, labels_path_test,
                                                                  batch_size)

    subset_threshold = subset_ratio
    use_constraint_graph = False
    selection_strategy = get_selection_strategy(selection_strategy_name, loss_func, use_constraint_graph)

    if subset_schedule == "constant":
        assert subset_annealed == subset_ratio

    init_str = f"{init_scale if init_scale != 1 else ''}{'init-' if init_scale != 1 else ''}"
    specs = (
        f"{loss_objective}-{diffusion_steps}steps-tokenizedz-{init_str}"
        f"GaussianVEnoise{noise_schedule}-timeembed{time_embedding}-{selection_strategy_name}"
        f"-subset{subset_ratio}{subset_schedule}{subset_annealed if subset_schedule != 'constant' else ''}"
        f"{'-ssembed' if subset_embed else '-nossembed'}-addmixer"
        f"{'-aggeng' if inter_energy else ''}-{'softmax' if no_gumbel else 'gumbel'}{tau}"
        f"-{rpe}rpe-{optimizer_name}-dropout{dropout}-embed{embedding_size}"
        f"-{head_count}h{num_layers}l-bs{batch_size}-lr{learning_rate}-ep{num_epochs}"
    )

    model_name = f"sudoku-{args.data_range}-" + specs

    if use_wandb:
        wandb.init(
            project="BloGDiT",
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
                             selection_strategy=selection_strategy,
                             init_scale=init_scale
                             )
    optimizer = optimizer_funcs[optimizer_name](model.parameters(), lr=learning_rate)

    noise_dist = GaussianVENoise(name="GaussianVE", num_steps=diffusion_steps, schedule=noise_schedule)

    diffusion_trainer = Trainer(model,
                                 device,
                                 train_loader,
                                 val_loader,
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
                                 )

    if not args.no_train:
        if diffusion_steps == 1 and subset_schedule != "constant":
            diffusion_trainer.model.subset_schedule = "random"
        diffusion_trainer.train()



    checkpoint_path = f"saved_models/{model_name}_{args.checkpoint_stage}.pt"
    print(f"Loading checkpoint: {checkpoint_path}")
    diffusion_trainer.model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    if args.checkpoint_stage == "final":
        diffusion_trainer.model_name = f"{model_name}_final"



    break_early = args.break_early
    save_sol = args.save_sol
    sequential_test = args.sequential_test

    test_iters = None
    inference_steps = args.inference_steps

    if diffusion_steps == 1 and subset_schedule != "constant":
        diffusion_trainer.model.subset_schedule = subset_schedule
        diffusion_trainer.sampler.diffusion_steps = inference_steps
        diffusion_trainer.model.max_steps = inference_steps

    if args.inference_steps == 2000:
        test_iters = [1, 2, 5, 10, 50, 100, 200, 300, 400, 500, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000]
        inference_steps = None


    datasets = args.eval_datasets
    run_analysis_sudoku(diffusion_trainer, device, test_iters=test_iters, datasets=datasets, sequential=sequential_test, multistart=multistart, run_id=run_id, break_early=break_early, save_sol=save_sol, inference_steps=inference_steps)



if __name__ == "__main__":
    main()
