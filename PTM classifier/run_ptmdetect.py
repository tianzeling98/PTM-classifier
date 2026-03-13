"""The command line entry point for PTM detect, Modify from the code of Casanovo"""
import datetime
import logging
import os
import sys
import click
import psutil
import pytorch_lightning as pl
import torch
import yaml

from data import ms_io
from denovo import model_runner

logger = logging.getLogger("ptmclassifier")

@click.command()
@click.option(
    "--mode",
    required=True,
    default="denovo",
    help="\b\nThe mode in which to run PTM prediction",
    type=click.Choice(["denovo", "train", "eval"]),
)
@click.option(
    "--model",
    help="The file name of the model weights (.ckpt file).",
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--pretrained",
    default=None,
    help="The file name of the pretrained model weights (.ckpt file). ",
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--peak_path",
    required=True,
    help="The file path with peak files for training",
)
@click.option(
    "--peak_path_val",
    help="The file path with peak files for validating",
)
@click.option(
    "--config",
    help="The file name of the configuration file with custom options. If not "
         "specified, a default configuration will be used.",
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--output",
    help="The base output file name to store logging (extension: .log)",
    type=click.Path(dir_okay=False),
)
@click.option(
    "--gpu",
    help="gpu",
    type=str,
)
@click.option(
    "--encoder_lr",
    default=None,
    help="encoder_lr",
    type=float,
)
@click.option(
    "--encoder_type",
    default=0,
    help="smile encoder type:0, 1, 2 and 3 (encoder type 2/3 are not working right now)",
    type=int,
)

def main(
        mode: str,
        model: str,
        pretrained: str,
        peak_path: str,
        peak_path_val: str,
        config: str,
        output: str,
        gpu: str,
        encoder_lr: float,
        encoder_type: int,
):
    if output is None:
        output = os.path.join(
            os.getcwd(),
            f"ptmdetecting_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}",
        )
    else:
        output = os.path.splitext(os.path.abspath(output))[0]
    os.makedirs(output[:-len(output.split("/")[-1])], exist_ok=True)
    
    # Configure logging.
    logging.captureWarnings(True)
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    log_formatter = logging.Formatter(
        "{asctime} {levelname} [{name}/{processName}] {module}.{funcName} : "
        "{message}",
        style="{",
    )
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(logging.DEBUG)
    console_handler.setFormatter(log_formatter)
    root.addHandler(console_handler)
    file_handler = logging.FileHandler(f"{output}.log")
    file_handler.setFormatter(log_formatter)
    root.addHandler(file_handler)
    # Disable dependency non-critical log messages.
    logging.getLogger("depthcharge").setLevel(logging.INFO)
    logging.getLogger("h5py").setLevel(logging.WARNING)
    logging.getLogger("numba").setLevel(logging.WARNING)
    logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)
    logging.getLogger("torch").setLevel(logging.WARNING)

    # Read parameters from the config file.
    if config is None:
        config = os.path.join(
            os.path.dirname(os.path.realpath(__file__)), "config.yaml"
        )
    config_fn = config
    with open(config) as f_in:
        config = yaml.safe_load(f_in)
    # Ensure that the config values have the correct type.
    config_types = dict(
        random_seed=int,
        n_peaks=int,
        min_mz=float,
        max_mz=float,
        min_intensity=float,
        remove_precursor_tol=float,
        max_charge=int,
        precursor_mass_tol=float,
        isotope_error_range=lambda min_max: (int(min_max[0]), int(min_max[1])),
        dim_model=int,
        n_head=int,
        dim_feedforward=int,
        n_layers=int,
        dropout=float,
        dim_intensity=int,
        max_length=int,
        n_log=int,
        warmup_iters=int,
        max_iters=int,
        learning_rate=float,
        weight_decay=float,
        train_batch_size=int,
        predict_batch_size=int,
        max_epochs=int,
        num_sanity_val_steps=int,
        train_from_scratch=bool,
        save_model=bool,
        model_save_folder_path=str,
        save_weights_only=bool,
        every_n_train_steps=int,
    )
    for k, t in config_types.items():
        try:
            if config[k] is not None:
                config[k] = t(config[k])
        except (TypeError, ValueError) as e:
            logger.error("Incorrect type for configuration value %s: %s", k, e)
            raise TypeError(f"Incorrect type for configuration value {k}: {e}")
    config["residues"] = {
        str(aa): float(mass) for aa, mass in config["residues"].items()
    }

    config["pretrained"] = pretrained
    config["gpu"] = gpu
    config["train_batch_size"] = config["train_batch_size"] // torch.cuda.device_count()
    config["model_save_folder_path"] = output[:-len(output.split("/")[-1])]
    if encoder_lr == None:
        config["encoder_lr"] = config["learning_rate"]
    else:
        config["encoder_lr"] = encoder_lr
    config["encoder_type"] = encoder_type
    os.makedirs(config["model_save_folder_path"], exist_ok=True)
    pl.utilities.seed.seed_everything(seed=config["random_seed"], workers=True)

    # Log the active configuration.
    logger.debug("mode = %s", mode)
    logger.debug("model = %s", model)
    logger.debug("peak_path = %s", peak_path)
    logger.debug("peak_path_val = %s", peak_path_val)
    logger.debug("config = %s", config_fn)
    logger.debug("output = %s", output)
    for key, value in config.items():
        logger.debug("%s = %s", str(key), str(value))

    if mode == "denovo":
        logger.info("Do inference with a trained model.")
        writer = ms_io.MztabWriter(f"{output}.mztab")
        writer.set_metadata(
            peak_path, config, model=model, config_filename=config_fn
        )
        model_runner.predict(peak_path, model, config, writer)
        writer.save()
    elif mode == "eval":
        logger.info("Evaluate a trained model.")
        model_runner.evaluate(peak_path, model, config)
    elif mode == "train":
        logger.info("Train the model.")
        model_runner.train(peak_path, peak_path_val, model, config)


if __name__ == "__main__":
    main()