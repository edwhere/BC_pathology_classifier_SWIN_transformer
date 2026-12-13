""" Train a Swin Transformer classifier customized to process data where the number of
classes is N, which is different from the 1000 classes of ImageNet implementations.
"""


import os
import sys
import datetime as dt
import time
import socket
import argparse
import yaml
import torch
from torch.optim import Adam
from dataclasses import dataclass, asdict
from torch.utils.data import DataLoader

from swin.libs import constants as ct
from swin.libs import datahandler as dh
from swin.libs import model_builder as mb
from swin.libs.trainer import Trainer

@dataclass
class Parameters:
    root_dir: str
    output_dir: str
    train_dir: str
    valid_dir: str
    lrate: float
    epochs: int
    batch: int
    patience: int | None
    modsize: ct.MODEL_SIZE_TYPE
    gpu: bool


def parse_arguments():
    """ Parse command-line arguments. Return a Parameters object with the relevant arguments."""
    describe = "Train a Swin transformer for image classification"
    parser = argparse.ArgumentParser(description=describe)
    required = parser.add_argument_group("required arguments")

    help_r = "Path to a root data directory that contains folders for train, validation, and possibly test datasets "
    help_r += f"whose names must be {ct.TRAIN_DIR_NAME}, {ct.VALID_DIR_NAME} and {ct.TEST_DIR_NAME}. respectively. "
    help_r += "Each folder contains N subfolder, one per class. "
    help_r += "The subfolder names are the class labels and contain the images assigned to each class."
    required.add_argument('-r', '--root', help=help_r, type=str,
                          metavar='path/to/root/dir', required=True)

    help_o = "Path to output data directory that will contain results."
    required.add_argument('-o', '--output', help=help_o, type=str,
                          metavar='/path/to/output/dir', required=True)

    help_l = "Learning Rate. Default value is {}".format(ct.DEFAULT_LEARNING_RATE)
    parser.add_argument('-l', '--lrate', help=help_l, type=float, default=ct.DEFAULT_LEARNING_RATE)

    help_e = "Number of epochs. Default value is {}".format(ct.DEFAULT_EPOCHS)
    parser.add_argument('-e', '--epochs', help=help_e, type=int, default=ct.DEFAULT_EPOCHS)

    help_b = "Batch size. Default value is {}".format(ct.DEFAULT_BATCH_SIZE)
    parser.add_argument('-b', '--batch', help=help_b, type=int, default=ct.DEFAULT_BATCH_SIZE)

    help_g = "Flag that enables GPU usage"
    parser.add_argument('--gpu', help=help_g, action='store_true')

    help_p = "Patience value for early stopping, an integer larger than 0. "
    help_p += "Training does not use early stopping by default. "
    parser.add_argument('-p', '--patience', help=help_p, type=int, default=None)

    help_m = "Model size (str) selected from: {}. Default value is {}. "
    help_m = help_m.format(ct.MODEL_SIZE_OPTIONS, ct.DEFAULT_MODEL_SIZE)
    parser.add_argument('-m', '--model_size', help=help_m, type=ct.MODEL_SIZE_TYPE,
                        choices=ct.MODEL_SIZE_OPTIONS, default=ct.DEFAULT_MODEL_SIZE)

    args = parser.parse_args()

    assert os.path.isdir(args.root), "Unable to find directory {}".format(args.root)

    train_dir = os.path.join(args.root, ct.TRAIN_DIR_NAME)
    valid_dir = os.path.join(args.root, ct.VALID_DIR_NAME)

    assert os.path.isdir(train_dir), "Unable to find directory {}".format(train_dir)
    assert os.path.isdir(valid_dir), "Unable to find directory {}".format(valid_dir)

    assert 0.0 < args.lrate < 1.0, "Learning rate must be between 0 and 1"

    if args.patience is not None:
        assert args.patience >= 1, "Wrong patience value. Must be larger than 0"

    os.makedirs(args.output)

    params = Parameters(root_dir=args.root, output_dir=args.output, train_dir=train_dir, valid_dir=valid_dir,
                        lrate=args.lrate, epochs=args.epochs, batch=args.batch, patience=args.patience,
                        modsize=args.model_size, gpu=args.gpu)

    return params


def get_model_name(keyword=None, extension="pt"):
    """Get a unique model file name for PyTorch-based models."""
    prefix = ct.MODEL_FILE_PREFIX

    current = dt.datetime.now(dt.UTC)
    time_str = current.strftime("%Y%m%d_%H%M")
    if keyword is None:
        return prefix + time_str + "." + extension
    else:
        return prefix + keyword + "." + extension


def get_device() -> str:
    """Determine the target device for PyTorch operations and return the device identifier."""
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda:0"
    else:
        return "cpu"


def main():
    """Main operational sequence for training a classifier"""
    start_time = time.perf_counter()

    # get command-line parameters
    params = parse_arguments()

    print("List of user-defined parameters:")
    for key, value in asdict(params).items():
        print(f"   {key}:  {value}")
    print()

    # Define data load parameters
    load_params = {
        "batch_size": params.batch,
        "shuffle": ct.SHUFFLE_DATA,
        "num_workers": ct.NUM_WORKERS
    }

    trn_dataset = dh.LabeledData(root_dir=params.root_dir, subset='train')
    val_dataset = dh.LabeledData(root_dir=params.root_dir, subset='valid')

    # get image size
    if trn_dataset.is_color:
        h, w, c = trn_dataset.image_shape
        # If a png has 4 channels, set the number of channels to 3 because the alpha
        # channel is removed during upload
        c = 3 if c == 4 else c
    else:
        print("Current version of software works only with color images")
        sys.exit(1)

    # get label names
    labels = trn_dataset.label_names

    print("List of labels: ", labels)
    print()

    # configure dataloaders for training and validation data
    train_gen = DataLoader(trn_dataset, **load_params)
    valid_gen = DataLoader(val_dataset, **load_params)

    # Set up a model
    model = mb.adapted_swin_transformer(params.modsize, len(labels))

    # set up an optimizer
    optimizer = Adam(model.parameters(), lr=params.lrate)

    # Set up the device that runs training
    available_device = get_device()
    if available_device != 'cpu':
        device = available_device if params.gpu else 'cpu'
    else:
        device = 'cpu'

    # Set up a trainer object and perform training
    trainer = Trainer(model, optimizer, train_gen, valid_gen, device, patience=params.patience)
    trainer.fit(params.epochs)

    # save final model
    model_dir = os.path.join(params.output_dir, ct.NAME_MODEL_DIR)
    os.makedirs(model_dir)
    model_name = get_model_name()
    model_path = os.path.join(model_dir, model_name)
    torch.save(model.state_dict(), model_path)

    # save logs
    logs_path = os.path.join(params.output_dir, ct.NAME_LOGS_FILE)
    trainer.save_logs(logs_path)

    end_time = time.perf_counter()
    elapsed_time = int(end_time - start_time)


    # save additional context information about the model
    run_info = dict()
    run_info["model_family"] = ct.MODEL_FAMILY
    run_info["model_size"] = params.modsize
    run_info["model_name"] = model_name
    run_info["learning_rate"] = params.lrate
    run_info["epochs"] = params.epochs
    run_info["batch"] = params.batch
    run_info["runtime"] = elapsed_time
    run_info["host"] = socket.gethostname()
    run_info["image_shape"] = [int(h), int(w), int(c)]
    run_info["labels"] = list(labels)
    run_info["data_source"] = params.root_dir
    if params.patience:
        run_info["patience"] = params.patience

    run_info["optimizer"] = "adam"

    context_file = os.path.join(model_dir, ct.NAME_STATUS_FILE)
    with open(context_file, "w") as fh:
        yaml.safe_dump(run_info, fh, sort_keys=False)

    print("Finished training in {} seconds".format(elapsed_time))


if __name__ == "__main__":
    main()
