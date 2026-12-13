"""Perform inference using a trained model """

import os
import yaml
import torch
import argparse
import numpy as np
import skimage.io
from typing import Dict, Tuple
from prettytable import PrettyTable

from swin.libs import model_builder as mb
from swin.libs import datahandler as dh
from swin.libs import constants as ct


IMAGE_EXTENSIONS = ["jpg", "jpeg", "png", "tif", "tiff"]


def parse_arguments() -> Dict:
    """Parse command-line arguments and return selected options"""

    parser = argparse.ArgumentParser(description="Perform inference using a trained model")
    required = parser.add_argument_group("required arguments")

    help_m = "Path to directory that contains trained model and context file. "
    help_m += "Trained model is a file with a .pt extension. The name of the context file is "
    help_m += ct.NAME_STATUS_FILE
    required.add_argument('-m', '--model_dir_path', help=help_m, type=str, required=True)

    help_i = "Path to a single image or to a directory containing images"
    required.add_argument('-i', '--input_path', help=help_i, type=str, required=True)

    help_g = "Flag that enables GPU usage"
    parser.add_argument('--gpu', help=help_g, action='store_true')

    help_s = "Path to CSV file that will store results. By default results are displayed on screen "
    help_s += "but not saved."
    parser.add_argument('-s', '--save_path', type=str, help=help_s, default=None)

    args = parser.parse_args()

    result = get_config_paths(args.input_path, args.model_dir_path, args.save_path)

    result["use_gpu"] = args.gpu

    return result


def get_config_paths(input_path: str, model_dir_path: str, saving_path: str) -> Dict:
    """Extract paths for images, model, and context. Raise an error if items do not exist. Return
    a dictionary with all the relevant paths
    """
    # Process model directory, extract context and model paths
    assert os.path.isdir(model_dir_path), "Unable to find a model directory at {}".format(model_dir_path)
    items = os.listdir(model_dir_path)
    if ct.NAME_STATUS_FILE not in items:
        raise FileNotFoundError(f"Unable to find {ct.NAME_STATUS_FILE} file in a model directory.")
    else:
        context_path = os.path.join(model_dir_path, ct.NAME_STATUS_FILE)

    model_files = [it for it in items if it.split(".")[-1] == "pt"]

    if len(model_files) == 0:
        raise FileExistsError("Unable to find a model file in model directory.")
    elif len(model_files) == 1:
        model_path = os.path.join(model_dir_path, model_files[0])
    else:
        print("Found multiple model files in {}.  The first model will be used".format(model_dir_path))
        model_path = os.path.join(model_dir_path, model_files[0])

    # Process input directory, extract a list of images (paths)
    if os.path.isfile(input_path):
        image_paths = [input_path]
    else:
        if os.path.isdir(input_path):
            items = os.listdir(input_path)
            imgs = [it for it in items if it.lower().split(".")[-1] in IMAGE_EXTENSIONS]
            image_paths = [os.path.join(input_path, img) for img in imgs]
        else:
            raise FileNotFoundError("Unable to find input image or directory at {}".format(input_path))

    return {
        "context_path": context_path,
        "model_path": model_path,
        "img_paths": image_paths,
        "out_path": saving_path
    }


def get_model_size_and_labels(context_path: str) -> Tuple:
    """Read the run_info.yaml file that describes model training, extract the size of the model
    and the list of labels. Return these values to the caller.
    """

    with open(context_path, "r") as fh:
        context_data = yaml.safe_load(fh) or {}

    mod_family = context_data.get("model_family", None)
    mod_size = context_data.get("model_size", None)
    labels = context_data.get("labels", None)

    if labels is None:
        raise ValueError("Context file does not have a list of labels.")

    if mod_family is None:
        raise ValueError("Context file does not have a model_family field.")

    if mod_size is None:
        raise ValueError("Context file does not have a model_size field.")

    return mod_size, labels


def get_device() -> str:
    """Determine the target device for PyTorch operations and return the device identifier."""
    if torch.backends.mps.is_available():
        return "mps"
    elif torch.cuda.is_available():
        return "cuda:0"
    else:
        return "cpu"

def run_inference(options: Dict):
    # Detect gpu and use it if the user has enabled this option
    available_device = get_device()
    if available_device != 'cpu':
        device = available_device if options.get("use_gpu") else 'cpu'
    else:
        device = 'cpu'

    # Get configuration information from model directory path
    mod_size, labels = get_model_size_and_labels(options["context_path"])

    # Load the model architecture and stored coefficients
    model = mb.adapted_swin_transformer(mod_size, len(labels))
    model.load_state_dict(torch.load(options["model_path"], map_location=device))
    model.eval()

    # Load the images, convert into tensors, and perform inference
    predictions = []
    for img_path in options["img_paths"]:
        # Read image
        img = skimage.io.imread(img_path)

        # Apply transformations and normalizations
        img_ten = dh.val_preprocess(img)
        img_ten.to(device)

        # Add batch dimension
        img_ten = torch.unsqueeze(img_ten, dim=0)

        # Move image to target device
        # img_ten.to(device)

        # Use a trained model to predict the image class probabilities
        resp_ten = model(img_ten)
        resp_ten = torch.softmax(resp_ten, dim=1)

        # Convert response vector to a numpy array
        resp = resp_ten.cpu().detach().numpy()

        # Find the element with largest probability and extract the label
        max_index = np.argmax(resp, axis=1)[0]
        predicted_label = labels[max_index]
        predictions.append((os.path.basename(img_path), predicted_label))

    # Display results on screen
    res_table = PrettyTable(["image", "class"])
    for pred in predictions:
        res_table.add_row([pred[0], pred[1]])
    print(res_table)

    # Save results to a file if the option has been activated
    if options["out_path"] is not None:
        with open(options["out_path"], "w") as fh:
            fh.write("image,class\n")
            for pred in predictions:
                fh.write("{},{}\n".format(pred[0], pred[1]))


def main():
    options = parse_arguments()
    run_inference(options)


if __name__ == "__main__":
    main()
