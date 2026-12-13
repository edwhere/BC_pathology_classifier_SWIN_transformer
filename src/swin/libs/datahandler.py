""" Create a data loader from the typical classification hierarchy in a directory. The
classification hierarchy  uses the following pattern:

root_dir |
         |-- TRN
                    |-- label_1
                              |-- train_image_id11.png
                              |-- train_image_id12.png
                              |-- etc
                    |-- label_2
                              |-- train_image_id21.png
                              |-- train_image_id22.png
                              |-- etc
                    |-- etc
         |-- VAL
                    |-- label_1
                    |-- label_2
                    |-- etc

"""
import os
import torch
import skimage.io

from torch.utils.data import Dataset
from torchvision import transforms

from swin.libs import constants as con


def get_class_list(root_dir):
    train_dir = os.path.join(root_dir, con.TRAIN_DIR_NAME)
    items = os.listdir(train_dir)
    labels = [it for it in items if os.path.isdir(os.path.join(train_dir, it))]

    return labels

# TODO: For patch processing use center crop instead of random crop especially for validation


trn_preprocess = transforms.Compose([
    transforms.ToTensor(),
    transforms.RandomHorizontalFlip(),   # augmentation
    transforms.RandomVerticalFlip(),     # augmentation
    transforms.RandomCrop(224, pad_if_needed=True),
    # transforms.CenterCrop(224),  <-- padding only works for images larger than 224 (PyTorch bug)
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # resnet standard
])

val_preprocess = transforms.Compose([
    transforms.ToTensor(),
    transforms.RandomCrop(224, pad_if_needed=True),
    # transforms.CenterCrop(224),  <-- padding only works for images larger than 224 (PyTorch bug)
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # densenet standard
])


def get_subset_data_info(target_dir):
    """ Extract list of images for the train, validation or test data directories. The actual names of these
    directories are defined in constants.py.
    Args:
        target_dir: The path to either train, validation, or test directories
    Returns:
        [(img_path1, label1), (img_path2, label2), ...], [... ordered labels...]
        where label1, label2, etc. are indexes into the ordered labels vector
    """

    items = os.listdir(target_dir)
    labels = [it for it in items if os.path.isdir(os.path.join(target_dir, it))]

    # Compute a dictionary of results
    results_dict = dict()
    for label in labels:
        items = os.listdir(os.path.join(target_dir, label))
        images = [it for it in items if it.split(".")[-1] in con.IMAGE_EXTENSIONS]
        img_paths = [os.path.join(target_dir, label, img) for img in images]
        results_dict[label] = img_paths

    # The original MNIST code returns MNIST data with labels as integers, so we follow this approach.
    # Compute a list of results where each element (x, y) in the list represents an image path and its label
    results_list = list()

    label_index = 0
    ordered_labels = []
    for label in results_dict:
        img_paths = results_dict[label]
        num_imgs = len(img_paths)
        labels_vec = num_imgs*[label_index]
        results_list.extend(list(zip(img_paths, labels_vec)))
        ordered_labels.append(label)
        label_index += 1

    return results_list, ordered_labels


class LabeledData(Dataset):
    def __init__(self, root_dir: str, subset: str):
        """PyTorch Dataset object for data organized using a folder-based classification hierarchy.
        Args:
            root_dir: Path to a directory that contains train, validation, and possibly test subfolders. The name
                of these subfolders is defined in constants.py
            subset: A string token selected from ['train', 'valid', 'test']
        """
        self.preprocess = None

        if subset == 'train':
            subset_dir = os.path.join(root_dir, con.TRAIN_DIR_NAME)
            self.preprocess = trn_preprocess
        elif subset == 'valid':
            subset_dir = os.path.join(root_dir, con.VALID_DIR_NAME)
            self.preprocess = val_preprocess
        elif subset == 'test':
            subset_dir = os.path.join(root_dir, con.TEST_DIR_NAME)
            self.preprocess = val_preprocess
        else:
            subset_dir = None

        assert subset_dir is not None, "Wrong subset type in ClassificationDataset instantiation."

        self.labeled_images, self.ordered_labels = get_subset_data_info(target_dir=subset_dir)

    def __len__(self):
        """Return the number of items in the list of images. """
        return len(self.labeled_images)

    def __getitem__(self, index):
        """Get an image from the list using the positional index. """
        img = skimage.io.imread(self.labeled_images[index][0])
        lbl = self.labeled_images[index][1]

        # Convert 4-channel png to 3-channel png
        if img.shape[2] == 4:
            img = img[:, :, 0:3]

        imgten = self.preprocess(img)

        return imgten, lbl

    @property
    def image_size(self):
        """Return the height and width of the first image in the dataset. """
        # TODO: We need to convert 4-channel png images into 3-channel arrays
        img, _ = self.__getitem__(0)
        gray = True if len(img.shape) == 2 else False
        if gray:
            h, w = img.shape
            return h, w
        else:
            _, h, w = img.shape    # PyTorch notation
            return h, w

    @property
    def image_shape(self):
        """Return the shape (dimensions) of the first image in the dataset. """
        img, _ = self.__getitem__(0)
        return img.shape

    @property
    def is_gray(self):
        """Return True for gray-scale images and False for color images."""
        img, _ = self.__getitem__(0)
        gray = True if len(img.shape) == 2 else False
        return gray

    @property
    def is_color(self):
        """Return True for color images and False for gray-scale images."""
        if self.is_gray:
            return False
        else:
            return True

    @property
    def label_names(self):
        """Return an ordered set of label names. """
        return self.ordered_labels


if __name__ == "__main__":

    # Enter a path to a data directory (root) to run tests
    data_dir = "/Path/To/Root/Directory"

    params = {
        "batch_size": 8,
        "shuffle": True,
        "num_workers": 6
    }
    train_set = LabeledData(root_dir=data_dir, subset='train')

    img7, label7 = train_set.__getitem__(7)
    print("\nshape of image 7:", img7.shape)
    print("type of image 7:", type(img7))
    print("label 7 value: ", label7)

    print("\ntotal number of images: ", len(train_set.labeled_images))
    print("list of ordered labels: ", train_set.ordered_labels)

    # Example of using a batch generator to retrieve data using the data handler ----
    train_gen = torch.utils.data.DataLoader(train_set, **params)

    k = 0
    for selected_batch, selected_labels in train_gen:
        print("\nlabels:", selected_labels.cpu().detach().numpy())
        print("batch shape:", selected_batch.shape)
        k += 1
    print("Total number of batches: ", k)
    # --------------------------------------------------------------------------------

    img7, label7 = train_set.__getitem__(7)
    print("\nshape of image 7:", img7.shape)
    print("type of image 7:", type(img7))
    print("label 7 value: ", label7)

    print("---------------------")
    print("The image shape in the train set is: ", train_set.image_shape)
    print("Is the train set in color?", train_set.is_color)
    print("The image size in the train set is: ", train_set.image_size)
    print("The labels in the train set are: ", train_set.label_names)
