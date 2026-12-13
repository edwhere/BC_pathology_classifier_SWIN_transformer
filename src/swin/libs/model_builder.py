
from torch import nn
from torchvision import models

from swin.libs import constants as ct


def modified_resnet(layer_size, number_classes):
    """Generate a modified ResNet model pre-trained with the ImageNet dataset. The
    model has been modified to reduce the number of ouput classes from 1000 (ImageNet)
    to a specified value.
    Args:
        layer_size: The number of layers in the model from {18, 34, 50, 101, 152}
        number_classes: The number of ouput classes
    """
    assert layer_size in ct.MODEL_SIZE_OPTIONS, "Wrong layer_size value passed to model builder"
    if layer_size == 18:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    elif layer_size == 34:
        model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
    elif layer_size == 50:
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    elif layer_size == 101:
        model = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
    else:
        model = models.resnet152(weights=models.ResNet152_Weights.DEFAULT)

    last_layer_size = model.fc.in_features

    # Extend the model adding extra layers to reduce output size
    # The last softmax function is not required in PyTorch when using cross-entropy loss
    model.fc = nn.Sequential(
        nn.Linear(last_layer_size, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.6),
        nn.Linear(256, number_classes),
        # nn.Softmax(dim=1)
    )

    return model


def adapted_swin_transformer(model_size, number_classes):
    """Generate a modified Swin Transformer model pre-trained with the ImageNet dataset. The
    model has been modified to reduce the number of ouput classes from 1000 (ImageNet)
    to a specified value.
    Args:
        model_size: The size of the model from {"t", "s", "b", "l", "v2_t", "v2_s", "v2_b"}
        number_classes: The number of ouput classes
    """
    assert model_size in ct.MODEL_SIZE_OPTIONS, "Wrong model_size value passed to model builder"
    if model_size == "t":
        model = models.swin_t(weights=models.Swin_T_Weights.DEFAULT)
    elif model_size == "s":
        model = models.swin_s(weights=models.Swin_S_Weights.DEFAULT)
    elif model_size == "b":
        model = models.swin_b(weights=models.Swin_B_Weights.DEFAULT)
    elif model_size == "v2_t":
        model = models.swin_v2_t(weights=models.Swin_V2_T_Weights.DEFAULT)
    elif model_size == "v2_s":
        model = models.swin_v2_s(weights=models.Swin_V2_S_Weights.DEFAULT)
    else:
        model = models.swin_v2_b(weights=models.Swin_V2_B_Weights.DEFAULT)

    # num_features = model.head.in_features
    # model.head = nn.Linear(num_features, number_classes)

    num_features = model.head.in_features

    # Extend the model adding extra layers to reduce output size
    # The last softmax function is not required in PyTorch when using cross-entropy loss
    model.head = nn.Sequential(
        nn.Linear(in_features=num_features, out_features=256),
        nn.ReLU(inplace=True),
        nn.Dropout(0.6),
        nn.Linear(in_features=256, out_features=number_classes),
        # nn.Softmax(dim=1)
    )

    return model

