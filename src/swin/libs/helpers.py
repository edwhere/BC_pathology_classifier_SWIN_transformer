
import torch
import numpy as np


class Average(object):
    """ Aggregates and counts values entered using the update() method, with the purpose of
        computing the average.
        Methods:
            update(value, number) Adds number*values to a running sum. Increases the
            count variable to keep track of number of items
        Properties:
            average (float): Returns the average of running sum
    """

    def __init__(self):
        """ Initializes the object """
        self.sum = 0
        self.count = 0

    def __str__(self):
        """ Defines the display format of the average"""
        return '{:.6f}'.format(self.average)

    @property
    def average(self):
        """ Returns the average of the running sum (can be invoked as a method or as a property)"""
        return self.sum / self.count

    def update(self, value, number):
        """ Updates the running sum and item count """
        self.sum += value * number
        self.count += number


class Accuracy2(object):
    """ Aggregates the number of correct answers (from neural network predictions)
    and returns the average accuracy
        Methods:
            update(output, target): Takes the output tensor (the output of processing a mini batch
                and the target vector (the ground-truth values for the mini batch), and computes
                the number of correct answers.
        Properties:
            accuracy (float): Returns the average accuracy computed using the aggregated correct answers
    """

    def __init__(self):
        """ Initializes the object """
        self.correct = 0
        self.count = 0

    def __str__(self):
        """ Defines the display format of the accuracy value """
        return '{:.2f}'.format(self.accuracy * 100)

    @property
    def accuracy(self):
        """ Returns the average accuracy (can be invoked as a property or as a method) """
        return self.correct / self.count

    def update(self, output, target):
        """ Updates the number of correct answers using the current output tensor (for a mini batch)
            and the true values for the mini batch.
        """
        with torch.no_grad():
            # Original code
            pred = output.argmax(dim=1)
            correct = pred.eq(target).sum().item()

        self.correct += correct
        self.count += output.size(0)


class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, patience=7, verbose=False, delta=0):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 7
            verbose (bool): If True, prints a message for each validation loss improvement.
                            Default: False
            delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                            Default: 0
        """
        self.__patience = patience
        self.__verbose = verbose
        self.__counter = 0
        self.__best_score = None
        self.__early_stop = False
        self.__val_loss_min = np.Inf
        self.__delta = delta

    def __call__(self, val_loss):

        score = -val_loss

        if self.__best_score is None:
            self.__best_score = score

        elif score < self.__best_score + self.__delta:
            self.__counter += 1
            print(f'       Early stop counter: {self.__counter} out of {self.__patience}')
            if self.__counter >= self.__patience:
                self.__early_stop = True
        else:
            self.__best_score = score
            self.__counter = 0

    @property
    def stop(self):
        return self.__early_stop