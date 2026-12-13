
import pandas as pd
import torch
import torch.nn.functional as nnfun

from swin.libs import helpers as hlp


class Trainer(object):
    """ Trains a neural network.
        Methods:
            fit(epochs): Runs the training and evaluation procedures for a number of epochs
            save_logs(logs_path): After training, this method saves loss and accuracy values per epoch to a
                log file defined by its path.
    """
    def __init__(self, model, optimizer, train_loader, valid_loader, device, patience=None):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.device = device

        self.loss_history = list()
        self.val_loss_history = list()
        self.acc_history = list()
        self.val_acc_history = list()

        self.patience = patience

    def fit(self, epochs):
        """Trains the neural network iterating over a number of epochs."""

        stopmonitor = hlp.EarlyStopping(patience=self.patience) if self.patience else None

        for epoch in range(1, epochs + 1):
            train_loss, train_acc = self.__train()
            valid_loss, valid_acc = self.__evaluate()

            print(
                '[Info] Epoch: {}/{},'.format(epoch, epochs),
                'train loss: {}, train acc: {},'.format(train_loss, train_acc),
                'valid loss: {}, valid acc: {}.'.format(valid_loss, valid_acc),
            )

            self.loss_history.append(train_loss)
            self.val_loss_history.append(valid_loss)
            self.acc_history.append(train_acc)
            self.val_acc_history.append(valid_acc)

            if self.patience:
                stopmonitor(float(str(valid_loss)))
                if stopmonitor.stop:
                    print("       Stop point detected at epoch ", epoch)
                    break

    def __train(self):
        """ Trains the neural network (forward and backward propagation) """
        self.model.train()

        train_loss = hlp.Average()
        train_acc = hlp.Accuracy2()

        for inputs, targets in self.train_loader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            outputs = self.model(inputs)

            # code to add weights for unbalanced data
            # weight_ten = torch.tensor(dstUt.CLASS_OPTIM_WEIGHTS)
            # loss = nnfun.cross_entropy(outputs, targets, weight=weight_ten.to(self.device))

            loss = nnfun.cross_entropy(outputs, targets)

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            train_loss.update(loss.item(), inputs.size(0))
            train_acc.update(outputs, targets)

        return train_loss, train_acc

    def __evaluate(self):
        """ Evaluates the neural network using separate validation data """
        self.model.eval()

        valid_loss = hlp.Average()
        valid_acc = hlp.Accuracy2()

        with torch.no_grad():
            for inputs, targets in self.valid_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                outputs = self.model(inputs)
                loss = nnfun.cross_entropy(outputs, targets)

                valid_loss.update(loss.item(), inputs.size(0))
                valid_acc.update(outputs, targets)

        return valid_loss, valid_acc

    def save_logs(self, logs_path):
        """Save loss and accuracy values (per epoch) as a CSV file after the model has been trained.
        Save the data to a file defined by its path.
        """
        data = {
            "epoch": list(range(len(self.loss_history))),
            "loss": self.loss_history,
            "categorical_accuracy": self.acc_history,
            "val_loss": self.val_loss_history,
            "val_categorical_accuracy": self.val_acc_history
        }
        df = pd.DataFrame.from_dict(data)
        df.to_csv(logs_path, index=False)
