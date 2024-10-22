import copy
import keras
import numpy as np
import torch
from PIL import Image
from torch import nn, optim
import charts
import vit
from dnn import SimpleViT
from codecarbon import EmissionsTracker


def build_batch(x_train_combined, y_train_combined, sample_indexes: list, batch_size):
    """

    :param x_train_combined: input features
    :param y_train_combined: labels
    :param sample_indexes: remaining samples of the training set
    :param batch_size:
    :return: tensor of randomly chosen unseen training samples
    """
    rnd_indexes = np.random.choice(sample_indexes, size=min(batch_size, len(sample_indexes)), replace=False)

    batch_inputs = []
    batch_labels = []

    for idx in rnd_indexes:
        batch_inputs.append(x_train_combined[idx])
        batch_labels.append(y_train_combined[idx])
        sample_indexes.remove(idx)

    batch_inputs = torch.from_numpy(np.asarray(batch_inputs)).to(dtype=torch.float)
    batch_labels = torch.from_numpy(np.asarray(batch_labels)).to(dtype=torch.float).to("cuda")

    batch_inputs = torch.unsqueeze(batch_inputs, 1).to("cuda")

    return batch_inputs, batch_labels


def build_multi_class_mnist(reduce=0):
    """
    
    :param reduce: reduce the size of the dataset for faster training (max 59999)
    :return: training / validation input features / labels as numpy arrays
    """
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

    x_train_combined = []
    y_train_combined = []

    for sample_index in range(0, len(x_train) - reduce, 2):
        y_label_combined = [0] * 10
        y_label_combined[y_train[sample_index]] = 1
        y_label_combined[y_train[sample_index + 1]] = 1

        x_combined = np.zeros((28, 56))

        for sample_index_incr in range(2):
            ref_sample = x_train[sample_index_incr + sample_index]
            for e in range(28):
                for i in range(28):
                    x_combined[e, i + (28 * sample_index_incr)] = ref_sample[e, i]

        x_train_combined.append(x_combined)
        y_train_combined.append(y_label_combined)

    x_val_combined = []
    y_val_combined = []

    for sample_index in range(0, len(x_test) - reduce, 2):
        y_label_combined = [0] * 10
        y_label_combined[y_test[sample_index]] = 1
        y_label_combined[y_test[sample_index + 1]] = 1

        x_combined = np.zeros((28, 56))

        for sample_index_incr in range(2):
            ref_sample = x_test[sample_index_incr + sample_index]
            for e in range(28):
                for i in range(28):
                    x_combined[e, i + (28 * sample_index_incr)] = ref_sample[e, i]

        x_val_combined.append(x_combined)
        y_val_combined.append(y_label_combined)

    x_train_combined = np.asarray(x_train_combined)
    y_train_combined = np.asarray(y_train_combined)

    x_val_combined = np.asarray(x_val_combined)
    y_val_combined = np.asarray(y_val_combined)

    return x_train_combined, y_train_combined, x_val_combined, y_val_combined


def training_loop(x_train, model, y_train, batch_size, loss_fn, optimizer, epoch, image_height, image_width):
    model.train(True)
    sample_indexes = [x for x in range(len(x_train))]
    count_iter = 1
    accuracy = 0
    losses = 0

    while len(sample_indexes) > 0:
        batch_inputs, batch_labels = build_batch(x_train, y_train, sample_indexes, batch_size)
        y_pred = model(batch_inputs)
        loss = loss_fn(y_pred, batch_labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        y_pred = torch.where(y_pred > 0.5, 1, 0).to(torch.int).to("cuda")

        accuracy += torch.sum(y_pred == batch_labels).cpu().detach().numpy()
        losses += float(loss.cpu().detach().numpy())

        if count_iter % 25 == 0:
            print(f"Epoch: {epoch} -- Step: {count_iter} -- Loss: {round(losses / count_iter, 4)} -- Accuracy: {round(accuracy / (count_iter * batch_size * 10), 4)} -- Remaining samples: {len(sample_indexes)}")
            # reciproCam(model, x_train, patch_size, image_height, image_width, epoch)

        count_iter += 1

    return losses / (len(x_train) / batch_size), accuracy / (len(x_train) * 10)


def validation_loop(model, x_val, y_val, loss_fn, batch_size, epoch, image_height, image_width):
    sample_indexes = [x for x in range(len(x_val))]

    model.eval()
    running_vloss = 0
    accuracy = 0
    count_iter = 1

    with torch.no_grad():
        while len(sample_indexes) > 0:
            batch_inputs, batch_labels = build_batch(x_val, y_val, sample_indexes, batch_size)
            y_pred = model(batch_inputs)
            vloss = loss_fn(y_pred, batch_labels)
            running_vloss += vloss.cpu().detach().numpy()

            y_pred = torch.where(y_pred > 0.5, 1, 0).to(torch.int).to("cuda")

            accuracy += torch.sum(y_pred == batch_labels).cpu().detach().numpy()

            if count_iter % 10 == 0:
                print(f"Validation step: {count_iter} -- Loss: {round(running_vloss / count_iter, 4)} -- Accuracy: {round(accuracy / (count_iter * batch_size * 10), 4)} -- Remaining samples: {len(sample_indexes)}")

    reciproCam(model, x_val, model.patch_size, image_height, image_width, epoch) #what about these thou ? Where are the "reciproCam"
    reciproCam_like(model, x_val, model.patch_size, image_height, image_width, epoch)

    return running_vloss / (len(x_val) / batch_size), accuracy / (len(x_val) * 10)


def train_vit():
    # Code carbon tracking loop
    tracker = EmissionsTracker(
        project_name="guesswho",   #this allows us to keep track of the full project's usage across multiple functions
        output_file="carbon.csv",
        output_dir="./emissions/",
        save_to_file=True,
        measure_power_secs=5 #measure usage every 5 seconds
    )
    tracker.start()

    image_height = 28
    image_width = 56
    nb_epoch = 100

    """
    ------- ViT hyper-parameters -------
    """

    embed_dim = 64
    hidden_dim = embed_dim * 3
    num_heads = 4
    num_layers = 6
    patch_size = 2
    num_patches = image_height * image_width // (patch_size * patch_size)
    num_channels = 1
    num_classes = 10
    dropout = 0.2
    batch_size = 128

    """
    ------ Load ViT - Dataset - Metrics -------
    """

    model = vit.VisionTransformer(embed_dim=embed_dim,
                                  hidden_dim=hidden_dim,
                                  num_heads=num_heads,
                                  num_layers=num_layers,
                                  patch_size=patch_size,
                                  num_channels=num_channels,
                                  num_patches=num_patches,
                                  num_classes=num_classes,
                                  dropout=dropout)

    model.to("cuda")

    x_train, y_train, x_val, y_val = build_multi_class_mnist()

    loss_fn = nn.MSELoss() #overall learning function
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    losses = []
    accuracies = []

    val_losses = []
    val_accuracy = []

    """
    ------ Training loop -------
    """

    for epoch in range(nb_epoch):

        print(f"------------- Epoch {epoch} -------------")

        loss, accuracy = training_loop(x_train, model, y_train, batch_size, loss_fn, optimizer, epoch, image_height, image_width)
        losses.append(loss)
        accuracies.append(accuracy)

        loss, accuracy = validation_loop(model, x_val, y_val, loss_fn, batch_size, epoch, image_height, image_width)
        val_losses.append(loss)
        val_accuracy.append(accuracy)

        charts.plot_training_losses(losses, accuracies, val_losses, val_accuracy)

        torch.save(model.state_dict(), f"Checkpoints/epoch_{epoch}.pt") # Save model at end of epoch
    tracker.stop() #codecarbon stops tracking here
