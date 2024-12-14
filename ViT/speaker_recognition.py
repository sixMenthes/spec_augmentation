import cProfile
import copy
import pstats
import time
import torch
from torch import nn, optim
import charts
import dataloader
# import masked_cam
import misc
import tfd_vit
import vit
import torch.nn.functional as F
from speaker_verification import SpeakerVerification
from torch.utils.data import DataLoader, random_split


def training_loop(loader, model, batch_size, loss_fn, optimizer, epoch):
    model.train(True)
    count_iter = 1
    accuracy = 0
    losses = 0
    nb_samples = len(loader)

    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to("cuda"), y_batch.to("cuda")
        optimizer.zero_grad()

        y_pred = model(X_batch)
        if model.is_aam:
            y_pred = model.metric_fc(y_pred, y_batch)
        loss = loss_fn(y_pred, y_batch)
        print(loss)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        y_pred = torch.argmax(y_pred, dim=1).to(torch.int).to("cuda")

        accuracy += torch.sum(y_pred == y_batch).cpu().detach().numpy()
        losses += float(loss.cpu().detach().numpy())

        count_iter += 1

        if count_iter % 25 == 0:
            print(
                f"Epoch: {epoch} -- Step: {count_iter} -- Loss: {round(losses / count_iter, 4)} -- "
                f"Accuracy: {round(accuracy / (count_iter * batch_size), 4)} -- "
                f"Remaining samples: {nb_samples - (count_iter * batch_size)}"
            )

    print(
        f"Epoch: {epoch} -- Step: {count_iter} -- Loss: {round(losses / count_iter, 4)} -- "
        f"Accuracy: {round(accuracy / nb_samples, 4)} -- "
    )

    return losses / count_iter, accuracy / nb_samples


def validation_loop(loader, model, batch_size, loss_fn):

    model.eval()
    losses = 0
    accuracy = 0
    count_iter = 1
    nb_samples = len(loader)

    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to("cuda"), y_batch.to("cuda")
            y_pred = model(X_batch)
            if model.is_aam:
                y_pred = model.metric_fc(y_pred, y_batch)
            loss = loss_fn(y_pred, y_batch)

            y_pred = torch.argmax(y_pred, dim=1).to(torch.int).to("cuda")

            accuracy += torch.sum(y_pred == y_batch).cpu().detach().numpy()
            losses += float(loss.cpu().detach().numpy())

            count_iter += 1

            if count_iter % 10 == 0:
                print(f"Validation step: {count_iter} -- Loss: {round(losses / count_iter, 4)} "
                      f"-- Accuracy: {round(accuracy / (count_iter * batch_size), 4)} "
                      f"-- Remaining samples: {nb_samples - (count_iter * batch_size)}")

    print(
        f"Validation -- Step: {count_iter} -- Loss: {round(losses / count_iter, 4)} -- "
        f"Accuracy: {round(accuracy / nb_samples, 4)} -- "
    )

    return losses / count_iter, accuracy / nb_samples


def train_vit():

    image_height = 188
    image_width = 188
    nb_epoch = 1000
    batch_size = 128

    training_data = dataloader.AudioDataset(dataset_path='/srv/storage/idmctallab@storage1.nancy.grid5000.fr/guess_datasets/cv/cv-corpus-19.0-2024-09-13/en/clips', 
                                  csv_file='/srv/storage/idmctallab@storage1.nancy.grid5000.fr/guess_datasets/both_balanced_dataset.csv',
                                  augmentation=True)

    train_size = int(0.85 * len(training_data))
    remaining_size = len(training_data) - train_size

    trainset, remaining = random_split(training_data, [train_size, remaining_size])

    # Split the remaining dataset into validation (67%) and test (33%)
    val_size = int(0.67 * len(remaining))  # 67% of the remaining data for validation
    test_size = len(remaining) - val_size  # The rest goes to the test set

    validation, test_data = random_split(remaining, [val_size, test_size])

    test_data.augmentation = False


    train_dataloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=1)
    validation_dataloader = DataLoader(validation, batch_size=512, shuffle=False, num_workers=1)
    test_dataloader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=1)

    """
    ------- ViT hyper-parameters -------
    """

    embed_dim = 256
    hidden_dim = embed_dim * 3
    num_heads = 8
    num_layers = 6
    patch_h, patch_w = 1, 94
    num_patches = image_height * image_width // (patch_h * patch_w)
    num_channels = 1
    dropout = 0.01

    num_classes = len(training_data.class_labels)


    # model_name = f"BCE_tfd_E{embed_dim}_H{num_heads}_L{num_layers}_{patch_h}x{patch_w}_spk{num_classes}_{len(trainset.data)//1000}k_SVspk{test_dataset.nb_spk}"
    model_name = f"HAL1000"
    """
    ------ Load ViT - Dataset - Metrics -------
    """



    model = vit.VisionTransformer(embed_dim=embed_dim,
                                  hidden_dim=hidden_dim,
                                  num_heads=num_heads,
                                  num_layers=num_layers,
                                  patch_h=patch_h,
                                  patch_w=patch_w,
                                  num_channels=num_channels,
                                  num_patches=num_patches,
                                  num_classes=num_classes,
                                  dropout=dropout
                                  )

    
    model = tfd_vit.VisionTransformer(embed_dim=embed_dim,
                                      hidden_dim=hidden_dim,
                                      num_heads=num_heads,
                                      num_layers=num_layers,
                                      img_dim=image_height,
                                      num_channels=num_channels,
                                      num_patches=num_patches,
                                      num_classes=num_classes,
                                      dropout=dropout
                                      )

    model.to("cuda")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Number of parameters: {total_params}")
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    

    losses = []
    accuracies = []

    val_losses = []
    val_accuracy = []

    sv_eer = []


    """
    ------ Training loop -------
    """

    for epoch in range(0, nb_epoch):
        start_epoch_time = time.time()
        print(f"------------- Epoch {epoch} -------------")

        train_loss, train_acc = training_loop(train_dataloader, model, batch_size, loss_fn, optimizer, epoch)
        losses.append(train_loss)
        accuracies.append(train_acc)

        val_loss, val_acc = validation_loop(validation_dataloader, model, batch_size, loss_fn)
        val_losses.append(val_loss)
        val_accuracy.append(val_acc)

        sv = SpeakerVerification(model)
        eer = sv.evaluate(test_dataloader)
        print("Speaker verification")
        sv_eer.append(eer)
        charts.plot_training_losses(losses, accuracies, val_losses, val_accuracy, sv_eer, model_name)

        torch.save(model.state_dict(), f"Checkpoints/epoch_{epoch}.pt")  # Save model at end of epoch
        misc.save_training_logs(losses, accuracies, val_losses, val_accuracy, sv_eer, model_name)

        end_epoch_time = time.time()
        print("Epoch duration:", round(end_epoch_time - start_epoch_time), "seconds.")

        # After saving training logs and model checkpoints
        if epoch % 250 == 0: 
            charts.save_example_patches(model, train_dataloader, epoch, patch_h, patch_w, image_width)


