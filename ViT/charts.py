import copy
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib import cm
from sklearn.manifold import TSNE
from vit import img_to_patch

def plot_res_prem():
    td = pd.read_csv("training logs/BCE_E256_H8_L6_80x1_spk1314_396k_SVspk185.csv")
    fd = pd.read_csv("training logs/BCE_E256_H8_L6_1x80_spk1314_396k_SVspk185.csv")
    tfd = pd.read_csv("training logs/BCE_tfd_E256_H8_L6_1x80_spk1314_396k_SVspk185.csv")

    datas = [td, fd, tfd]
    labs = ["Time-dependant", "Frequency-dependant", "Combined"]

    fig, (ax1, ax2) = plt.subplots(1, 2)

    for e in range(3):
        ax1.plot([x for x in range(len(datas[e]["val_acc"].values))], datas[e]["val_acc"].values, label=labs[e])

    ax1.set_title("Validation accuracy")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Accuracy")

    for e in range(3):
        ax2.plot([x for x in range(len(datas[e]["eer"].values))], datas[e]["eer"].values, label=labs[e])

    ax2.set_title("Speaker verification EER")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("EER")

    ax1.legend()
    ax2.legend()

    plt.show()


def plot_training_losses(losses, accuracy, val_losses, val_accuracy, eer, model_name):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3)

    ax1.plot([x for x in range(len(losses))], losses, label="Training loss")
    ax1.plot([x for x in range(len(val_losses))], val_losses, label="Validation loss")
    ax1.set_title("Losses")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Loss")

    ax2.plot([x for x in range(len(accuracy))], accuracy, label="Training accuracy")
    ax2.plot([x for x in range(len(val_accuracy))], val_accuracy, label="Validation accuracy")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Accuracy")

    ax3.plot([x for x in range(len(eer))], eer, label="Training accuracy")
    ax3.set_title("Speaker verification EER")
    ax3.set_xlabel("Step")
    ax3.set_ylabel("EER")

    ax1.legend()
    ax2.legend()
    ax3.legend()

    plt.savefig(f"/srv/storage/idmctallab@storage1.nancy.grid5000.fr/guess_datasets/traning_losses/{model_name}.png")
    plt.close()


def plot_training_multi_task_losses(loss, spk_loss, phonem_loss, spk_accuracy, accuracy_phonems, val_loss, val_spk_loss, val_phonem_loss, val_spk_accuracy, val_accuracy_phonems):
    fig, (ax1, ax2) = plt.subplots(1, 2)

    ax1.plot([x for x in range(len(loss))], loss, label="Training loss")
    ax1.plot([x for x in range(len(spk_loss))], spk_loss, label="spk loss")
    ax1.plot([x for x in range(len(phonem_loss))], phonem_loss, label="phonem loss")
    ax1.plot([x for x in range(len(val_loss))], val_loss, label="val loss")
    ax1.plot([x for x in range(len(val_spk_loss))], val_spk_loss, label="val spk loss")
    ax1.plot([x for x in range(len(val_phonem_loss))], val_phonem_loss, label="val phonem loss")

    ax1.set_title("Losses")
    ax1.set_xlabel("Step")
    ax1.set_ylabel("Loss")

    ax2.plot([x for x in range(len(spk_accuracy))], spk_accuracy, label="Training accuracy spk")
    ax2.plot([x for x in range(len(accuracy_phonems))], accuracy_phonems, label="Training accuracy phonems")
    ax2.plot([x for x in range(len(val_spk_accuracy))], val_spk_accuracy, label="validation accuracy spk")
    ax2.plot([x for x in range(len(val_accuracy_phonems))], val_accuracy_phonems, label="validation accuracy phonems")

    ax2.set_title("Accuracy")
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Accuracy")

    ax1.legend()
    ax2.legend()

    plt.savefig("training_info.png")
    plt.close()


def plot_patches_td(spectrogram, patch_h, patch_w, img_w):
    # Visualize the image patches
    img_patches = img_to_patch(spectrogram, patch_h=patch_h, patch_w=patch_w, flatten_channels=True).detach().cpu().numpy()

    arr_img = np.zeros((img_w, img_w*2))

    for e in range(img_w):
        arr_img[:, e*2] = img_patches[0,e,:]

    plt.imshow(arr_img)

    plt.show()
    plt.close()


def save_example_patches(model, dataloader, epoch, patch_h, patch_w, img_w, save_dir='/srv/storage/idmctallab@storage1.nancy.grid5000.fr/guess_datasets/patch_images'):
    """
    Save patches from every 100th image in the dataloader as images using matplotlib.
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    model.eval()  
    with torch.no_grad():
        for idx, (X_batch, y_batch) in enumerate(dataloader):
            if idx % 100 == 0:  
                X_batch = X_batch.to('cuda')
                for i in range(X_batch.size(0)):  
                    spectrogram = X_batch[i].cpu().numpy()  
                    plot_patches_td(spectrogram, patch_h, patch_w, img_w)  
                    
                    
                    fig, ax = plt.subplots(figsize=(10, 10)) 
                    ax.imshow(spectrogram, cmap='gray')  
                    ax.axis('off') 
                    img_filename = f"{save_dir}/epoch_{epoch}_img_{idx + i}.png"
                    plt.savefig(img_filename, bbox_inches='tight', pad_inches=0)
                    plt.close(fig)  

                print(f"Saved patches for batch {idx} of epoch {epoch}")
            if idx >= 5:  
                break  



def plot_sphere_embeddings(model, dataloader_, epoch, batch_size=256):

    sample_indexes = [copy.deepcopy(x) for x in dataloader_.validation_paths]
    model.eval()
    model.return_embeddings = True

    embs = []
    labs = []
    with torch.no_grad():
        while len(sample_indexes) > 0:
            batch_inputs, batch_labels = dataloader_.build_batch(sample_indexes, batch_size)
            embeddings = model(batch_inputs)
            embs.append(embeddings.detach().cpu().numpy())
            labs.append(batch_labels.detach().cpu().numpy())

    embs_cat = embs[0]
    lab_cat = labs[0]

    for e in range(1, len(embs)):
        embs_cat = np.concatenate((embs_cat, embs[e]), axis=0)
        lab_cat = np.concatenate((lab_cat, labs[e]), axis=0)

    lab_cat = np.argmax(lab_cat, axis=1)

    embs_cat /= np.linalg.norm(embs_cat, axis=1, keepdims=True)

    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')

    # For each set of style and range settings, plot n random points in the box
    # defined by x in [23, 32], y in [0, 100], z in [zlow, zhigh].
    for c in range(len(np.unique(lab_cat))):
        ax.plot(embs_cat[lab_cat == c, 0], embs_cat[lab_cat == c, 1], embs_cat[lab_cat == c, 2], '.', alpha=0.1)

    plt.savefig(f'clusters/clusters_{epoch}.png')

    plt.close()
    model.return_embeddings = False

def plot_preds(model, loader, epoch):

    model.eval()

    embs = []
    labs = []
    paths = []
    with torch.no_grad():
        for X_batch, y_batch, path_batch in loader:
            X_batch, y_batch = X_batch.to("cuda"), y_batch.to("cuda")
            embeddings = model(X_batch)
            embs.append(torch.argmax(embeddings, dim=1))
            labs.append(y_batch)
            paths.append(np.asarray(list(path_batch)))

    embs_cat = torch.cat(embs, dim=0).detach().cpu().numpy()
    lab_cat = torch.cat(labs, dim=0).detach().cpu().numpy()
    path_cat = np.concatenate(paths, axis=0)

    count = len([f for f in os.listdir(f'C:/Users/Cam/PycharmProjects/speaker_recognition/dataset/common voice/train2/0/')])
    print(count)
    for e in range(len(path_cat)):
        if embs_cat[e] == 0:
            print(lab_cat[e])
            log_mel_spec = torch.load(path_cat[e])
            log_mel_spec += 1
            log_mel_spec = torch.log(log_mel_spec)
            min_value = torch.min(log_mel_spec)
            max_value = torch.max(log_mel_spec)
            log_mel_spec -= min_value
            log_mel_spec /= max_value - min_value
            print(path_cat[e])

            fig, (ax0) = plt.subplots(nrows=1, ncols=1, sharex=True, figsize=(12, 6))
            ax0.imshow(log_mel_spec.numpy())
            plt.show()
            plt.close()
            res = input()
            if res == "y":
                torch.save(log_mel_spec, f'C:/Users/Cam/PycharmProjects/speaker_recognition/dataset/common voice/train2/{0}/{count}.pt')
                os.remove(path_cat[e])
                count += 1

    model.return_embeddings = False


def plot_embeddings(model, loader, epoch):

    model.eval()
    model.return_embeddings = True

    embs = []
    labs = []
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch, y_batch = X_batch.to("cuda"), y_batch
            embeddings = model(X_batch)
            embs.append(embeddings.detach().cpu())
            labs.append(y_batch)

    embs_cat = torch.cat(embs, dim=0).numpy()
    lab_cat = torch.cat(labs, dim=0).numpy()

    fig = plt.figure()

    tsne = TSNE(n_components=2, random_state=123, n_iter=2000, perplexity=20, n_jobs=-1, verbose=1)
    z = tsne.fit_transform(np.asarray(embs_cat))

    cmap = plt.get_cmap('gist_ncar', loader.dataset.dataset.nb_spk)

    for e in range(loader.dataset.dataset.nb_spk):
        plt.scatter([z[x][0] for x in range(len(z)) if lab_cat[x] == e],
                    [z[x][1] for x in range(len(z)) if lab_cat[x] == e], s=1, label=f'cluster {e}', color=cmap(e))

    plt.savefig(f'clusters/clusters_{epoch}.png', dpi=500)
    plt.close()

    model.return_embeddings = False


def plot_cos_sim_matrix(cos_matrix):
    for idx in range(cos_matrix.shape[0]):
        cos_matrix[idx, idx] = 0
    fig, (ax0) = plt.subplots(nrows=1, ncols=1, sharex=True, figsize=(12, 6))
    ax0.imshow(cos_matrix)
    plt.savefig(f'/srv/storage/idmctallab@storage1.nancy.grid5000.fr/guess_datasets/training_losses/cos_sim_matrix.png', dpi=300)
    plt.close()


"""

center_embs = []
    center_coord = np.array([0, 0])
    for e in range(len(path_cat)):
        dist = np.linalg.norm(center_coord - z[e])
        if dist < 1:
            log_mel_spec = torch.load(path_cat[e])
            min_value = torch.min(log_mel_spec)
            max_value = torch.max(log_mel_spec)
            log_mel_spec -= min_value
            log_mel_spec /= max_value - min_value

            fig, (ax0) = plt.subplots(nrows=1, ncols=1, sharex=True, figsize=(12, 6))
            ax0.imshow(log_mel_spec.numpy())
            plt.show()
            plt.close()


    print(center_embs)

"""








