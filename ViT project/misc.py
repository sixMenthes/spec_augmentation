import pandas as pd

#https://mm.kaist.ac.kr/datasets/voxceleb/
def save_training_logs(train_loss, train_acc, val_loss, val_acc, eer, file_name):

    df = pd.DataFrame({"train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss, "val_acc": val_acc, "eer": eer})
    df.to_csv(f"training logs/{file_name}.csv")
