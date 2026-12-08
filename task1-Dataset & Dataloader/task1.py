
import torch
import pandas as pd

from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()

df = pd.DataFrame(data.data, columns=data.feature_names)
df["label"] = data.target

df.to_csv("breast_cancer.csv", index=False)

class CsvDataset(Dataset):

    def __init__(self, file):
        data = pd.read_csv(file)

        self.x = torch.tensor(
            data.drop("label", axis=1).values,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            data["label"].values,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.x[index], self.y[index]


def main():

    # Load dataset
    dataset = CsvDataset("breast_cancer.csv")

    print("Dataset size:", len(dataset))

    # Create DataLoader
    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True
    )

    for x, y in loader:
        print("Batch features:", x.shape)
        print("Batch labels:", y.shape)
        break

    # Split dataset
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_data, val_data = random_split(
        dataset,
        [train_size, val_size]
    )

    print("Training data:", len(train_data))
    print("Validation data:", len(val_data))

    # Test num_workers = 0
    loader0 = DataLoader(
        train_data,
        batch_size=32,
        num_workers=0
    )

    for x, y in loader0:
        print("Workers 0:", x.shape)
        break

    loader2 = DataLoader(
        train_data,
        batch_size=32,
        num_workers=2
    )

    for x, y in loader2:
        print("Workers 2:", x.shape)
        break

    count = 0

    for x, y in loader:
        count += 1

    print("Total batches:", count)

if __name__ == "__main__":
    main()
