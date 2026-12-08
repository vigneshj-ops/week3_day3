
import torch
import torch.nn as nn
import pandas as pd

from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.datasets import load_breast_cancer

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


class MLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(30, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.layers(x)


def main():

    torch.manual_seed(42)

    data = load_breast_cancer()

    df = pd.DataFrame(
        data.data,
        columns=data.feature_names
    )

    df["label"] = data.target
    df.to_csv("breast_cancer.csv", index=False)

    # Load dataset
    dataset = CsvDataset("breast_cancer.csv")

    print("Dataset size:", len(dataset))

    # Split into training and validation
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    train_data, val_data = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    # Standardize features using training data only
    train_x = dataset.x[train_data.indices]

    mean = train_x.mean(dim=0)
    std = train_x.std(dim=0).clamp(min=1e-8)

    dataset.x = (dataset.x - mean) / std

    # Create DataLoaders
    train_loader = DataLoader(
        train_data,
        batch_size=32,
        shuffle=True
    )

    val_loader = DataLoader(
        val_data,
        batch_size=32,
        shuffle=False
    )

    model = MLP()

    # Loss function and optimizer
    loss_function = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    # 4. Train model for 30 epochs

    for epoch in range(30):

        model.train()

        total_loss = 0

        for x, y in train_loader:

            # Forward pass
            output = model(x)

            loss = loss_function(output, y)

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/30, "
            f"Loss: {total_loss / len(train_loader):.4f}"
        )

    # 5. Calculate validation accuracy

    def check_accuracy(model, loader):

        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():

            for x, y in loader:

                output = model(x)

                predictions = torch.argmax(output, dim=1)

                correct += (predictions == y).sum().item()
                total += y.size(0)

        accuracy = correct / total * 100

        return accuracy

    accuracy_before = check_accuracy(model, val_loader)

    print("\nAccuracy before saving:", accuracy_before)

    # 6. Save model weights

    torch.save(model.state_dict(), "model.pt")

    print("Model saved successfully!")

    # 7. Create a new model and load saved weights

    loaded_model = MLP()

    loaded_model.load_state_dict(
        torch.load("model.pt", map_location="cpu", weights_only=True)
    )

    loaded_model.eval()

    print("Model loaded successfully!")

    # 8. Check accuracy after loading

    accuracy_after = check_accuracy(loaded_model, val_loader)

    print("Accuracy after loading:", accuracy_after)

    # 9. Predict one new row

    def predict(features):

        loaded_model.eval()

        # Convert input into tensor
        features = torch.tensor(
            features,
            dtype=torch.float32
        )

        # Apply the same training-data scaling
        features = (features - mean) / std

        # Add batch dimension
        features = features.unsqueeze(0)

        with torch.no_grad():

            output = loaded_model(features)

            probabilities = torch.softmax(output, dim=1)

            probability, label = probabilities.max(dim=1)

        return label.item(), probability.item()

    # Take one new row from the dataset
    new_features = data.data[0]

    label, probability = predict(new_features)

    print("\nPrediction label:", label)
    print("Prediction probability:", round(probability * 100, 2), "%")


if __name__ == "__main__":
    main()
