import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch import nn, optim
from torchvision import transforms


class MNISTDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        self.df = pd.read_csv(csv_file)
        self.transform = transform
        self.X = self.df.iloc[:, 1:].values  # Pixel values
        self.y = self.df.iloc[:, 0].values   # Labels

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Convert to tensor and normalize
        image = self.X[idx].astype('float32') / 255.0
        image = torch.from_numpy(image).view(28, 28)  # Reshape to 28x28
        label = self.y[idx]

        # Add channel dimension and convert to tensor
        image = image.unsqueeze(0)  # (1, 28, 28)
        label = torch.tensor(label, dtype=torch.long)
        return image, label

# Define CNN model


class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(torch.relu(self.conv1(x)))
        x = self.pool(torch.relu(self.conv2(x)))
        x = x.view(-1, 32 * 7 * 7)  # Flatten
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# Custom Dataset class
# Main execution


def main():
    # Initialize device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load dataset
    # Replace with your CSV file path
    dataset = MNISTDataset('data/mnist_train.csv')
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

    # Initialize model, loss function, and optimizer
    model = CNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    num_epochs = 5
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # Backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        # Print epoch loss
        epoch_loss = running_loss / len(dataloader)
        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}')

    torch.save(model.state_dict(), "model_state.pth")


if __name__ == '__main__':
    main()
