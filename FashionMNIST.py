import torch
import torch.nn as nn

import torchvision
import torchvision.datasets as datasets
from torchvision.transforms import ToTensor

import matplotlib.pyplot as plt

train_data = datasets.FashionMNIST(root="data",train=True, download=True,transform=ToTensor(),target_transform=None)

test_data = datasets.FashionMNIST(root="data",train=False,download=True,transform=ToTensor())

image, label = train_data[0]

print(image.shape)
print((label))

class_name = train_data.classes

print(class_name)

plt.imshow(image.squeeze())
plt.title(label)
plt.show()

device = "cpu"
from torch.utils.data import DataLoader

BATCH_SIZE = 32

train_dataloader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle = True)

test_dataloader = DataLoader(test_data, batch_size = BATCH_SIZE, shuffle = False)

print(f"Dataloaders: {train_dataloader, test_dataloader}") 
print(f"Length of train dataloader: {len(train_dataloader)} batches of {BATCH_SIZE}")
print(f"Length of test dataloader: {len(test_dataloader)} batches of {BATCH_SIZE}")

flatten_model = nn.Flatten()

class FashionMNISTModel(nn.Module):
    def __init__(self, input_shape : int, hidden_units : int, output_shape : int):
        super().__init__()

        self.layer_stack = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=input_shape, out_features=hidden_units),
            nn.ReLU(),
            nn.Linear(in_features=hidden_units, out_features=output_shape),
            nn.ReLU()
        )
    
    def forward(self, x):
        return self.layer_stack(x)
    
torch.manual_seed(42)

model = FashionMNISTModel(input_shape= 784, hidden_units= 10, output_shape= len(class_name))

model.to("cpu")

def accuracy_fun(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()
    acc = (correct / len(y_pred)) * 100

    return acc

loss_fun = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(params = model.parameters(), lr = 0.1)

from timeit import default_timer as timer

def print_train_time(start : float, end : float):
    total_time = end - start

    print(f"Train time on {device}: {total_time:.3f} seconds")
    return total_time

from tqdm.auto import tqdm

torch.manual_seed(42)

train_time_start_on_cpu = timer()

epochs = 3

for epoch in tqdm(range(epochs)):

    print(f"Epoch: {epoch}\n---------")

    train_loss = 0

    for batch, (x,y) in enumerate(train_dataloader):
        model.train()

        y_preds = model(x)

        loss = loss_fun(y_preds, y)
        train_loss += loss

        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        if batch % 400 == 0:
            print(f"Looked at {batch * len(x)}/{len(train_dataloader.dataset)} samples")

        train_loss /= len(train_dataloader)

        test_loss, test_acc = 0, 0

        model.eval()

    with torch.inference_mode():
        for x_test, y_test in test_dataloader:
                
            y_predic = model(x_test)

            test_loss += loss_fun(y_predic, y_test)

            test_acc += accuracy_fun(y_test, y_predic.argmax(dim = 1))
            
        test_loss /= len(test_dataloader)

        test_acc /= len(test_dataloader)

    print(f"\nTrain loss: {train_loss:.5f} | Test loss: {test_loss:.5f}, Test acc: {test_acc:.2f}%\n")

    train_time_end_on_cpu = timer()
    total_train_time_model = print_train_time(start=train_time_start_on_cpu, end = train_time_end_on_cpu)

