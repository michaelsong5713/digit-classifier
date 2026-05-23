import torch
import numpy as np
import torch.nn as nn
from torchvision import datasets
from torchvision.transforms import v2
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

runs = 10
accuracy = []
for i in range(runs):
    training_data = datasets.MNIST(
        root = "data",
        train = True,
        download = True,
        transform = v2.Compose([v2.ToImage(),v2.ToDtype(torch.float32,scale=True)])
    )

    testing_data = datasets.MNIST(
        root = "data",
        train = False,
        download = True,
        transform = v2.Compose([v2.ToImage(),v2.ToDtype(torch.float32,scale=True)])
    )

    train_dataloader = DataLoader(training_data,batch_size = 64, shuffle = True)
    test_dataloader = DataLoader(testing_data,batch_size = 64, shuffle = True)

    flatten_fn = nn.Flatten()
    rows,cols = 28,28

    class digit_classifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear1 = nn.Linear(rows*cols,256)
            self.linear2 = nn.Linear(256,10)
            self.relu = nn.ReLU()
        def forward(self,x):
            x = flatten_fn(x)
            x = self.linear1(x)
            x = self.relu(x)
            x = self.linear2(x)
            return x

    generations = 2
    model = digit_classifier()
    loss_func = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(),lr=0.001)

    for i in range(generations):
        for batch_data, batch_labels in train_dataloader:
            output = model(batch_data)
            loss = loss_func(output,batch_labels)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

    correct = 0
    total = 0

    with torch.no_grad():
        for batch_data, batch_labels in test_dataloader:
            output = model(batch_data)
            prediction = torch.argmax(output,dim=1)
            correct+=torch.sum(prediction==batch_labels)
            total+=prediction.size(0)

    print(f"Accuracy: {correct/total*100}%\n")
    accuracy.append(correct/total*100)


#Vibe coded to represent data
plt.plot(range(1, runs+1), [a.item() for a in accuracy])
plt.xlabel('Run')
plt.ylabel('Accuracy (%)')
plt.title('Accuracy across runs')
plt.ylim(90, 100)
plt.savefig('accuracy.png')
plt.show()