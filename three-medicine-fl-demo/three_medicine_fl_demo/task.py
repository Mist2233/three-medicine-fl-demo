"""three-medicine-fl-demo: A Flower / PyTorch app."""

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import Compose, Normalize, ToTensor
import pandas as pd
from sklearn.preprocessing import StandardScaler
import numpy as np
import warnings

# 忽略来自 flwr_datasets 的关于“未测试数据集”的特定警告，为了输出更加美观。
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message="The currently tested dataset are.*"
)


# class Net(nn.Module):
#     """Model (simple CNN adapted from 'PyTorch: A 60 Minute Blitz')"""

#     def __init__(self):
#         super(Net, self).__init__()
#         self.conv1 = nn.Conv2d(3, 6, 5)
#         self.pool = nn.MaxPool2d(2, 2)
#         self.conv2 = nn.Conv2d(6, 16, 5)
#         self.fc1 = nn.Linear(16 * 5 * 5, 120)
#         self.fc2 = nn.Linear(120, 84)
#         self.fc3 = nn.Linear(84, 10)

#     def forward(self, x):
#         x = self.pool(F.relu(self.conv1(x)))
#         x = self.pool(F.relu(self.conv2(x)))
#         x = x.view(-1, 16 * 5 * 5)
#         x = F.relu(self.fc1(x))
#         x = F.relu(self.fc2(x))
#         return self.fc3(x)

class Net(nn.Module):
    """Model (simple MLP for heart disease data)"""

    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = nn.Linear(13, 64)
        self.fc2 = nn.Linear(64, 32)
        self.fc3 = nn.Linear(32, 1)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x

fds = None  # Cache FederatedDataset


def load_data(partition_id: int, num_partitions: int):
    """Load partition CIFAR10 data."""
    # Only initialize `FederatedDataset` once
    global fds
    if fds is None:
        partitioner = IidPartitioner(num_partitions=num_partitions)
        fds = FederatedDataset(
            dataset="skrishna/heart_disease_uci", # 此处从默认的图片集修改为我们需要的心脏病数据集。
            partitioners={"test": partitioner}, # 这里这个字符串是split的名字，可以在hugging face的页面上直接查看。
        )
    partition = fds.load_partition(partition_id)
    # Divide data on each node: 80% train, 20% test
    partition_train_test = partition.train_test_split(test_size=0.2, seed=42)
    
    # get the train part and the test part
    train_df = partition_train_test["train"].to_pandas()
    test_df = partition_train_test["test"].to_pandas()

    feature_cols = [col for col in train_df.columns if col != "target"]
    target_col = "target"

    # --- 新增数据清洗步骤 ---
    # 1. 将 '?' 替换为 NaN (使用直接赋值)
    train_df = train_df.replace('?', np.nan)
    test_df = test_df.replace('?', np.nan)


    # 2. 将所有特征列转换为数值类型，无法转换的会变成 NaN
    for col in feature_cols:
        train_df[col] = pd.to_numeric(train_df[col], errors='coerce')
        test_df[col] = pd.to_numeric(test_df[col], errors='coerce')
    
    # 3. 用每列的中位数填充 NaN 值
    #    我们用训练集的中位数来同时填充训练集和测试集，防止数据泄露
    for col in feature_cols:
        median_val = train_df[col].median()
        # 使用直接赋值的写法，更安全且能消除警告
        train_df[col] = train_df[col].fillna(median_val)
        test_df[col] = test_df[col].fillna(median_val)
    
    # --- 数据清洗结束 ---

    # # --- 添加数据标准化步骤 ---
    # scaler = StandardScaler()

    # # 1. 在训练数据上“学习”标准化的规则 (计算均值和方差)
    # train_df[feature_cols] = scaler.fit_transform(train_df[feature_cols])

    # # 2. 将“学习”到的规则应用到测试数据上
    # #    注意：这里用 .transform() 而不是 .fit_transform()，
    # #    因为我们必须用训练集的标准来统一处理测试集，防止数据泄露。
    # test_df[feature_cols] = scaler.transform(test_df[feature_cols])

    # use `torch.tensor` to change the data format
    X_train = torch.tensor(train_df[feature_cols].values, dtype=torch.float32)
    y_train = torch.tensor(train_df[target_col].values, dtype=torch.float32).view(-1, 1) # view函数用于改变张量的形状，-1是占位符，程序会自动计算这个位置的值。

    X_test = torch.tensor(test_df[feature_cols].values, dtype=torch.float32)
    y_test = torch.tensor(test_df[target_col].values, dtype=torch.float32).view(-1, 1)

    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)

    trainloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    testloader = DataLoader(test_dataset, batch_size=32)

    return trainloader, testloader


# def train(net, trainloader, epochs, device):
#     """Train the model on the training set."""
#     net.to(device)  # move model to GPU if available
#     criterion = torch.nn.CrossEntropyLoss().to(device)
#     optimizer = torch.optim.Adam(net.parameters(), lr=0.01)
#     net.train()
#     running_loss = 0.0
#     for _ in range(epochs):
#         for batch in trainloader:
#             images = batch["img"]
#             labels = batch["label"]
#             optimizer.zero_grad()
#             loss = criterion(net(images.to(device)), labels.to(device))
#             loss.backward()
#             optimizer.step()
#             running_loss += loss.item()

#     avg_trainloss = running_loss / len(trainloader)
#     return avg_trainloss

def train(net, trainloader, epochs, device):
    """Train the model on the training set."""
    net.to(device)  # move model to GPU if available
    criterion = torch.nn.BCEWithLogitsLoss().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    net.train()

    running_loss = 0.0
    for _ in range(epochs):
        for features, labels in trainloader:
            features = features.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = net(features)
            loss = criterion(outputs, labels.to(device))
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

    avg_trainloss = running_loss / len(trainloader)
    return avg_trainloss

def test(net, testloader, device):
    """Validate the model on the test set."""
    net.to(device)
    criterion = torch.nn.BCEWithLogitsLoss().to(device)
    correct, loss = 0, 0.0
    net.eval()
    with torch.no_grad():   # 不修改梯度，只看模型表现
        for features, labels in testloader:
            features = features.to(device)
            labels = labels.to(device)
            outputs = net(features)
            loss += criterion(outputs, labels).item()
            # 将模型的原始输出 (logits) 转换成概率，然后转换成 0 或 1 的预测
            predicted = torch.sigmoid(outputs).round()

            correct += (predicted == labels).sum().item()

    accuracy = correct / len(testloader.dataset)
    loss = loss / len(testloader)
    return loss, accuracy


def get_weights(net):
    return [val.cpu().numpy() for _, val in net.state_dict().items()]


def set_weights(net, parameters):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)
