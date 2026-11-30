from pathlib import Path
from medmnist import BloodMNIST
import torch
from torchvision.transforms import v2
from torch.utils.data import DataLoader
from BaseStusent import SmallCNN
from tqdm import tqdm


data_dir = Path(__file__).resolve().parent.parent / "data"

train_transform = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.7961, 0.6596, 0.6964], std=[0.2265, 0.2598, 0.0962])
])

train_dataset = BloodMNIST(
    split="train",
    root=str(data_dir),
    size=224,
    as_rgb=True,
    download= False,
    transform = train_transform
)

train_loader = DataLoader(batch_size=32, dataset=train_dataset, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SmallCNN(num_classes=8)
model.to(device)
model.train()

criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0003, weight_decay=0.0001)

total_loss=0
total_samples=0

for images, labels in tqdm(train_loader, desc="Training"):
    images = images.to(device)
    labels = labels.to(device).reshape(-1).long()

    optimizer.zero_grad()
    Logits = model(images)
    loss = criterion(Logits, labels)
    loss.backward()
    optimizer.step()
    labels.size(0)
    total_loss += loss.item() * labels.size(0)
    total_samples += labels.size(0)

average_loss = total_loss / total_samples