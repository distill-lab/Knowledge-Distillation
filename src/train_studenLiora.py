from pathlib import Path
from medmnist import BloodMNIST
import torch
import csv
from torchvision.transforms import v2
from torch.utils.data import BatchSampler, DataLoader, Subset, TensorDataset
from BaseStusent import SmallCNN
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix,balanced_accuracy_score
from teacher_analysis import filtered_validation


def as_tensor_dataset(dataset):
    images = torch.from_numpy(dataset.imgs).permute(0, 3, 1, 2)
    labels = torch.from_numpy(dataset.labels)
    return TensorDataset(images, labels)


def evaluate(model, loader, criterion, device, image_transform):
    model.eval()
    Val_loss_sum=0
    Val_samples=0

    val_predictions = []
    val_targets = []

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Evaluation"):
            images = image_transform(images.to(device, non_blocking=True))
            labels = labels.to(device, non_blocking=True).reshape(-1).long()

            Logits = model(images)
            val_predictions.extend(torch.argmax(Logits, dim=1).cpu().numpy())
            val_targets.extend(labels.cpu().numpy())
            loss = criterion(Logits, labels)
            batch_size= labels.size(0)
            Val_loss_sum += loss.item() * batch_size
            Val_samples += batch_size

        average_val_loss = Val_loss_sum / Val_samples
        val_balanced_accuracy = balanced_accuracy_score(val_targets, val_predictions)
        return average_val_loss, val_balanced_accuracy


def main():
    seed = 0
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    data_dir = Path(__file__).resolve().parent.parent / "data"

    image_transform = v2.Compose([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.7961, 0.6596, 0.6964], std=[0.2265, 0.2598, 0.0962])
    ])

    train_dataset = BloodMNIST(
        split="train",
        root=str(data_dir),
        size=224,
        as_rgb=True,
        download= False,
    )
    train_dataset = as_tensor_dataset(train_dataset)

    # Recreate the original shuffle for each epoch, independently of the persistent workers.
    shuffled_indices = DataLoader(
        range(len(train_dataset)),
        batch_size=None,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_sampler=BatchSampler(shuffled_indices, batch_size=32, drop_last=False),
        generator=torch.Generator().manual_seed(seed),
        num_workers=2,
        persistent_workers=True,
        pin_memory=pin_memory,
    )

    val_dataset = BloodMNIST(
        split="val",
        root=str(data_dir),
        size=224,
        as_rgb=True,
        download= False,
    )
    val_selection = filtered_validation(val_dataset)
    val_dataset = Subset(as_tensor_dataset(val_selection.dataset), val_selection.indices)
    val_loader = DataLoader(dataset=val_dataset, batch_size=32, shuffle=False, pin_memory=pin_memory)

    model = SmallCNN(num_classes=8, channels=(2, 4, 8, 16))
    model.to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)



    max_epochs = 200
    patience = 15
    best_score = float("-inf")
    epochs_without_improvement = 0

    # csv
    seed_folder = f"seed_{seed}"
    checkpoint_path = data_dir.parent / "checkpoints" / "student_baseline_1.7K_val1709_lr_0.001_try3" / seed_folder / "best.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    history_path = data_dir.parent / "results" / "student_baseline_1.7K_val1709_lr_0.001_try3" / seed_folder / "history.csv"
    history_path.parent.mkdir(parents=True, exist_ok=True)

    with history_path.open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow(
            ["epoch", "train_loss", "val_loss", "val_balanced_accuracy"]
        )

    for epoch in range(1, max_epochs + 1):
        model.train()

        total_loss=0
        total_samples=0

        for images, labels in tqdm(train_loader, desc="Training"):
            images = image_transform(images.to(device, non_blocking=True))
            labels = labels.to(device, non_blocking=True).reshape(-1).long()

            optimizer.zero_grad()
            Logits = model(images)
            loss = criterion(Logits, labels)
            loss.backward()
            optimizer.step()
            batch_size= labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

        average_loss = total_loss / total_samples
        val_loss, val_balanced_accuracy = evaluate(model, val_loader, criterion, device, image_transform)

        print(f"Average training loss: {average_loss:.4f}")
        print(f"Average validation loss: {val_loss:.4f}")
        print("Validation Balanced Accuracy:")
        print(val_balanced_accuracy)

        # Write results to CSV
        with history_path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow([
                epoch,
                average_loss,
                val_loss,
                val_balanced_accuracy
            ])

        # Check if the current model is the best so far
        if val_balanced_accuracy > best_score:
            best_score = val_balanced_accuracy
            epochs_without_improvement = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_without_improvement += 1

        # Early stopping
        if epochs_without_improvement >= patience:
            print("Early stopping triggered.")
            break


if __name__ == "__main__":
    main()
