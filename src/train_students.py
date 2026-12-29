from pathlib import Path
from medmnist import BloodMNIST
import torch
import csv
from torchvision.transforms import v2
from torch.utils.data import BatchSampler, DataLoader, Subset, TensorDataset
from BaseStusent import SmallCNN
from losses import distillation_loss
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix,balanced_accuracy_score
from teacher_analysis import filtered_validation, selected_teacher_seed
from datetime import datetime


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
    training_mode = "kd"  # Change to "baseline" for standard training without distillation
    temperature = 1.0
    alpha = 0.5
    seed = 33
    standardize_logits = False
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
    if training_mode == "kd":
        project_root = data_dir.parent
        teacher_seed = selected_teacher_seed(project_root)
        logits_path = project_root / "results" / f"teacher_train_logits_seed_{teacher_seed}.pt"
        cache = torch.load(logits_path, map_location="cpu", weights_only=True)

        images, labels = train_dataset.tensors
        train_dataset = TensorDataset(images, labels, cache["logits"])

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
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.0001)



    max_epochs = 200
    patience = 30
    best_score = float("-inf")
    epochs_without_improvement = 0

    # csv
    seed_folder = f"seed_{seed}"
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_name = f"student_{training_mode}_1.7K_val1709"

    if training_mode == "kd":
        run_name += f"_teacher_{teacher_seed}_T{temperature:g}_alpha{alpha:g}"
        if standardize_logits:
            run_name += "_standardized"

    run_name += f"_{run_stamp}"

    checkpoint_path = data_dir.parent / "checkpoints" / run_name / seed_folder / "best.pt"
    history_path = data_dir.parent / "results" / run_name / seed_folder / "history.csv"

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    with history_path.open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow([
            "epoch",
            "train_loss",
            "val_loss",
            "val_balanced_accuracy",
            "train_ce",
            "train_kd_scaled",
        ])

    for epoch in range(1, max_epochs + 1):
        model.train()

        total_loss = 0.0
        total_ce = 0.0
        total_kd_scaled = 0.0
        total_samples = 0

        for batch in tqdm(train_loader, desc="Training"):
            images, labels = batch[:2]
            images = image_transform(images.to(device, non_blocking=True))
            labels = labels.to(device, non_blocking=True).reshape(-1).long()

            optimizer.zero_grad()
            student_logits = model(images)

            if training_mode == "baseline":
                ce = criterion(student_logits, labels)
                loss = ce
                kd_scaled = None
            elif training_mode == "kd":
                teacher_logits = batch[2].to(device, non_blocking=True)
                loss, ce, kd_scaled = distillation_loss(
                    student_logits,
                    teacher_logits,
                    labels,
                    temperature=temperature,
                    alpha=alpha,
                    standardize_logits=standardize_logits
                )
            else:
                raise ValueError(f"Unknown training mode: {training_mode}")

            loss.backward()
            optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_ce += ce.item() * batch_size
            if kd_scaled is not None:
                total_kd_scaled += kd_scaled.item() * batch_size
            total_samples += batch_size

        average_loss = total_loss / total_samples
        average_ce = total_ce / total_samples
        average_kd_scaled = (
            total_kd_scaled / total_samples if training_mode == "kd" else None
        )
        val_loss, val_balanced_accuracy = evaluate(
            model, val_loader, criterion, device, image_transform
        )

        print(f"Average training loss: {average_loss:.4f}")
        print(f"Average validation loss: {val_loss:.4f}")
        print("Validation Balanced Accuracy:")
        print(val_balanced_accuracy)

        with history_path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow([
                epoch,
                average_loss,
                val_loss,
                val_balanced_accuracy,
                average_ce,
                average_kd_scaled,
            ])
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
