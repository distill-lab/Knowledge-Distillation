from pathlib import Path

import torch
from medmnist import BloodMNIST
from torch.utils.data import DataLoader, TensorDataset
from torchvision.transforms import v2
from tqdm import tqdm

from teacher_analysis import selected_teacher_seed
from train_students import as_tensor_dataset
from verify_teacher import load_teacher


def main():
    project_root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    teacher_seed = selected_teacher_seed(project_root)
    teacher_dir = project_root / "checkpoints" / "teachers" / f"seed_{teacher_seed}"
    teacher, teacher_config, manifest = load_teacher(teacher_dir, device)

    train_data = BloodMNIST(
        split="train",
        root=str(project_root / "data"),
        size=224,
        as_rgb=True,
        download=False,
    )
    images, _ = as_tensor_dataset(train_data).tensors
    indices = torch.arange(len(train_data))
    loader = DataLoader(
        TensorDataset(images, indices),
        batch_size=32,
        shuffle=False,
    )

    image_transform = v2.Compose([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(
            mean=[0.7961, 0.6596, 0.6964],
            std=[0.2265, 0.2598, 0.0962],
        ),
    ])

    logits = torch.empty(
        (len(train_data), teacher_config["num_classes"]),
        dtype=torch.float32,
    )

    with torch.inference_mode():
        for batch_images, batch_indices in tqdm(loader, desc="Caching teacher logits"):
            batch_images = image_transform(batch_images.to(device))
            logits[batch_indices] = teacher(batch_images).float().cpu()

    output_path = project_root / "results" / f"teacher_train_logits_seed_{teacher_seed}.pt"
    torch.save(
        {
            "split": "train",
            "teacher_seed": teacher_seed,
            "checkpoint_sha256": manifest["files"]["model.safetensors"]["sha256"],
            "logits": logits,
        },
        output_path,
    )
    print(f"Saved {tuple(logits.shape)} to {output_path}")


if __name__ == "__main__":
    main()