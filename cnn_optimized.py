import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 16 * 16, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_size = 128
    num_samples = 4096
    epochs = 2

    torch.cuda.nvtx.range_push("Dataset_Init")
    x_data = torch.randn(num_samples, 3, 64, 64)
    y_data = torch.randint(0, 10, (num_samples,))
    dataset = TensorDataset(x_data, y_data)

    # OPTYMALIZACJA 1: Wieloprocesowy DataLoader + pamięć Pinned (DMA)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
    )
    torch.cuda.nvtx.range_pop()

    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    scaler = torch.amp.GradScaler("cuda")

    # Rozgrzewka GPU (w tym autotuning algorytmów splotowych cuDNN)
    torch.backends.cudnn.benchmark = True
    warmup_x = torch.randn(batch_size, 3, 64, 64, device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        _ = model(warmup_x)
    torch.cuda.synchronize()

    print("[OPTIMIZED] Start treningu...")
    start_time = time.perf_counter()

    torch.cuda.profiler.start()

    for epoch in range(epochs):
        torch.cuda.nvtx.range_push(f"Epoch_{epoch}")
        running_loss = torch.zeros(1, device=device)

        for step, (inputs, targets) in enumerate(loader):
            torch.cuda.nvtx.range_push("H2D_Transfer_Async")
            # OPTYMALIZACJA 2: Asynchroniczny transfer DMA bez blokowania CPU
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            torch.cuda.nvtx.range_pop()

            torch.cuda.nvtx.range_push("Forward_Pass_AMP")
            optimizer.zero_grad(set_to_none=True)
            # OPTYMALIZACJA 3: Mixed Precision (FP16) -> użycie Tensor Cores
            with torch.amp.autocast("cuda", dtype=torch.float16):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
            torch.cuda.nvtx.range_pop()

            torch.cuda.nvtx.range_push("Backward_Pass_AMP")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.nvtx.range_pop()

            # OPTYMALIZACJA 4: Akumulacja straty na GPU bez synchronizacji w pętli
            running_loss += loss.detach()

        # Synchronizacja i odczyt dopiero na koniec epoki
        epoch_loss = running_loss.item() / len(loader)
        torch.cuda.nvtx.range_pop()

    torch.cuda.profiler.stop()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time
    print(f"[OPTIMIZED] Czas całkowity: {elapsed:.3f} s | Loss: {epoch_loss:.4f}")


if __name__ == "__main__":
    main()
