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

    # Syntetyczne obrazy 64x64 RGB (brak narzutu dysku/sieci na demo)
    torch.cuda.nvtx.range_push("Dataset_Init")
    x_data = torch.randn(num_samples, 3, 64, 64)
    y_data = torch.randint(0, 10, (num_samples,))
    dataset = TensorDataset(x_data, y_data)

    # WĄSKIE GARDŁO 1: num_workers=0, brak pin_memory
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=False)
    torch.cuda.nvtx.range_pop()

    model = SimpleCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    # Rozgrzewka GPU (inicjalizacja kontekstu CUDA i cuDNN)
    warmup_x = torch.randn(batch_size, 3, 64, 64, device=device)
    _ = model(warmup_x)
    torch.cuda.synchronize()

    print("[BASELINE] Start treningu...")
    start_time = time.perf_counter()

    # Start zbierania danych przez Nsight (cudaProfilerApi)
    torch.cuda.profiler.start()

    for epoch in range(epochs):
        torch.cuda.nvtx.range_push(f"Epoch_{epoch}")
        running_loss = 0.0

        for step, (inputs, targets) in enumerate(loader):
            torch.cuda.nvtx.range_push("H2D_Transfer")
            # WĄSKIE GARDŁO 2: Synchroniczny transfer H2D ze stronicowanego RAM
            inputs = inputs.to(device)
            targets = targets.to(device)
            torch.cuda.nvtx.range_pop()

            torch.cuda.nvtx.range_push("Forward_Pass")
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            torch.cuda.nvtx.range_pop()

            torch.cuda.nvtx.range_push("Backward_Pass")
            loss.backward()
            optimizer.step()
            torch.cuda.nvtx.range_pop()

            # WĄSKIE GARDŁO 3: .item() blokuje CPU do czasu zakończenia obliczeń na GPU
            torch.cuda.nvtx.range_push("CPU_GPU_Sync_Item")
            running_loss += loss.item()
            torch.cuda.nvtx.range_pop()

        torch.cuda.nvtx.range_pop()

    torch.cuda.profiler.stop()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time
    print(f"[BASELINE] Czas całkowity: {elapsed:.3f} s | Loss: {running_loss / len(loader):.4f}")


if __name__ == "__main__":
    main()
