
import argparse
import copy

import torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

SEED = 42
EPOCHS = 5
LR = 0.1
TARGET_BATCH = 32


def make_model():
    return nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))


def prepare_data():
    digits = load_digits()
    x = digits.images.reshape(-1, 64) / 16.0
    y = digits.target
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, train_size=1280, stratify=y, random_state=SEED
    )
    train = TensorDataset(torch.tensor(x_train, dtype=torch.float32),
                          torch.tensor(y_train, dtype=torch.long))
    test = TensorDataset(torch.tensor(x_test, dtype=torch.float32),
                         torch.tensor(y_test, dtype=torch.long))
    return train, test


def train_model(initial_state, dataset, batch_size, accumulation_steps, epochs):
    model = make_model()
    model.load_state_dict(initial_state)
    model.train()
    criterion = nn.CrossEntropyLoss(reduction="mean")
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=0)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    assert len(dataset) % (batch_size * accumulation_steps) == 0

    updates = 0
    seen = 0
    first_weight = None
    optimizer.zero_grad()

    for epoch in range(epochs):
        for batch_index, (images, labels) in enumerate(loader, start=1):
            scores = model(images)
            loss = criterion(scores, labels) / accumulation_steps
            loss.backward()

            if batch_index % accumulation_steps == 0:
                optimizer.step()
                updates += 1
                optimizer.zero_grad()

            seen += len(images)
            if seen == TARGET_BATCH:
                first_weight = model[0].weight.detach().clone()

    assert first_weight is not None
    return model, first_weight, updates


def evaluate(model, dataset):
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in DataLoader(dataset, batch_size=32, shuffle=False):
            predicted = model(images).argmax(dim=1)
            correct += (predicted == labels).sum().item()
    return correct, 100.0 * correct / len(dataset)


def max_difference(reference, other):
    return (reference - other).abs().max().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["basic", "extra", "all"], default="all")
    parser.add_argument("--micro-batch", type=int, choices=[4, 8], default=4)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    train, test = prepare_data()
    initial_state = copy.deepcopy(make_model().state_dict())
    print(f"Train: {len(train)}, Test: {len(test)}, seed: {SEED}")
    print(f"PyTorch: {torch.__version__}")

    if args.mode in ("basic", "all"):
        results = {}
        for name, batch_size, accumulation_steps in [
            ("A", 32, 1),
            ("B", 8, 1),
            ("C", 8, 4),
        ]:
            model, w, updates = train_model(
                initial_state, train, batch_size, accumulation_steps, EPOCHS
            )
            correct, accuracy = evaluate(model, test)
            results[name] = (w, updates, correct, accuracy)

        reference = results["A"][0]
        print(f"{'Method':<8}{'Max weight diff':>18}{'Updates':>10}{'Correct':>14}{'Accuracy':>12}")
        for name, (w, updates, correct, accuracy) in results.items():
            print(f"{name:<8}{max_difference(reference, w):>18.8e}{updates:>10}"
                  f"{f'{correct}/{len(test)}':>14}{accuracy:>11.2f}%")

    if args.mode in ("extra", "all"):
        first_32 = TensorDataset(train.tensors[0][:32], train.tensors[1][:32])
        micro_batch = args.micro_batch
        accumulation_steps = TARGET_BATCH // micro_batch
        print(f"\nExtra: batch={micro_batch}, accumulation={accumulation_steps}")
        print(f"Prediction: loss / {accumulation_steps}, one update, nearly zero difference.")
        _, reference, reference_updates = train_model(initial_state, first_32, 32, 1, 1)
        _, w_extra, updates = train_model(
            initial_state, first_32, micro_batch, accumulation_steps, 1
        )
        print(f"A updates: {reference_updates}")
        print(f"Extra updates: {updates}")
        print(f"Max weight difference vs A: {max_difference(reference, w_extra):.8e}")


if __name__ == "__main__":
    main()
