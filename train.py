"""
train.py (PyTorch version)
Trains an LSTM network on note/chord sequences (from preprocess.py) to learn
musical patterns, so it can later generate new sequences.

Usage:
    python train.py --notes notes.pkl --epochs 50
"""
import argparse
import pickle

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

SEQUENCE_LENGTH = 50


class NoteDataset(Dataset):
    def __init__(self, notes, sequence_length, note_to_int):
        self.sequence_length = sequence_length
        self.note_to_int = note_to_int
        self.inputs = []
        self.targets = []
        for i in range(len(notes) - sequence_length):
            seq_in = notes[i:i + sequence_length]
            seq_out = notes[i + sequence_length]
            self.inputs.append([note_to_int[n] for n in seq_in])
            self.targets.append(note_to_int[seq_out])

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        x = torch.tensor(self.inputs[idx], dtype=torch.float32).unsqueeze(-1)
        y = torch.tensor(self.targets[idx], dtype=torch.long)
        return x, y


class MusicLSTM(nn.Module):
    def __init__(self, n_vocab, hidden_size=256):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size=1, hidden_size=hidden_size, batch_first=True)
        self.dropout1 = nn.Dropout(0.3)
        self.lstm2 = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, batch_first=True)
        self.batch_norm = nn.BatchNorm1d(hidden_size)
        self.dropout2 = nn.Dropout(0.3)
        self.fc1 = nn.Linear(hidden_size, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, n_vocab)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out = self.dropout1(out)
        out, _ = self.lstm2(out)
        out = out[:, -1, :]              # take the last timestep
        out = self.batch_norm(out)
        out = self.dropout2(out)
        out = self.relu(self.fc1(out))
        out = self.fc2(out)
        return out


def main():
    parser = argparse.ArgumentParser(description="Train an LSTM model for music generation (PyTorch).")
    parser.add_argument('--notes', default='notes.pkl')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--sequence_length', type=int, default=SEQUENCE_LENGTH)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--model_out', default='music_model.pt')
    parser.add_argument('--mapping_out', default='note_mapping.pkl')
    args = parser.parse_args()

    with open(args.notes, 'rb') as f:
        notes = pickle.load(f)

    if len(notes) <= args.sequence_length:
        print(
            f"Not enough notes ({len(notes)}) for sequence_length={args.sequence_length}. "
            "Add more/longer MIDI files."
        )
        return

    pitch_names = sorted(set(notes))
    note_to_int = {n: i for i, n in enumerate(pitch_names)}
    n_vocab = len(pitch_names)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    dataset = NoteDataset(notes, args.sequence_length, note_to_int)
    # drop_last avoids a crash if the final batch has only 1 sample (BatchNorm requires >1)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    print(f"Training on {len(dataset)} sequences, vocabulary size {n_vocab}.")

    model = MusicLSTM(n_vocab).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.RMSprop(model.parameters(), lr=args.lr)

    best_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in loader:
            x, y = x.to(device) / float(n_vocab), y.to(device)
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * x.size(0)

        avg_loss = total_loss / len(dataset)
        print(f"Epoch {epoch}/{args.epochs} - loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), args.model_out)

    with open(args.mapping_out, 'wb') as f:
        pickle.dump(
            {'note_to_int': note_to_int, 'sequence_length': args.sequence_length, 'n_vocab': n_vocab},
            f,
        )

    print(f"\nTraining complete.\nBest model saved to: {args.model_out}\nMapping saved to: {args.mapping_out}")


if __name__ == '__main__':
    main()
