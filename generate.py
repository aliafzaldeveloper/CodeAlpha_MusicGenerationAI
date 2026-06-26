"""
generate.py (PyTorch version)
Generates a brand-new note/chord sequence from a trained LSTM model and
writes it out as a playable MIDI file.

Usage:
    python generate.py --length 200 --output generated.mid
"""
import argparse
import pickle

import numpy as np
import torch
import torch.nn as nn
from music21 import chord, instrument, note, stream

from train import MusicLSTM  # reuse the same model definition


def generate_token_sequence(model, seed, int_to_note, n_vocab, length, device):
    pattern = list(seed)
    generated = []

    model.eval()
    with torch.no_grad():
        for _ in range(length):
            x = torch.tensor(pattern, dtype=torch.float32).view(1, -1, 1).to(device) / float(n_vocab)
            logits = model(x)
            idx = int(torch.argmax(logits, dim=1).item())
            generated.append(int_to_note[idx])
            pattern.append(idx)
            pattern = pattern[1:]

    return generated


def tokens_to_midi(tokens, output_path, step=0.5):
    offset = 0.0
    output_notes = []

    for token in tokens:
        if '.' in token or token.isdigit():
            chord_notes = []
            for n in token.split('.'):
                new_note = note.Note(int(n))
                new_note.storedInstrument = instrument.Piano()
                chord_notes.append(new_note)
            new_chord = chord.Chord(chord_notes)
            new_chord.offset = offset
            output_notes.append(new_chord)
        else:
            new_note = note.Note(token)
            new_note.offset = offset
            new_note.storedInstrument = instrument.Piano()
            output_notes.append(new_note)
        offset += step

    midi_stream = stream.Stream(output_notes)
    midi_stream.write('midi', fp=output_path)


def main():
    parser = argparse.ArgumentParser(description="Generate music from a trained LSTM model (PyTorch).")
    parser.add_argument('--model', default='music_model.pt')
    parser.add_argument('--mapping', default='note_mapping.pkl')
    parser.add_argument('--notes', default='notes.pkl', help='Used to pick a random seed sequence')
    parser.add_argument('--length', type=int, default=200, help='Number of notes/chords to generate')
    parser.add_argument('--output', default='generated.mid')
    args = parser.parse_args()

    with open(args.mapping, 'rb') as f:
        mapping = pickle.load(f)
    note_to_int = mapping['note_to_int']
    int_to_note = {i: n for n, i in note_to_int.items()}
    n_vocab = mapping.get('n_vocab', len(note_to_int))
    sequence_length = mapping['sequence_length']

    with open(args.notes, 'rb') as f:
        notes = pickle.load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MusicLSTM(n_vocab).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device))

    start = np.random.randint(0, max(1, len(notes) - sequence_length - 1))
    seed_tokens = notes[start:start + sequence_length]
    seed = [note_to_int[n] for n in seed_tokens if n in note_to_int]

    if len(seed) < sequence_length:
        print("Seed sequence too short / contains unseen tokens; padding with repeats.")
        while len(seed) < sequence_length:
            seed.append(seed[len(seed) % max(1, len(seed))] if seed else 0)

    print(f"Generating {args.length} notes/chords...")
    generated_tokens = generate_token_sequence(model, seed, int_to_note, n_vocab, args.length, device)

    tokens_to_midi(generated_tokens, args.output)
    print(f"Saved generated music to {args.output}")


if __name__ == '__main__':
    main()
