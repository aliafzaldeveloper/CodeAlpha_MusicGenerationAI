"""
make_demo_midi.py
Generates a handful of small synthetic MIDI files (scales/arpeggios) into
./midi_songs so you can test the full preprocess -> train -> generate
pipeline immediately, without needing to source a real dataset first.

For a real project, replace these with actual MIDI files (classical, jazz,
etc. - e.g. from public MIDI archives) for musically interesting results.

Usage:
    python make_demo_midi.py
"""
import os
import random

from music21 import instrument, note, stream

OUTPUT_DIR = 'midi_songs'
SCALES = [
    ['C4', 'D4', 'E4', 'F4', 'G4', 'A4', 'B4', 'C5'],          # C major scale
    ['A3', 'B3', 'C4', 'D4', 'E4', 'F4', 'G4', 'A4'],          # A minor scale
    ['C4', 'E4', 'G4', 'C5', 'G4', 'E4', 'C4'],                # C major arpeggio
    ['D4', 'F4', 'A4', 'D5', 'A4', 'F4', 'D4'],                # D minor arpeggio
]


def make_piece(pitches, repeats=8):
    s = stream.Stream()
    s.append(instrument.Piano())
    for _ in range(repeats):
        seq = pitches[:]
        if random.random() < 0.5:
            seq = seq[::-1]
        for p in seq:
            s.append(note.Note(p, quarterLength=0.5))
    return s


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for i, scale in enumerate(SCALES):
        piece = make_piece(scale)
        path = os.path.join(OUTPUT_DIR, f'demo_{i}.mid')
        piece.write('midi', fp=path)
        print(f'Wrote {path}')
    print(f"\nDemo MIDI files created in '{OUTPUT_DIR}/'. You can now run:")
    print("  python preprocess.py --input_dir midi_songs --output notes.pkl")


if __name__ == '__main__':
    main()
