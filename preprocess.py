"""
preprocess.py
Parses a folder of MIDI files into a flat list of note/chord tokens
that can be used to train the LSTM model.

Usage:
    python preprocess.py --input_dir ./midi_songs --output notes.pkl
"""
import argparse
import glob
import pickle

from music21 import converter, instrument, note, chord


def get_notes_from_midi(file_path):
    """Extract a sequence of note/chord string tokens from a single MIDI file."""
    tokens = []
    try:
        midi = converter.parse(file_path)
    except Exception as exc:
        print(f"  Skipping {file_path}: {exc}")
        return tokens

    parts = instrument.partitionByInstrument(midi)
    notes_to_parse = parts.parts[0].recurse() if parts else midi.flat.notes

    for element in notes_to_parse:
        if isinstance(element, note.Note):
            tokens.append(str(element.pitch))
        elif isinstance(element, chord.Chord):
            tokens.append('.'.join(str(n) for n in element.normalOrder))

    return tokens


def main():
    parser = argparse.ArgumentParser(description="Preprocess MIDI files into a note/chord token list.")
    parser.add_argument('--input_dir', default='midi_songs', help='Folder containing .mid/.midi files')
    parser.add_argument('--output', default='notes.pkl', help='Output pickle file path')
    args = parser.parse_args()

    midi_files = sorted(glob.glob(f"{args.input_dir}/*.mid") + glob.glob(f"{args.input_dir}/*.midi"))

    if not midi_files:
        print(
            f"No MIDI files found in '{args.input_dir}'.\n"
            "Download some MIDI files (e.g. classical/jazz piano pieces) into that "
            "folder and run this script again."
        )
        return

    all_tokens = []
    for path in midi_files:
        print(f"Parsing {path} ...")
        all_tokens.extend(get_notes_from_midi(path))

    if not all_tokens:
        print("No notes/chords could be extracted. Check that your MIDI files are valid.")
        return

    with open(args.output, 'wb') as f:
        pickle.dump(all_tokens, f)

    print(f"\nDone. Extracted {len(all_tokens)} note/chord tokens from {len(midi_files)} file(s).")
    print(f"Saved to {args.output}")


if __name__ == '__main__':
    main()
