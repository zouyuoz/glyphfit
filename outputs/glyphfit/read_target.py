"""Read a local PNG using a bundled ddddocr model."""
import argparse
from pathlib import Path
import ddddocr

MODELS = {'xs': 'tiny/query300k/query-xs', 'ctc': 'ctc/ctc100k'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--model', choices=MODELS, default='xs')
    args = parser.parse_args()
    folder = Path(__file__).resolve().parent / 'models' / MODELS[args.model]
    reader = ddddocr.DdddOcr(show_ad=False, import_onnx_path=str(folder / 'custom.onnx'),
                             charsets_path=str(folder / 'charsets.json'))
    print(reader.classification(args.image.read_bytes()))


if __name__ == '__main__':
    main()
