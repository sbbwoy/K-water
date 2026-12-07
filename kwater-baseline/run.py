"""Participant baseline for the construction-site VLM challenge."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from risk_schema import risk_level, target_only, validate_prediction
from scripts.common import load_rows, write_jsonl
from submission import format_submission

ROOT = Path(__file__).resolve().parent


def default_dataset():
    candidates = (
        ROOT.parent,
        ROOT.parent / '01_참가자_제공용',
        ROOT.parent / '현장사진_VLM_챌린지_최최최종제출용' / '01_참가자_제공용',
    )
    return next((path for path in candidates if (path / 'train/train.jsonl').is_file()
                 and (path / 'laws.jsonl').is_file()), candidates[1])


def validate_images(rows, image_root):
    if not rows:
        raise ValueError('At least one image is required')
    ids = set()
    base = image_root.resolve()
    for row in rows:
        sid = row.get('sample_id')
        if not isinstance(sid, str) or not sid.strip() or sid in ids:
            raise ValueError(f'Missing or duplicate sample_id: {sid!r}')
        ids.add(sid)
        value = row.get('image')
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'{sid}: missing image path')
        image = Path(value)
        if image.is_absolute() or not (base / image).resolve().is_relative_to(base):
            raise ValueError(f'{sid}: image must be relative to {base}')
        if not (base / image).is_file():
            raise ValueError(f'{sid}: image missing: {base / image}')


def check_training(rows, root):
    validate_images(rows, root)
    count = 0
    for row in rows:
        target = row['target']
        if row['sample_id'] != target['sample_id']:
            raise ValueError(f"{row['sample_id']}: target ID mismatch")
        projected = target_only(target)
        errors = validate_prediction(projected)
        if errors:
            raise ValueError(f"{row['sample_id']}: {'; '.join(errors)}")
        for actual, projected_hazard in zip(target['hazards'], projected['hazards'], strict=True):
            expected = risk_level(projected_hazard['likelihood_score'], projected_hazard['severity_score'])
            if actual['risk_level'] != expected:
                raise ValueError(f"{row['sample_id']}: inconsistent risk_level")
            count += 1
    return count


def invoke(script, args, gpu):
    env = os.environ.copy()
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=gpu,
               TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1',
               PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.executable, str(ROOT / 'scripts' / script), *map(str, args)],
                   env=env, check=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='mode', required=True)
    train = commands.add_parser('train', help='Train a risk-aware LoRA adapter')
    train.add_argument('--epochs', type=int, default=3)
    train.add_argument('--out', type=Path, default=ROOT/'runs/risk_lora')
    infer = commands.add_parser('infer', help='Run the VLM and write a submission with law citations')
    input_type = infer.add_mutually_exclusive_group(required=True)
    input_type.add_argument('--image', type=Path, help='Run one local image')
    input_type.add_argument('--input', type=Path, help='JSONL with sample_id and image paths')
    infer.add_argument('--sample-id', help='Override the image stem for single-image inference')
    infer.add_argument('--image-root', type=Path, help='Base for relative paths in --input')
    infer.add_argument('--adapter', type=Path, help='LoRA checkpoint directory from the train command')
    infer.add_argument('--max-new-tokens', type=int, default=900)
    infer.add_argument('--out', type=Path, default=Path('submission.jsonl'))
    for cmd in (train, infer):
        cmd.add_argument('--dataset-dir', type=Path, default=default_dataset())
        cmd.add_argument('--base-model', type=Path, default=ROOT/'base_model')
        cmd.add_argument('--gpu', default='0')
    args = cli.parse_args()
    dataset = args.dataset_dir.resolve()
    train_file = dataset/'train/train.jsonl'
    laws_file = dataset/'laws.jsonl'
    if not (args.base_model/'config.json').is_file():
        cli.error(f'Model directory missing config.json: {args.base_model}. See README.md.')
    shared = ['--model', args.base_model.resolve(), '--prompt', ROOT/'system_prompt.txt']
    if args.mode == 'train':
        if args.epochs < 1:
            cli.error('--epochs must be positive')
        rows = load_rows(train_file)
        count = check_training(rows, train_file.parent)
        print(f'{len(rows)} training images, {count} risk items checked', flush=True)
        invoke('train.py', [*shared, '--train', train_file, '--image-root', train_file.parent,
                            '--epochs', args.epochs, '--out', args.out.resolve()], args.gpu)
        return

    out = args.out.resolve()
    if out in {train_file, laws_file}:
        cli.error('--out must be different from the dataset files')
    laws, examples = load_rows(laws_file), load_rows(train_file)
    if args.max_new_tokens < 1:
        cli.error('--max-new-tokens must be positive')
    if args.adapter is not None and not (args.adapter/'adapter_config.json').is_file():
        cli.error(f'Adapter directory missing adapter_config.json: {args.adapter}')
    if args.input:
        if args.sample_id:
            cli.error('--sample-id is only available with --image')
        if args.input.resolve() == out:
            cli.error('--out must be different from --input')
        rows = load_rows(args.input)
        image_root = (args.image_root or args.input.parent).resolve()
    else:
        if args.image_root:
            cli.error('--image-root is only available with --input')
        image = args.image.resolve()
        if image == out:
            cli.error('--out must be different from the image')
        rows = [{'sample_id': args.sample_id or image.stem, 'image': image.name}]
        image_root = image.parent
    validate_images(rows, image_root)
    rows = [{'sample_id': row['sample_id'], 'image': str((image_root / row['image']).resolve().relative_to(image_root))}
            for row in rows]
    if out in {(image_root / row['image']).resolve() for row in rows}:
        cli.error('--out must be different from the input images')
    raw = out.parent / f'.{out.name}.work' / 'vlm.jsonl'
    with TemporaryDirectory(prefix='vlm_baseline_') as work:
        manifest = Path(work)/'inputs.jsonl'
        write_jsonl(manifest, rows)
        cmd = [*shared, '--input', manifest, '--image-root', image_root, '--out', raw,
               '--max-new-tokens', args.max_new_tokens]
        if args.adapter is not None:
            cmd += ['--adapter', args.adapter.resolve()]
        invoke('infer.py', cmd, args.gpu)
    count = format_submission(load_rows(raw), laws, examples, out)
    print(f'{out}: {count} submission rows')


if __name__ == '__main__':
    main()
