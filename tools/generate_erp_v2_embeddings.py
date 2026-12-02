"""Build the stock BARON Attn12 prompt embeddings in v2 COCO class order."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from hand_craft_prompt import article, multiple_templates, processed_name
from ovdet.models.vlms.clip import clip


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--checkpoint', type=Path, default=Path('checkpoints/ViT-B-32.pt'))
    parser.add_argument('--taxonomy', type=Path, default=Path(
        'data/four_datasets_merge/releases/v2/manifests/categories.json'))
    parser.add_argument('--output', type=Path, default=Path('data/metadata/erp_v2_clip_attn12.npy'))
    args = parser.parse_args()

    categories = json.loads(args.taxonomy.read_bytes())['categories']
    classes = [category['name'] for category in sorted(categories, key=lambda row: row['id'])]
    device = torch.device(args.device)
    model, _ = clip.load(str(args.checkpoint.resolve()), device=device, use_image_encoder=False)
    model.init_weights()
    model.eval()

    rows = []
    with torch.no_grad():
        for name in classes:
            prompts = [template.format(processed_name(name, rm_dot=True), article=article(name))
                       for template in multiple_templates]
            prompts = ['This is ' + prompt if prompt.startswith(('a', 'the')) else prompt
                       for prompt in prompts]
            text = clip.tokenize(prompts).to(device)
            features, _, _ = model.encode_text_endk(text, stepk=12, normalize=True)
            rows.append(F.normalize(features.mean(0), dim=0).float().cpu())

    embeddings = torch.stack(rows).numpy()
    if embeddings.shape != (len(classes), 512) or not np.isfinite(embeddings).all():
        raise ValueError(f'Invalid Attn12 embeddings: {embeddings.shape}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp.npy')
    np.save(temporary, embeddings, allow_pickle=False)
    temporary.replace(args.output)
    print(f'{args.output}: {embeddings.shape} {embeddings.dtype}')


if __name__ == '__main__':
    main()
