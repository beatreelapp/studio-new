"""The wall factory's first worker.

For every wall picture of every job in factory/jobs/ that has no result yet, it makes a depth map
(white = near, black = far) with Depth Anything V2 Small (Apache-2.0) and saves it as depth/<key>.png.
The game bends the wall with it, so near things (cars, a mortar) come out of the wall a little.
The result of each job goes to factory/done/<id>.json, which the game reads.

Runs on GitHub Actions. FAKE_DEPTH=1 tests it without the AI model (brightness stands in for depth).
"""
import glob, json, os, re, traceback

import numpy as np
from PIL import Image, ImageFilter

OUT_W = 1024         # width of the depth map: doors, windows and roof edges come out sharp
SKY = (196, 184, 160)  # a transparent sky is shown to the model as plain dusty colour


def load_estimator():
    if os.environ.get('FAKE_DEPTH'):
        return lambda rgb: np.asarray(rgb.convert('L'), dtype=np.float32)
    from transformers import pipeline
    pipe = pipeline('depth-estimation', model='depth-anything/Depth-Anything-V2-Small-hf', device='cpu')
    try:   # look at the picture bigger than the usual 518 px, for finer detail
        pipe.image_processor.size = {'height': 770, 'width': 770}
    except Exception:
        pass
    return lambda rgb: np.asarray(pipe(rgb)['depth'], dtype=np.float32)


def depth_map(estimate, path):
    im = Image.open(path).convert('RGBA')
    if im.width > 1600:
        im = im.resize((1600, round(1600 * im.height / im.width)), Image.LANCZOS)
    rgb = Image.alpha_composite(Image.new('RGBA', im.size, SKY + (255,)), im).convert('RGB')
    h = round(OUT_W * im.height / im.width)
    d = Image.fromarray(estimate(rgb).astype(np.float32), mode='F').resize((OUT_W, h), Image.BILINEAR)
    d = np.asarray(d, dtype=np.float32)
    solid = np.asarray(im.getchannel('A').resize((OUT_W, h), Image.BILINEAR)) >= 100
    if solid.sum() < 100:
        solid[:] = True
    lo, hi = np.percentile(d[solid], 2), np.percentile(d[solid], 98)
    d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    # above the roofs (the transparent sky) every column keeps the depth of its highest solid pixel,
    # so the roofs do not fold back into the wall
    for x in range(OUT_W):
        col = solid[:, x]
        if col.any():
            top = int(np.argmax(col))
            d[:top, x] = d[top, x]
        else:
            d[:, x] = 0
    return Image.fromarray((d * 255).round().astype(np.uint8), 'L').filter(ImageFilter.GaussianBlur(1.2))


def main():
    os.makedirs('depth', exist_ok=True)
    os.makedirs('factory/done', exist_ok=True)
    jobs = [p for p in sorted(glob.glob('factory/jobs/*.json')) if not os.path.exists('factory/done/' + os.path.basename(p))
            and json.load(open(p, encoding='utf-8')).get('kind', 'walls') == 'walls']   # guests have their own worker
    if not jobs:
        print('nothing to build')
        return
    try:
        estimate = load_estimator()
    except Exception as e:
        traceback.print_exc()
        estimate, why = None, 'the AI model did not load: ' + str(e)[:200]
    for p in jobs:
        job = json.load(open(p, encoding='utf-8'))
        res = {'id': job.get('id'), 'ok': True, 'items': []}
        for it in job.get('items', []):
            key, src = str(it.get('key', '')), str(it.get('src', ''))
            try:
                if estimate is None:
                    raise RuntimeError(why)
                if not re.fullmatch(r'[\w.-]{1,80}', key) or '..' in src or src.startswith('/') or not os.path.isfile(src):
                    raise ValueError('picture not found: ' + src)
                depth_map(estimate, src).save(f'depth/{key}.png', optimize=True)
                res['items'].append({'key': key, 'ok': True})
                print('built', key, 'from', src)
            except Exception as e:
                traceback.print_exc()
                res['ok'] = False
                res['items'].append({'key': key, 'ok': False, 'error': str(e)[:200]})
        with open('factory/done/' + os.path.basename(p), 'w', encoding='utf-8') as f:
            json.dump(res, f)


if __name__ == '__main__':
    main()
