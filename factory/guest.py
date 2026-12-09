"""The guest factory: a guest's picture becomes a 3D model that walks.

For every job in factory/jobs/ with "kind": "guest" that has no result yet:
1. the picture becomes a 3D model: first at Tripo (TRIPO_KEY, its free API credits), then at 3D AI Studio (AI3D_KEY: Tripo, then TRELLIS.2, on its free sign-up
   credits), then on free TRELLIS spaces on Hugging Face (HF_TOKEN); each one is tried when the one before fails;
2. the model gets fewer triangles (factory/lighten.mjs geo);
3. it gets bones and moves (factory/rig.py, Blender's Python module) - if that fails it stays a statue;
4. its pictures get lighter (factory/lighten.mjs tex) and it is saved as guests3d/<key>.glb.
A job with "reuse": true skips step 1 when guests3d/<key>.glb already exists.
The result goes to factory/done/<id>.json.
"""
import glob, json, os, re, shutil, subprocess, traceback

SPACES = ['trellis-community/TRELLIS', 'microsoft/TRELLIS.2', 'JeffreyXiang/TRELLIS']
BLENDER_PY = os.environ.get('BLENDER_PY', 'python3.11')
MAX_TRIS, TEX = '100000', '2048'   # detailed: one or two such guests are fine on a phone
QUOTA = re.compile(r'quota|exceeded|ZeroGPU|GPU duration|limit', re.I)


def as_path(x):
    """gradio answers with a path, a dict with a path, or a list of them"""
    if isinstance(x, (list, tuple)):
        for y in reversed(x):
            p = as_path(y)
            if p:
                return p
        return None
    if isinstance(x, dict):
        return as_path(x.get('value') or x.get('path') or x.get('name'))
    return x if isinstance(x, str) and os.path.isfile(x) else None


def trellis(space, picture):
    from gradio_client import Client, handle_file
    c = Client(space, hf_token=os.environ.get('HF_TOKEN') or None, verbose=False)
    eps = c.view_api(return_format='dict', print_info=False)['named_endpoints']
    print(space, 'offers', ', '.join(eps), flush=True)
    names = lambda ep: {p.get('parameter_name') for p in eps[ep].get('parameters', [])}
    pick = lambda want, ep: {k: v for k, v in want.items() if k in names(ep)}
    if '/start_session' in eps:
        c.predict(api_name='/start_session')
    img = handle_file(picture)
    if '/preprocess_image' in eps:   # cuts the background away, as the space's own page does
        img = handle_file(as_path(c.predict(image=img, api_name='/preprocess_image')))
    gen = dict(image=img, multiimages=[], is_multiimage=False, seed=0, randomize_seed=False, ss_guidance_strength=7.5, ss_sampling_steps=12,
               slat_guidance_strength=3.0, slat_sampling_steps=12, multiimage_algo='stochastic', mesh_simplify=0.9, texture_size=2048)
    if '/generate_and_extract_glb' in eps:   # one call does it all (trellis-community)
        out = c.predict(**pick(gen, '/generate_and_extract_glb'), api_name='/generate_and_extract_glb')
    elif '/image_to_3d' in eps and '/extract_glb' in eps:   # the original two calls
        c.predict(**pick(gen, '/image_to_3d'), api_name='/image_to_3d')
        out = c.predict(**pick(gen, '/extract_glb'), api_name='/extract_glb')
    else:   # any other call that takes an image and gives a GLB
        ep = next((e for e in eps if 'glb' in e.lower() and 'image' in names(e)), None)
        if not ep:
            raise RuntimeError('this space has no call that makes a GLB from a picture')
        out = c.predict(**pick(gen, ep), api_name=ep)
    glb = as_path(out)
    if not glb or not glb.lower().endswith('.glb'):
        raise RuntimeError('the space gave no GLB file')
    return glb


def tripo(picture):
    """Tripo's own API (openapi.tripo3d.com/v3): upload, image-to-model, wait, download."""
    import time, urllib.error, urllib.request, uuid
    key = os.environ.get('TRIPO_KEY')
    if not key:
        raise RuntimeError('no TRIPO_KEY secret')
    base, auth = 'https://openapi.tripo3d.com/v3', {'Authorization': 'Bearer ' + key}
    def call(path, body=None, raw=None, ctype='application/json'):
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        req = urllib.request.Request(base + path, data=data, headers={**auth, **({'Content-Type': ctype} if data else {})}, method='POST' if data else 'GET')
        with urllib.request.urlopen(req, timeout=90) as r:
            return json.load(r)
    b = '----algeria' + uuid.uuid4().hex
    with open(picture, 'rb') as f:
        pic = f.read()
    ext = os.path.splitext(picture)[1].lstrip('.').lower() or 'png'
    form = (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="guest.{ext}"\r\nContent-Type: image/{ext}\r\n\r\n').encode() + pic + f'\r\n--{b}--\r\n'.encode()
    token = call('/files', raw=form, ctype='multipart/form-data; boundary=' + b)['data']['file_token']
    try:
        task = call('/generation/image-to-model', {'input': token, 'face_limit': 100000})['data']['task_id']
    except urllib.error.HTTPError as e:
        if e.code != 400:
            raise
        task = call('/generation/image-to-model', {'input': token})['data']['task_id']   # without the detail limit
    for _ in range(400):   # up to 20 minutes, slower than once a second as Tripo asks
        time.sleep(3)
        d = call(f'/tasks/{task}')['data']
        if d.get('status') == 'success':
            out = d.get('output') or {}
            url = out.get('model_url') or out.get('pbr_model') or out.get('model')
            if not url:
                raise RuntimeError('finished without a model')
            urllib.request.urlretrieve(url, 'tripo.glb')
            return 'tripo.glb'
        if d.get('status') in ('failed', 'cancelled', 'banned', 'expired'):
            raise RuntimeError('Tripo: ' + str(d.get('status')))
    raise RuntimeError('Tripo took too long')


def ai3d(picture):
    """3D AI Studio: Tripo first (closest to Meshy), then TRELLIS.2. Paid only with the account's credits."""
    import base64, io, time, urllib.error, urllib.request
    from PIL import Image
    key = os.environ.get('AI3D_KEY')
    if not key:
        raise RuntimeError('no AI3D_KEY secret')
    im = Image.open(picture).convert('RGBA')
    im.thumbnail((2048, 2048))
    buf = io.BytesIO(); im.save(buf, 'PNG')
    data = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
    def call(path, body=None):
        req = urllib.request.Request('https://api.3daistudio.com' + path, data=json.dumps(body).encode() if body else None,
                                     headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'}, method='POST' if body else 'GET')
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.load(r)
    errors = []
    for path, body in [('/v1/3d-models/tripo/image-to-3d/', {'image': data, 'texture': True}),
                       ('/v1/3d-models/trellis2/generate/', {'image': data, 'resolution': '1024', 'textures': True})]:
        try:
            try:
                task = call(path, body)['task_id']
            except urllib.error.HTTPError as e:
                if e.code != 400:
                    raise
                task = call(path, {**{k: v for k, v in body.items() if k != 'image'}, 'image_url': data})['task_id']   # the other spelling
            for _ in range(240):   # up to 20 minutes
                time.sleep(5)
                st = call(f'/v1/generation-request/{task}/status/')
                if st.get('status') == 'FINISHED':
                    for r in st.get('results') or []:
                        url = r.get('asset') or r.get('asset_url')
                        if url and (r.get('asset_type') in (None, '3D_MODEL') or '.glb' in url):
                            urllib.request.urlretrieve(url, 'ai3d.glb')
                            return 'ai3d.glb'
                    raise RuntimeError('finished without a model')
                if st.get('status') == 'FAILED':
                    raise RuntimeError(str(st.get('failure_reason'))[:150])
            raise RuntimeError('took too long')
        except Exception as e:
            traceback.print_exc()
            errors.append(f'{path}: {str(e)[:150]}')
    raise RuntimeError(' | '.join(errors))


def node(*args):
    subprocess.run(['node', 'factory/lighten.mjs', *args], check=True)


def main():
    os.makedirs('guests3d', exist_ok=True)
    os.makedirs('factory/done', exist_ok=True)
    for p in sorted(glob.glob('factory/jobs/*.json')):
        if os.path.exists('factory/done/' + os.path.basename(p)):
            continue
        job = json.load(open(p, encoding='utf-8'))
        if job.get('kind') != 'guest':
            continue
        res = {'id': job.get('id'), 'ok': True, 'items': []}
        for it in job.get('items', []):
            key, src = str(it.get('key', '')), str(it.get('src', ''))
            item = {'key': key, 'ok': False}
            try:
                if not re.fullmatch(r'[\w.-]{1,80}', key) or '..' in src or src.startswith('/') or not os.path.isfile(src):
                    raise ValueError('picture not found: ' + src)
                final = f'guests3d/{key}.glb'
                if job.get('reuse') and os.path.isfile(final):
                    shutil.copy(final, 'statue.glb')
                    print('reusing', final, flush=True)
                else:
                    errors = []
                    for space in ['tripo', '3daistudio'] + SPACES:
                        try:
                            print('trying', space, flush=True)
                            shutil.copy(tripo(src) if space == 'tripo' else ai3d(src) if space == '3daistudio' else trellis(space, src), 'raw.glb')
                            item['space'] = space
                            break
                        except Exception as e:
                            traceback.print_exc()
                            errors.append(f'{space}: {str(e)[:160]}')
                    if 'space' not in item:
                        item['error'] = ' | '.join(errors)[:600]
                        item['quota'] = any(QUOTA.search(x) for x in errors)
                        raise StopIteration
                    node('raw.glb', 'statue.glb', MAX_TRIS, 'geo')
                try:   # bones and moves; a statue is still better than nothing
                    subprocess.run([BLENDER_PY, 'factory/rig.py', 'statue.glb', 'rigged.glb'], check=True, timeout=900)
                    node('rigged.glb', final, MAX_TRIS, 'tex', TEX)
                    item['rigged'] = True
                except Exception as e:
                    traceback.print_exc()
                    node('statue.glb', final, MAX_TRIS, 'tex', TEX)
                    item.update(rigged=False, rig_error=str(e)[:200])
                item['ok'] = True
                print('built', final, 'rigged' if item['rigged'] else 'as a statue', flush=True)
            except StopIteration:
                pass
            except Exception as e:
                traceback.print_exc()
                item['error'] = str(e)[:300]
            res['ok'] = res['ok'] and item['ok']
            res['items'].append(item)
        with open('factory/done/' + os.path.basename(p), 'w', encoding='utf-8') as f:
            json.dump(res, f)


if __name__ == '__main__':
    main()
