from pathlib import Path
import hashlib,json,urllib.request
snap=next(Path('/home/hapticslab/workspaces/nishi/.cache/huggingface/hub/models--LiquidAI--d1-2B/snapshots').glob('a6bc*'))
out=Path('d1checkpoint')
out.mkdir(exist_ok=True)
m=json.loads(Path('upstream-weights.json').read_text())
for file in m['files']:
    name=file['name']
    src=snap/name
    dest=out/name
    if src.is_file() and src.stat().st_size==file['size']:
        with src.open('rb') as f: match=hashlib.file_digest(f,'sha256').hexdigest()==file['sha256']
        if match:
            dest.symlink_to(src)
            continue
    print('retrieving',name,flush=True)
    assert name!='model.safetensors'
    data=urllib.request.urlopen('https://huggingface.co/'+m['repository']+'/resolve/'+m['revision']+'/'+name,timeout=20).read()
    assert hashlib.sha256(data).hexdigest()==file['sha256']
    dest.write_bytes(data)
