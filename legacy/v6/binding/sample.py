"""Batch sampling from a local Qwen worker with no network endpoint."""
from pathlib import Path
import hashlib, os, json, socket
ROOT=Path(os.environ["R"])
OUT=Path(os.environ["OUT"])
def seed(*args):
    return int(hashlib.sha256(repr(args).encode()).hexdigest()[:8],16)
def model(b):
    return str(next((ROOT/"models").glob(f"Qwen3-{b}B-????????")))
def rpc(b,job):
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(3600)
        sock.connect(str(ROOT/f"tmp/bind27-{b}b.sock"))
        sock.sendall((json.dumps(job)+"\n").encode())
        r=json.loads(sock.makefile('rb').readline())
    if isinstance(r,dict) and 'error' in r: raise RuntimeError(r['error'])
    return r
def generate(b, requests, temp=.7, tokens=48, **kwargs):
    rows=[dict(seed=s,messages=[dict(role='user',content=p)]) for p,s in requests]
    return rpc(b,dict(op='generate',model=model(b),rows=rows,params=dict(temperature=temp,max_tokens=tokens,**kwargs)))
