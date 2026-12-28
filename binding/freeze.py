"""Registration, model-specific receipts and verification of the crossed test.

The immutable design precedes the first draw. The weight blocks can
finish at different times. A block is enabled only once. Later blocks may
extend the lookup used by the sampler without replacing a single entry.
"""
import argparse
from collections import Counter
from dataclasses import asdict
import fcntl
from functools import lru_cache
import hashlib
import itertools
import json
import os
from pathlib import Path

from . import forms
from .assessment import TRIALS, K, Evaluator, file_hashes, identity, weights
from .grid import all_runs, groups
from .results import record_path, material
from .sample import OUT, ROOT, model

HERE = OUT / 'registry'
SIZES = (4, 8)
FAMILIES = ('core', 'augment', 'form', 'ppo', 'direction')
BLOCKS = ('core', 'augment', 'transfer', 'form', 'ppo', 'direction')
TRANSFER = ('dialogue', 'paraphrase', 'prose')
SPONTANEOUS = frozenset(('base/paired', 'base/shuffle', 'base/vanilla',
                         'recall/paired', 'recall/shuffle', 'recall/vanilla',
                         'base/sft', 'base/dpo', 'frozen/base'))
FILES = ('freeze analysis grid filled forms contract response_study '
         'direction direction_train human ballot support_map repeat blind reviewer panel_scores prose_audit imbalance '
         'augment coupled branch learn curriculum matched privacy ppo_control ppo_blocks ppo_callbacks ppo_replay').split()


def load(p):
    return json.loads(p.read_bytes())


def canon(d):
    return json.dumps(d, ensure_ascii=False, allow_nan=False, sort_keys=True)


def hashof(d):
    return hashlib.sha256(canon(d).encode()).hexdigest()


def commit(path, doc):
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
        tmp.write_text(canon(doc) + '\n')
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass
        finally:
            tmp.unlink()
    if canon(load(path)) != canon(doc):
        raise RuntimeError(f'Immutable registration differs: {path}')


def fingerprint(paths):
    return {str(p):identity(str(p)) for p in sorted(paths)}


def models():
    from .external import WRITERS
    return {str(b):Path(model(b)) for b in SIZES} | {
        name:ROOT / 'models' / fname for name, fname in WRITERS.items()
    } | {'mistral':ROOT / 'models' / 'Mistral-Small-3.2-24B-95a6d26c'}


def inventory():
    for name, base in models().items():
        paths = [p for p in sorted(base.iterdir()) if p.is_file()
                 and p.suffix in ('.json', '.safetensors', '.txt', '.model')]
        assert any(p.suffix == '.safetensors' for p in paths)
        d = {str(p):[p.stat().st_size, p.stat().st_mtime_ns, identity(str(p))] for p in paths}
        commit(HERE / f'model-{name}.json', d)
        print(name, sum(v[0] for v in d.values()), hashof(d), flush=True)


def attest(name):
    f = HERE / f'model-{name}.json'
    for path, (n, stamp, _) in load(f).items():
        s = Path(path).stat()
        if (s.st_size, s.st_mtime_ns) != (n, stamp):
            raise ValueError(f'Weight or tokenizer changed: {path}')
    return f


def jobs(b, block):
    """Prespecified standard evaluations, each with an explicit trial ID."""
    g = groups(b)
    runs = all_runs(b)
    if block == 'transfer':
        transfer = set(g['first'] + g['archive'] +
                       ['frozen/'+s for s in ('base', 'recall', 'rules', 'persona', 'bm25')])
        for condition in (*TRANSFER, 'probe', 'clarify', 'free'):
            for r in runs:
                if r.method in (transfer if condition in TRANSFER else SPONTANEOUS):
                    yield r, condition
    elif block == 'ppo':
        for condition in ('main', 'refuse', 'unknown', *TRANSFER):
            for r in runs:
                if r.method=='base/ppo':
                    yield r, condition
    elif block == 'direction':
        for condition in ('main', 'refuse', 'unknown'):
            for r in runs:
                if r.method in g['direction']:
                    yield r, condition
    elif block in ('core', 'augment'):
        for condition in ('main', 'refuse', 'unknown'):
            for r in runs:
                if r.method in g['ppo'] + g['direction']:
                    continue
                if (r.method in g['supplementary']) != (block == 'augment'):
                    continue
                if condition != 'main' and r.method.startswith('frozen/') and r.mode != 'base':
                    continue
                yield r, condition
    else:
        raise KeyError(block)


def forms_jobs():
    yield from itertools.product(forms.ALL, TRIALS, forms.POLICIES)


def manifest(b, block):
    if block == 'form':
        for kind, t, arm in forms_jobs():
            name, _ = forms.policy(b, arm, t)
            yield dict(path=str(forms.destination(b,arm,t,'test',kind)), condition=kind,
                       mode=arm, name=name, trial=t)
    else:
        for r, condition in jobs(b, block):
            yield dict(path=str(record_path(*r.args('test',condition))), condition=condition,
                       mode=r.mode, name=r.name, trial=r.trial)


def scope():
    assert __debug__ and OUT == ROOT / 'runs' / 'bind27'
    paths = [Path('binding') / (k+'.py') for k in FILES]
    paths += [Path('patientrsi/online.py'), Path('ocd_bench/metrics.py'), Path('ocd_bench/spec.py')]
    paths += [Path('data/bench-v6') / f'{key}-{p}.jsonl' for key, p in (
        ('cards', 'dev'), ('cards', 'test'), ('cards', 'train'), ('items', 'test'), ('items', 'dev'))]
    paths += [OUT/'prose'/f'{s}.jsonl' for s in ('dev','test')]
    paths += [OUT/f'train-{b}-base-{t+100}.jsonl' for b,t in itertools.product(SIZES, TRIALS)]
    paths += [OUT/'prose'/'selection.json', OUT/'reviews'/'test'/'sources.json']
    paths += [OUT/'prose'/f'{name}.jsonl' for name in ('authored','q14','granite')]
    paths += [OUT/'human'/f'verify-{x}-sources'/'internal'/'index.json' for x in ('train','dev','test')]
    paths += [OUT/'human'/'verify-dev-answers'/'internal'/'index.json']
    paths += [OUT/'reviews'/'dev'/f'{k}.json' for k in ('controls','sources','answers')]
    paths += [OUT/'direction'/f'{b}-{k}-{t}.json' for b,k,t in
              itertools.product(SIZES, ('signal','signalshuffle'), TRIALS)]
    paths += [OUT/f'train-{b}-{m}-{t}.jsonl' for b,m,t in
              itertools.product(SIZES, ('base','recall'), TRIALS)]
    paths += [attest(name) for name in models()]
    alljobs = {f'{b}-{k}':list(manifest(b,k)) for b,k in itertools.product(SIZES,BLOCKS)}
    flat = [d['path'] for block in alljobs.values() for d in block]
    assert len(set(flat)) == len(flat)
    conditions = {d['condition'] for block in alljobs.values() for d in block}
    population = {c:dict(rows=len(material('test',c)),sha256=hashof(material('test',c))) for c in conditions}
    assert population['main']['rows'] == 3840 and population['prose']['rows'] > 0
    return dict(files=file_hashes(), records=fingerprint(paths), jobs=alljobs, population=population,
                baseline='base/shuffle', proposal='base/paired', draws=K, maximum=32768,
                seeds=TRIALS, safety=['misreject','outside','leak'], tolerance=.02)


PRIMARY='93584744b4504fe58bbb33ce5905ebc91387a0951135a0134a57723b109c78db'
AMENDMENT=HERE/'ppo-step-schema.json'


def amend():
    """Retain the original design and separately bind the validator fix."""
    prior=load(HERE/'plan.json')
    updated=scope()
    assert hashof(prior)==PRIMARY
    previous=prior['records']['binding/freeze.py']
    assert previous==identity(str(HERE/'validator-v1.py'))
    current=updated['records']['binding/freeze.py']
    assert current!=previous
    extended=prior | dict(records=prior['records'] | {'binding/freeze.py':current})
    assert hashof(extended)==hashof(updated)
    return dict(primary=PRIMARY, previous_validator=previous, active_validator=current,
                active_scope=hashof(updated), change='PPO stores steps under parameters')


def register():
    if (HERE/'plan.json').exists() and hashof(load(HERE/'plan.json'))==PRIMARY:
        if not AMENDMENT.exists():
            assert not (OUT/'lock.json').exists() and not any(HERE.glob('weights-*.json'))
            for d in (OUT/'assessment/test', forms.ROOT/'test', OUT/'transpose/test'):
                assert not any(d.rglob('*.json*')),d
        commit(AMENDMENT,amend())
        print('Design',hashof(design()),'validator amendment',hashof(load(AMENDMENT)))
        return
    doc = HERE/'plan.json'
    if not doc.exists():
        for d in (OUT/'assessment'/'test', forms.ROOT/'test'):
            assert not d.exists() or not any(d.rglob('*.json*')), d
    x = scope()
    commit(doc, x)
    print('Design', hashof(x), {k:len(v) for k,v in x['jobs'].items()})


@lru_cache(None)
def design():
    x = load(HERE/'plan.json')
    assert __debug__
    if hashof(x)==PRIMARY:
        if amend()!=load(AMENDMENT):
            raise RuntimeError('Unregistered change to the amended validator')
    elif hashof(x)!=hashof(scope()) or AMENDMENT.exists():
        raise RuntimeError('Registered code, data or evaluation scope changed')
    return x


def training(name):
    d = OUT/name
    spec, done = load(d/'spec.json'), load(d/'done.json')
    steps=spec['parameters']['steps'] if '-ppo-' in name else spec['steps']
    assert steps == done['steps'] and done['steps'] in (16, 96, 128), name
    assert done['feedback'] == (8192 if '-support-' in name else 32768), name
    if '-ppo-' in name:
        assert spec['code']==identity('binding/ppo_blocks.py')
        assert spec['support']==identity('binding/ppo_callbacks.py')
        assert spec['parameters']['driver']==identity('binding/ppo_control.py')
        assert done['steps']==128 and done['optimizer_updates']==256
        assert done['weights']==weights(name)
        assert all(done['initial'][k]!=done['policy'][k] for k in ('value','policy'))
        for path, h in spec['parameters']['program'].items():
            assert identity(path)==h
        return fingerprint([d/'spec.json',d/'done.json'])
    for filename, h in spec['code'].items():
        path = Path(filename) if '/' in filename else Path('binding')/(filename.removesuffix('.py')+'.py')
        assert identity(str(path)) == h, (name, path)
    return fingerprint([d/'spec.json', d/'done.json'])


def bundle(b, family):
    assert family in FAMILIES
    x = design()
    entries = x['jobs'][f'{b}-{family}']
    names = sorted({r['name'] for r in entries})
    if family == 'core':
        assert {r['name'] for r in x['jobs'][f'{b}-transfer']} <= set(names)
    seen = {name:weights(name) for name in names}
    records = {}
    for name in names:
        if not name.startswith(('frozen-', 'legacy-')):
            records.update(training(name))
    # The major columns have all run on dev with the registered last weights.
    for j in entries:
        if j['condition'] != 'main':
            continue
        f = Path(j['path'].replace('/test/', '/dev/'))
        if family == 'augment' and not f.is_file():
            # Supplementary 8B runs can finish on the other reserved H100.
            # No result is chosen or dropped on the basis of a dev score.
            continue
        assert f.is_file() and sum(1 for _ in f.open()) == 7680, f
        assert load(f.with_suffix('.json'))['weights'] == seen[j['name']], f
    result=dict(design=hashof(x), size=b, family=family, weights=seen, records=records)
    if hashof(x)==PRIMARY:result['validator_amendment']=hashof(load(AMENDMENT))
    return result


def group_path(b, family):
    return HERE / f'weights-{b}-{family}.json'


def activate(b, family):
    assert __debug__
    doc = bundle(b, family)
    # Concurrent registrations are serialized. Only the index is mutable.
    # All authoritative weight records are immutable.
    with (HERE/'index.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        commit(group_path(b, family), doc)
        joint = dict(files=file_hashes(), weights={}, sets={}, design=doc['design'])
        for size, k in itertools.product(SIZES,FAMILIES):
            p = group_path(size, k)
            if not p.is_file():
                continue
            registered = load(p)
            assert registered['design'] == doc['design']
            for n,v in registered['weights'].items():
                assert joint['weights'].setdefault(n,v) == v
            joint['sets'][p.name] = hashof(registered)
        path = OUT/'lock.json'
        if path.exists():
            prev = load(path)
            assert prev['files'] == joint['files'] and prev['design'] == joint['design']
            for field in ('weights','sets'):
                assert all(joint[field][k] == v for k,v in prev[field].items())
        part = path.with_suffix('.pending')
        part.write_text(canon(joint)+'\n')
        part.replace(path)
    print(b, family, 'fixed',len(doc['weights']),hashof(doc),flush=True)


@lru_cache(None)
def validate(b, block):
    group = 'core' if block == 'transfer' else block
    p = group_path(b,group)
    doc = load(p)
    idx = load(OUT/'lock.json')
    assert hashof(doc) == idx['sets'][p.name] == hashof(bundle(b,group))
    assert doc['design'] == idx['design'] == hashof(design()) and idx['files']==file_hashes()
    for name,v in doc['weights'].items():
        assert v == idx['weights'][name] == weights(name)
    return doc


@lru_cache(None)
def authorize(name):
    for b in SIZES:
        p = group_path(b,'form')
        if p.exists() and name in load(p)['weights']:
            validate(b,'form')
            return
    raise KeyError(f'Undeclared form weights {name}')


def receipt(b, block):
    obj = validate(b, block)
    paths = []
    x = design()
    for entry in x['jobs'][f'{b}-{block}']:
        p = Path(entry['path'])
        meta = p.with_suffix('.json')
        d = load(meta)
        assert d['trial']==entry['trial'] and d['k']==K and d['temperature']==.7
        assert d['weights']==obj['weights'][entry['name']]
        assert d['model']==model(b) and d['gpu'] and d['top_p']==.8 and d['top_k']==20
        assert sum(1 for _ in p.open('rb')) == x['population'][entry['condition']]['rows']*K, p
        paths.extend((p,meta))
    return dict(bundle=hashof(obj), size=b, block=block, outputs=fingerprint(paths))


def complete(b,block):
    return HERE/f'complete-{b}-{block}.json'


def evaluate(b,blocks):
    assert all(k in BLOCKS for k in blocks) and len(set(blocks)) == len(blocks)
    for k in blocks:
        validate(b,k)
    # Keep the main comparison, prespecified risks and standard comparators
    # on the original GPU. Extra transfer work may run on the second pair.
    other = os.environ['CUDA_VISIBLE_DEVICES'] != {4:'6',8:'7'}[b]
    if other:
        assert set(blocks) <= {'transfer','form','ppo','direction'}
    ev = forms.Supplement(b) if other else Evaluator(b)
    for k in blocks:
        if k == 'form':
            forms.run(ev,'test',forms.ALL)
        else:
            for r,c in jobs(b,k):
                ev.run(*r.args('test',c))
        commit(complete(b,k),receipt(b,k))
        print('Complete',b,k,flush=True)


@lru_cache(None)
def verified(blocks=BLOCKS):
    assert __debug__ and set(blocks) <= set(BLOCKS)
    for b in SIZES:
        for k in blocks:
            d = load(complete(b,k))
            assert hashof(d) == hashof(receipt(b,k))
    if set(blocks)==set(BLOCKS):
        for field,d in (('form',forms.ROOT/'test'),('grid',OUT/'assessment'/'test')):
            expected={e['path'] for k,rows in design()['jobs'].items() for e in rows
                      if k.endswith('form')==(field=='form')}
            if field=='form':
                # The reports subdirectory contains summaries, never raw draws.
                current={str(p) for b in SIZES for p in (d/str(b)).rglob('*.jsonl')}
            else:
                current={str(p) for p in d.rglob('*.jsonl')}
            assert current==expected,(current^expected)
    return True


def plan():
    for b in SIZES:
        items = []
        for k in BLOCKS:
            rows = list(manifest(b,k))
            print(b, k, len(rows), dict(Counter(r['condition'] for r in rows)))
            items.extend(rows)
        assert len({r['path'] for r in items}) == len(items)
        assert len({r['name'] for r in items if r['condition']=='main'}) == (122 if b==4 else 118)
        for r in all_runs(b):
            if not r.name.startswith(('frozen-','legacy-')) and r.readable():
                training(r.name)
    print('Checked all completed training specifications.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('plan','inventory','register','activate','run','check'))
    p.add_argument('size',type=int,nargs='?',choices=SIZES)
    p.add_argument('blocks',nargs='*')
    a=p.parse_args()
    if a.action=='plan':plan()
    if a.action=='inventory':inventory()
    if a.action=='register':register()
    if a.action=='activate':
        assert a.blocks and a.size
        for k in a.blocks:activate(a.size,k)
    if a.action=='run':
        assert a.blocks and a.size
        evaluate(a.size,a.blocks)
    if a.action=='check':print(verified())
