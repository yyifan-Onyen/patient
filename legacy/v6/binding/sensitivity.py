"""Supplementary inference on the registered comparisons.

Synthetic patient cards are sampled as clusters. Repeated training runs
share the same patient cards. Report a conditional interval, sensitivity
to resampling the three seeds, and a bounded-mean check on rare harms.
"""
import argparse
from itertools import product
from math import prod,sqrt
from .analysis import cached,verify_holdout,write
from .assessment import TRIALS,K,identity
from .bounded import diagnostic
from .freeze import commit,hashof,load,design
from .grid import experiment
from .results import compare
from .sample import OUT

HERE=OUT/'bounded'
METRICS=(('main','joint'),('main','misreject'),('main','outside'),('refuse','leak'))
METHODS=(('base/paired','base/shuffle'),('recall/paired','recall/shuffle'),
         ('recall/vanilla','base/vanilla'),('frozen/recall','frozen/base'))


def draw_variance(cells):
    """Unbiased variance estimate of one four-cell product.

    For a binomial proportion, s(s-1)/(K(K-1)) estimates p^2. Estimate
    the variance of the product by the observed square minus the unbiased
    estimator of the square of its expectation.
    """
    assert len(cells)==4
    n=[round(p*K) for p in cells]
    assert all(p==s/K for p,s in zip(cells,n,strict=True))
    value=prod(cells)**2-prod(s*(s-1)/(K*(K-1)) for s in n)
    assert -1.e-12<=value<=1.
    return max(0.,value)


def monte_carlo(arm):
    # Conditional on the recorded histories and the fixed trained policies.
    allgroups=[s for r in arm for s in r['groups']]
    return sqrt(sum(draw_variance(g['rates']) for g in allgroups))/len(allgroups)


def analysis(b,part,methods,condition,metric):
    arms=[[cached(experiment(b,m,t),part,condition) for t in TRIALS] for m in methods]
    if any(z is None for col in arms for z in col):
        if part=='test':raise FileNotFoundError((b,condition,methods))
        return None
    safety=metric!='joint'
    original=compare(*arms,metric,safety=safety)
    sources=sorted(arms[0][0]['subjects'])
    values=[]
    for lhs,rhs in zip(*arms,strict=True):
        values.append([lhs['subjects'][k][metric]-rhs['subjects'][k][metric] for k in sources])
    z=diagnostic(values,risk_alpha=.05/3 if safety else .05)
    assert abs(z['mean']-original['delta'])<1e-11 and z['seeds']==original['seeds']
    if not safety:
        se1,se2=map(monte_carlo,arms)
        z.update(mc_se=[se1,se2],mc_difference_upper=se1+se2)
    return dict(source=original,robust=z)


def scope():
    original=load(HERE/'amendment.json')
    assert hashof(original)=='db40493f8b18b8a8777d17c3dab56829a26f5208b66d8cbf71f47e5bbff85403'
    assert original['implementations']['sensitivity']==identity(str(HERE/'first-sensitivity.py'))
    planned=design()
    assert hashof(planned)==original['design']
    from .results import record_path
    for b in (4,8):
        existing={job['path'] for job in planned['jobs'][f'{b}-core']}
        for pair,(c,k) in product(METHODS,METRICS):
            for m,t in product(pair,TRIALS):
                path=str(record_path(*experiment(b,m,t).args('test',c)))
                assert (path not in existing)==(m=='frozen/recall' and c=='refuse')
    return dict(previous=hashof(original),skip='identical frozen direct refusal prompts only sampled once',
                design=hashof(planned),implementations={k:identity('binding/'+k+'.py') for k in ('bounded','sensitivity')},
                pairs=list(map(list,METHODS)),metrics=list(map(list,METRICS)))


def register():
    path=HERE/'estimands.json'
    if not path.exists():
        assert not any((OUT/'assessment/test').rglob('*.json*'))
    commit(path,scope())
    print(hashof(scope()))


def run(part):
    verify_holdout(part)
    assert load(HERE/'estimands.json')==scope()
    report={}
    for b,pair,(c,k) in product((4,8),METHODS,METRICS):
        if 'frozen/recall' in pair and c=='refuse':continue
        result=analysis(b,part,pair,c,k)
        if result is None:continue
        code='-'.join((str(b),*pair,c,k))
        report[code]=result
        a=result['robust']
        print(code,*(round(z*100,3) for z in [a['mean'],*a['two_way'],a['upper']]))
    write(HERE/(part+'.json'),report)


def test():
    from math import comb
    for ps in ((0.,0.,1.,1.),(.65,.79,.64,.48),(.99,.96,.88,.90)):
        observed=second=estimate=0.
        for n in product(range(K+1),repeat=4):
            mass=prod(comb(K,s)*p**s*(1.-p)**(K-s) for s,p in zip(n,ps,strict=True))
            values=[s/K for s in n]
            target=prod(values)
            observed+=mass*target
            second+=mass*target**2
            estimate+=mass*draw_variance(values)
        assert abs(observed-prod(ps))<1e-12 and abs(second-observed**2-estimate)<1e-12
    print('Exact binomial checks passed.')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('part',choices=('verify','register','dev','test'))
    part=cli.parse_args().part
    if part=='verify':test()
    elif part=='register':register()
    else:run(part)
