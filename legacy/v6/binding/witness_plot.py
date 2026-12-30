"""Draw all gains and losses. Both rates use the full episode count."""
import argparse
from math import ceil

from .plots import PAPER
from .witness import HERE, load


def render(split):
    records=load(HERE/'reports'/f'{split}.json')
    assert len(records)==16
    heights=('main','paraphrase','prose','dialogue')
    names=('Notes','Reworded','Accounts','Dialogue')
    panels=(('4-frozen','4B frozen'),('8-frozen','8B frozen'),('4-vanilla','4B adapted'),('8-vanilla','8B adapted'))
    fig=[r'\begin{figure*}[t]',r'\centering',
         r'\begin{tikzpicture}[x=1cm,y=1cm,text=ink,font=\sffamily\footnotesize,line cap=round,line join=round]']
    add=fig.append
    def xy(x,y):
        return f'({x:.4f},{y:.4f})'
    def label(x,y,text,style=''):
        add(r'\node[inner sep=.6pt,'+style+'] at '+xy(x,y)+'{'+text+'};')
    def line(x,y,u,v,opt):
        add(r'\draw['+opt+'] '+xy(x,y)+' -- '+xy(u,v)+';')
    def bar(x,y,u,color):
        if abs(x-u)<1.e-8:return
        add(r'\fill['+color+'] '+xy(x,y-.086)+' rectangle '+xy(u,y+.086)+';')
    # The same scale is used for all 16 groups.
    lower=upper=0.
    for r in records.values():
        for k in ('checked','mirror'):
            t=r['effects'][k+'-ordinary-joint']
            upper=max(upper,100*t['improved']/len(r['cases']))
            lower=max(lower,100*t['degraded']/len(r['cases']))
    xlo=max(5,ceil(lower/5)*5)
    xhi=ceil(upper/5)*5
    strong=r'font=\sffamily\bfseries\footnotesize'
    tiny=r'font=\sffamily\footnotesize'
    label(.03,4.72,r'Episodes lost and gained (\%)',strong+',anchor=west')
    for pos,col,desc in [(5.2,'ochre!92!black','Lost'),(6.74,'ink!42','Gained by exchange'),
                         (10.91,'teal','Gained with check')]:
        bar(pos,4.72,pos+.34,col)
        label(pos+.46,4.72,desc,'anchor=west')
    line(0,4.4,15.85,4.4,'ink!70,line width=.55pt')
    for i,(key,header) in enumerate(panels):
        left=2.27+i*3.41
        right=left+2.60
        label((left+right)/2,4.04,header,strong)
        val=lambda pp:left+(right-left)*(pp+xlo)/(xlo+xhi)
        for t in (-xlo,0,xhi):
            x=val(t)
            line(x,.03,x,3.68,'ink!45,line width=.48pt' if t==0 else 'ink!17,line width=.35pt')
            pct=(r'$-'+str(xlo)+r'$' if t<0 else '+'+str(xhi) if t>0 else '0')
            label(x,-.22,pct,tiny)
        for j,(arm,display) in enumerate(zip(heights,names,strict=True)):
            row=records[key+'-'+arm]
            n=len(row['cases'])
            yy=3.24-j*.90
            if not i:label(.045,yy,display,'anchor=west')
            for method,y,color in [('mirror',yy+.13,'ink!42'),('checked',yy-.13,'teal')]:
                d=row['effects'][method+'-ordinary-joint']
                g,l=d['improved']/n,d['degraded']/n
                assert abs(g-l-row['avg'][method+'_joint']+row['avg']['ordinary_joint'])<1.e-12
                if method=='checked':assert l==0
                bar(val(0),y,val(-l*100),'ochre!92!black')
                bar(val(0),y,val(g*100),color)
                if not l and not g:
                    add(r'\fill['+color+'] '+xy(val(0),y)+r' circle[radius=.032];')
            if j in (0,1,2) and i==0:
                line(0,yy-.45,15.85,yy-.45,'ink!16,line width=.30pt')
    line(0,.03,15.85,.03,'ink!55,line width=.42pt')
    add(r'\end{tikzpicture}')
    unit='Development' if split=='dev' else 'Held-out'
    add(r'\caption{'+unit+r' episodes that change from a joint success to a failure (left) or from a failure to a success (right), as percentages of all episodes. In each row the upper bars exchange two proposed words. The lower bar adds the preservation check. Both use the same deterministic single reading as the reference. A dot indicates no changes. Adapted readers use the first vanilla training seed with a masked query.}')
    add(r'\label{fig:regressions}')
    add(r'\end{figure*}')
    (PAPER/'witness-gains.tex').write_text('\n'.join(fig)+'\n')
    print('Axes',-xlo,+xhi)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=('dev','test'))
    render(p.parse_args().split)
